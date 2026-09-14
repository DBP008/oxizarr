//! OME-NGFF model: image discovery (plain image / HCS plate / bioformats2raw series),
//! multiscales + omero metadata, and loading a region of interest into a 3D volume.
use crate::store::{now_ms, Store};
use crate::zarr::{Array, Want};
use ome_zarr_metadata as meta;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

pub const MAX_CHANNELS: usize = 16;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Cmap {
    Solid,
    Gray,
    Viridis,
    Plasma,
    Inferno,
    Magma,
    /// Segmentation masks: each integer value gets its own colour, 0 is transparent.
    Labels,
}

/// Every map, with its name and UI tint — the picker iterates this, and `name`/`tint`
/// index it by discriminant, so the order here is the one in the enum. The tint is the
/// map's midpoint, which is what tells viridis from plasma at a glance; `Solid` has none.
pub const CMAPS: [(Cmap, &str, Option<[f32; 3]>); 7] = [
    (Cmap::Solid, "solid", None),
    (Cmap::Gray, "gray", Some([0.85, 0.85, 0.85])),
    (Cmap::Viridis, "viridis", Some([0.13, 0.57, 0.55])),
    (Cmap::Plasma, "plasma", Some([0.80, 0.28, 0.47])),
    (Cmap::Inferno, "inferno", Some([0.73, 0.21, 0.33])),
    (Cmap::Magma, "magma", Some([0.72, 0.21, 0.48])),
    (Cmap::Labels, "labels", Some([0.55, 0.80, 0.45])),
];

impl Cmap {
    pub fn name(self) -> &'static str {
        CMAPS[self as usize].1
    }

    pub fn tint(self) -> Option<[f32; 3]> {
        CMAPS[self as usize].2
    }
}

#[derive(Clone)]
pub struct Channel {
    pub label: String,
    pub color: [f32; 3],
    pub cmap: Cmap,
    pub dmin: f32,
    pub dmax: f32,
    pub lo: f32,
    pub hi: f32,
    pub on: bool,
}

#[derive(Clone)]
pub struct Level {
    pub path: String,
    pub array: Array,
    pub scale: Vec<f32>,
}

/// One selectable image inside a store (a plate well, a bioformats2raw series, …).
#[derive(Clone)]
pub struct Source {
    pub label: String,
    pub path: String,
}

#[derive(Clone)]
pub struct Image {
    pub name: String,
    /// The metadata did not validate against the spec and was read loosely.
    pub legacy: bool,
    /// True for a segmentation mask: values are ids, not intensities.
    pub is_label: bool,
    /// Label images attached to this one, as store paths.
    pub labels: Vec<String>,
    /// Path of this image inside the store; "" when the store root is the image.
    pub prefix: String,
    /// One entry per array axis, lowercased: "t", "c", "z", "y", "x" or a custom name.
    pub axes: Vec<String>,
    pub units: Vec<String>,
    pub levels: Vec<Level>,
    pub channels: Vec<Channel>,
    /// `omero.rdefs`: the timepoint and z plane the curator saved the image at.
    /// Worth honouring — `idr0044A/4007801` is blank until t≈100 and says t=265.
    pub start_t: usize,
    pub start_z: Option<usize>,
}

impl Image {
    pub fn axis(&self, name: &str) -> Option<usize> {
        self.axes.iter().position(|a| a == name)
    }
    pub fn len_of(&self, level: usize, name: &str) -> usize {
        self.axis(name)
            .map_or(1, |i| self.levels[level].array.shape[i])
    }
    /// Size of one voxel along z, y, x at this level, in `unit`s.
    pub fn voxel(&self, level: usize) -> [f32; 3] {
        let s = &self.levels[level].scale;
        let g = |n: &str| self.axis(n).and_then(|i| s.get(i).copied()).unwrap_or(1.0);
        [g("z"), g("y"), g("x")]
    }
    /// Full physical extent in x, y, z.
    pub fn extent(&self, level: usize) -> [f32; 3] {
        let v = self.voxel(level);
        [
            self.len_of(level, "x") as f32 * v[2],
            self.len_of(level, "y") as f32 * v[1],
            self.len_of(level, "z") as f32 * v[0],
        ]
    }
    pub fn unit(&self) -> String {
        self.axis("x")
            .and_then(|i| self.units.get(i).cloned())
            .unwrap_or_default()
    }
    /// Displayed size in x, y, z. Never zero, so it is always safe to index with.
    pub fn dims(&self, level: usize) -> [usize; 3] {
        ["x", "y", "z"].map(|n| self.len_of(level, n).max(1))
    }
}

/// A box of voxels at one resolution level and timepoint.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Roi {
    pub level: usize,
    pub t: usize,
    pub origin: [usize; 3],
    pub size: [usize; 3],
    /// Load only every `zstep`-th z plane of the box. `origin`/`size` stay the
    /// physical box either way — the renderer's `bmin`/`bmax` do not change, only how
    /// densely the texture samples it. See `Doc::desired`.
    pub zstep: usize,
}

impl Roi {
    /// z planes actually loaded: the texture's depth, and what `Uni.base`/`Uni.det`
    /// carry, where `size[2]` is still the extent of the box in the image.
    pub fn nz(&self) -> usize {
        self.size[2].div_ceil(self.zstep.max(1))
    }
}

/// Loaded voxels for one ROI. Channels are interleaved along the texture's z axis
/// (`layer = z * nc + c`) so the whole thing is a single 3D texture.
///
/// Deliberately not `Clone`: `data` runs to hundreds of MB, and everything that
/// holds a volume — the cache, the renderer, `Doc` — shares one through an `Arc`.
pub struct Volume {
    pub roi: Roi,
    /// Size of the level this came from, so the ROI can be placed in the full image.
    pub level_dims: [usize; 3],
    pub nc: usize,
    pub data: Vec<u8>,
    pub range: Vec<(f32, f32)>,
    /// 64-bin intensity histogram per channel, over `range`; all zero unless this was
    /// the image's first (range-discovering) load. Taken from the packed
    /// bytes — quantisation is linear, so bin `b>>2` is the same histogram the f32
    /// values would give, and it exists on the u8 path too, which never sees them.
    pub bins: Vec<[u32; 64]>,
}

/// Compressed chunks kept around so panning and scrubbing don't refetch, plus the
/// finished volumes so a ROI that comes back does not decompress again.
///
/// Decompression is ~85% of a load, so the chunk cache alone saves only the network:
/// scrubbing `t` back to a visited timepoint, or panning back to where you were, still
/// paid the full zstd bill. `vols` holds the packed u8 result instead, which costs one
/// memcpy to hand out.
#[derive(Default)]
pub struct Cache {
    map: HashMap<String, (u64, Arc<Vec<u8>>)>,
    bytes: usize,
    vols: HashMap<String, (u64, Arc<Volume>)>,
    vol_bytes: usize,
    /// Bumped on every touch; the entry holding the lowest one is the least recent.
    tick: u64,
}

/// Cache budgets, in bytes: compressed chunks, then decoded volumes.
///
/// The browser is the tight target. wasm32 has a 4 GB address space no matter how much
/// RAM the machine has, `memory.grow` never gives any back, and one open image already
/// wants ~250 MB resident with a ~200 MB spike (`Acc::F32`) during its first load. So
/// the budget is scaled by `navigator.deviceMemory`, which reports RAM in GB rounded
/// to a power of two and capped at 8 — the one hint a page gets. Missing (Firefox,
/// Safari) reads as the 4 GB baseline, and the factor is clamped either way: a big
/// machine still has the same 4 GB of address space to fragment.
///
/// Native has neither cap, so it just takes the top of the range.
///
/// ponytail: the clamp leaves exactly three outcomes — 128/96, 256/192, 512/384 MB —
/// for ~30 lines and a `deviceMemory` probe. If no 2 GB device is ever measured to OOM
/// on the baseline, this collapses to a `const` pair and `device_memory_gb` goes with
/// it (the Dev panel's "GB device" readout is the only other caller).
fn budgets() -> (usize, usize) {
    static B: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        let f = device_memory_gb() / 4.0;
        let f = f.clamp(0.5, 2.0);
        (
            (256.0 * f) as usize * (1 << 20),
            (192.0 * f) as usize * (1 << 20),
        )
    })
}

#[cfg(target_arch = "wasm32")]
fn device_memory_gb() -> f64 {
    web_sys::window()
        .and_then(|w| js_sys::Reflect::get(&w.navigator(), &"deviceMemory".into()).ok())
        .and_then(|v| v.as_f64())
        .filter(|g| *g > 0.0)
        .unwrap_or(4.0)
}

#[cfg(not(target_arch = "wasm32"))]
fn device_memory_gb() -> f64 {
    8.0
}

/// Drops the least recently used entries until `bytes` is back under three quarters
/// of `budget` — evicting only down to the line would evict again on the next insert.
///
/// ponytail: sorts the keys on overflow instead of keeping a linked list. Eviction is
/// rare and a load is thousands of times more expensive; revisit if it shows up.
fn evict<V>(
    map: &mut HashMap<String, (u64, V)>,
    bytes: &mut usize,
    budget: usize,
    size: impl Fn(&V) -> usize,
) {
    if *bytes <= budget {
        return;
    }
    let mut by_age: Vec<(u64, String)> = map.iter().map(|(k, v)| (v.0, k.clone())).collect();
    by_age.sort_unstable();
    for (_, k) in by_age {
        if *bytes <= budget / 4 * 3 {
            break;
        }
        if let Some((_, v)) = map.remove(&k) {
            *bytes -= size(&v);
        }
    }
}

impl Cache {
    /// A hit counts as a use: prefetching neighbours would otherwise age out the
    /// chunks the view is actually made of.
    fn get(&mut self, key: &str) -> Option<Arc<Vec<u8>>> {
        self.tick += 1;
        let t = self.tick;
        let e = self.map.get_mut(key)?;
        e.0 = t;
        Some(e.1.clone())
    }

    fn insert(&mut self, key: String, v: Arc<Vec<u8>>) {
        self.tick += 1;
        self.bytes += v.len();
        if let Some((_, old)) = self.map.insert(key, (self.tick, v)) {
            self.bytes -= old.len();
        }
        evict(&mut self.map, &mut self.bytes, budgets().0, |v| v.len());
    }

    fn get_vol(&mut self, key: &str) -> Option<Arc<Volume>> {
        self.tick += 1;
        let t = self.tick;
        let e = self.vols.get_mut(key)?;
        e.0 = t;
        Some(e.1.clone())
    }

    fn put_vol(&mut self, key: String, v: Arc<Volume>) {
        self.tick += 1;
        self.vol_bytes += v.data.len();
        if let Some((_, old)) = self.vols.insert(key, (self.tick, v)) {
            self.vol_bytes -= old.data.len();
        }
        evict(&mut self.vols, &mut self.vol_bytes, budgets().1, |v| {
            v.data.len()
        });
    }

    /// Fill against budget for both halves, for the Dev panel.
    pub fn dev_line(&self) -> String {
        let mb = |b: usize| b as f32 / (1 << 20) as f32;
        let (c, v) = budgets();
        format!(
            "cache · chunks {:.0}/{:.0} MB · volumes {:.0}/{:.0} MB · {} GB device",
            mb(self.bytes),
            mb(c),
            mb(self.vol_bytes),
            mb(v),
            device_memory_gb(),
        )
    }

    #[cfg(test)]
    fn clear_vols(&mut self) {
        self.vols.clear();
        self.vol_bytes = 0;
    }

    #[cfg(test)]
    fn clear_all(&mut self) {
        self.map.clear();
        self.bytes = 0;
        self.clear_vols();
    }
}

const FALLBACK: [[f32; 3]; 6] = [
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.3, 0.5, 1.0],
];

fn join(prefix: &str, rest: &str) -> String {
    match (prefix.is_empty(), rest.is_empty()) {
        (true, _) => rest.to_string(),
        (_, true) => prefix.to_string(),
        _ => format!("{prefix}/{rest}"),
    }
}

async fn get_json(store: &Store, key: &str) -> Option<Value> {
    serde_json::from_slice(&store.get(key).await?).ok()
}

/// One resolution level, as the multiscales metadata describes it.
struct Dataset {
    path: String,
    scale: Vec<f32>,
}

/// The OME metadata of a group, flattened across spec versions. `ome_zarr_metadata`
/// does the reading; this is just the subset the viewer acts on.
#[derive(Default)]
struct Ome {
    name: String,
    /// (lowercased axis name, unit) pairs. Empty for pre-0.4 datasets, which have none.
    axes: Vec<(String, String)>,
    datasets: Vec<Dataset>,
    has_image: bool,
    /// Raw `omero.channels`. This one is transitional metadata that writers treat
    /// loosely, so it is read loosely — and kept out of the strict parse below,
    /// where one malformed colour would otherwise cost us the axes as well.
    channels: Vec<Value>,
    /// Raw `omero.rdefs`, read as loosely as the channels beside it.
    rdefs: Value,
    /// Paths of the label images under this group's `labels`.
    labels: Vec<String>,
    is_label: bool,
    /// Sub-paths to follow for a plate, a well, or a bioformats2raw container.
    wells: Vec<String>,
    images: Vec<String>,
    series: Option<Vec<String>>,
    bf2raw: bool,
    /// True when the crate refused the metadata and the minimal reader stepped in.
    legacy: bool,
}

fn axes_of(list: &[meta::v0_4::Axis]) -> Vec<(String, String)> {
    list.iter()
        .map(|a| {
            // AxisUnit has no Display; its serialised form is the spec's own string
            let unit = a
                .unit
                .as_ref()
                .and_then(|u| serde_json::to_value(u).ok())
                .and_then(|v| v.as_str().map(String::from))
                .unwrap_or_default();
            (a.name.to_lowercase(), unit)
        })
        .collect()
}

fn datasets_of(list: &[meta::v0_4::MultiscaleImageDataset]) -> Vec<Dataset> {
    use meta::v0_4::{CoordinateTransform as Ct, CoordinateTransformScale as Scale};
    list.iter()
        .map(|d| Dataset {
            path: d.path.clone(),
            scale: d
                .coordinate_transformations
                .iter()
                .find_map(|t| match t {
                    Ct::Scale(Scale::List { scale }) => Some(scale.clone()),
                    _ => None,
                })
                .unwrap_or_default(),
        })
        .collect()
}

/// Pre-0.4 datasets have no `axes` and carry a version the crate rejects. Read the
/// two things they still have — the resolution levels and their scales — and let the
/// caller fall back to the canonical axis order.
fn legacy(attrs: &Value) -> Ome {
    let ms = &attrs["multiscales"][0];
    let datasets: Vec<Dataset> = ms["datasets"]
        .as_array()
        .map(|v| &v[..])
        .unwrap_or(&[])
        .iter()
        .map(|d| Dataset {
            path: d["path"].as_str().unwrap_or("0").into(),
            scale: d["coordinateTransformations"]
                .as_array()
                .and_then(|ts| ts.iter().find(|t| t["type"] == "scale"))
                .and_then(|t| t["scale"].as_array())
                .map(|v| v.iter().map(|x| x.as_f64().unwrap_or(1.0) as f32).collect())
                .unwrap_or_default(),
        })
        .collect();
    Ome {
        has_image: !datasets.is_empty(),
        datasets,
        is_label: attrs.get("image-label").is_some(),
        labels: attrs["labels"]
            .as_array()
            .map(|v| {
                v.iter()
                    .filter_map(|n| n.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default(),
        legacy: true,
        ..Default::default()
    }
}

fn hex(s: &str) -> Option<[f32; 3]> {
    let s = s.trim_start_matches('#');
    (s.len() >= 6).then(|| {
        let v = |i: usize| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or(255) as f32 / 255.0;
        [v(0), v(2), v(4)]
    })
}

fn parse_ome(attrs: &Value) -> Ome {
    let mut spec = attrs.clone();
    // v0.5 nests the fields under "ome"; v0.4 and earlier leave them at the top
    let inner = match spec.get_mut("ome") {
        Some(o) => o,
        None => &mut spec,
    };
    let omero = inner
        .as_object_mut()
        .and_then(|m| m.remove("omero"))
        .unwrap_or(Value::Null);
    let channels = omero["channels"].as_array().cloned().unwrap_or_default();
    let rdefs = omero["rdefs"].clone();

    let Ok(any) = serde_json::from_value::<meta::AnyOmeFields>(spec) else {
        return Ome {
            channels,
            rdefs,
            ..legacy(attrs)
        };
    };
    let mut o = Ome {
        channels,
        rdefs,
        ..Default::default()
    };
    // the two versions carry the same fields; only their types differ
    macro_rules! fill {
        ($a:expr) => {{
            let a = $a;
            if let Some(ms) = a.multiscales.as_ref().and_then(|m| m.first()) {
                o.name = ms.name.clone().unwrap_or_default();
                o.axes = axes_of(&ms.axes);
                o.datasets = datasets_of(&ms.datasets);
                o.has_image = true;
            }
            o.labels = a.labels.clone().unwrap_or_default();
            o.is_label = a.image_label.is_some();
            let path_of = |p: &std::path::Path| p.to_string_lossy().into_owned();
            o.wells = a.plate.as_ref().map_or(vec![], |p| {
                p.wells.iter().map(|w| path_of(&w.path)).collect()
            });
            o.images = a.well.as_ref().map_or(vec![], |w| {
                w.images.iter().map(|i| path_of(&i.path)).collect()
            });
            if let Some(b) = a.bioformats2raw.as_ref() {
                o.bf2raw = true;
                o.series = b.series.clone();
            }
        }};
    }
    match any {
        meta::AnyOmeFields::V0_4(a) => fill!(&a),
        meta::AnyOmeFields::V0_5(a) => fill!(&a),
    }
    o
}

/// OME metadata of a zarr group, whichever spec version wrote it.
async fn group_ome(store: &Store, path: &str) -> Option<Ome> {
    let attrs = match get_json(store, &join(path, "zarr.json")).await {
        // v3 keeps user attributes under `attributes`; v0.5 nests them again under `ome`
        Some(j) => j.get("attributes").cloned().unwrap_or(Value::Null),
        None => get_json(store, &join(path, ".zattrs")).await?,
    };
    Some(parse_ome(&attrs))
}

/// Lists the images a store offers: plate wells, bioformats2raw series, or just one.
pub async fn discover(store: &Store) -> Result<Vec<Source>, String> {
    let ome = group_ome(store, "")
        .await
        .ok_or("no zarr.json or .zattrs at this location")?;
    let one = vec![Source {
        label: "image".into(),
        path: String::new(),
    }];
    if ome.has_image {
        return Ok(one);
    }
    if !ome.wells.is_empty() {
        return Ok(ome
            .wells
            .iter()
            .map(|p| Source {
                label: p.clone(),
                path: p.clone(),
            })
            .collect());
    }
    if ome.bf2raw {
        let mut v = Vec::new();
        match &ome.series {
            Some(list) => {
                for (i, p) in list.iter().enumerate() {
                    v.push(Source {
                        label: format!("series {i}"),
                        path: p.clone(),
                    });
                }
            }
            // the series list is optional: probe until one is missing
            None => {
                for i in 0..64 {
                    let p = i.to_string();
                    if group_ome(store, &p).await.is_none() {
                        break;
                    }
                    v.push(Source {
                        label: format!("series {i}"),
                        path: p,
                    });
                }
            }
        }
        if !v.is_empty() {
            return Ok(v);
        }
    }
    Ok(one)
}

/// Walks down `well` / `plate` / `bioformats2raw` groups until an image is found.
async fn resolve(store: &Store, mut path: String) -> Result<(String, Ome), String> {
    for _ in 0..4 {
        let ome = group_ome(store, &path)
            .await
            .ok_or_else(|| format!("no group metadata at `{path}`"))?;
        if ome.has_image {
            return Ok((path, ome));
        }
        let next = ome
            .images
            .first()
            .or(ome.wells.first())
            .cloned()
            .or_else(|| {
                ome.bf2raw
                    .then(|| ome.series.as_ref().and_then(|s| s.first().cloned()))
                    .flatten()
                    .or_else(|| ome.bf2raw.then(|| "0".to_string()))
            })
            .ok_or_else(|| format!("`{path}` is not an OME-NGFF image"))?;
        path = join(&path, &next);
    }
    Err("could not find an image in this store".into())
}

pub async fn load_image(store: &Store, path: &str) -> Result<Image, String> {
    let (prefix, ome) = resolve(store, path.to_string()).await?;

    // an image may carry segmentation masks in a `labels` subgroup
    let mut labels = Vec::new();
    if !ome.is_label {
        if let Some(l) = group_ome(store, &join(&prefix, "labels")).await {
            labels = l
                .labels
                .iter()
                .map(|n| join(&prefix, &format!("labels/{n}")))
                .collect();
        }
    }

    // one round trip per level, all at once: opening a six-level pyramid serially is
    // six round trips of latency before the first voxel can even be asked for
    let metas = futures_util::future::join_all(ome.datasets.iter().map(|d| {
        let full = join(&prefix, &d.path);
        async move {
            match get_json(store, &join(&full, "zarr.json")).await {
                Some(j) => Some(j),
                None => get_json(store, &join(&full, ".zarray")).await,
            }
        }
    }))
    .await;

    let mut levels = Vec::new();
    for (d, j) in ome.datasets.iter().zip(metas) {
        let j = j.ok_or(format!("array metadata missing for level `{}`", d.path))?;
        let array = Array::parse(&j)?;
        let mut scale = d.scale.clone();
        scale.resize(array.shape.len(), 1.0);
        levels.push(Level {
            path: d.path.clone(),
            array,
            scale,
        });
    }
    if levels.is_empty() {
        return Err("no resolution levels".into());
    }

    let rank = levels[0].array.shape.len();
    let (mut axes, mut units): (Vec<String>, Vec<String>) = ome.axes.iter().cloned().unzip();
    if axes.len() != rank {
        // pre-0.4 datasets have no axes list: fall back to the canonical tczyx tail
        let def = ["t", "c", "z", "y", "x"];
        axes = def[def.len().saturating_sub(rank)..]
            .iter()
            .map(|s| s.to_string())
            .collect();
        axes.resize(rank, "?".into());
        units = vec![String::new(); rank];
    }
    units.resize(rank, String::new());

    let nc = axes
        .iter()
        .position(|a| a == "c")
        .map_or(1, |i| levels[0].array.shape[i]);
    let channels = (0..nc.min(MAX_CHANNELS))
        .map(|i| {
            let o = ome.channels.get(i);
            let w = |k: &str, d: f32| {
                o.and_then(|o| o["window"][k].as_f64())
                    .map(|v| v as f32)
                    .unwrap_or(d)
            };
            let (dmin, dmax) = (w("min", 0.0), w("max", 1.0));
            Channel {
                label: o
                    .and_then(|o| o["label"].as_str())
                    .map(String::from)
                    .unwrap_or_else(|| format!("ch {i}")),
                color: o
                    .and_then(|o| o["color"].as_str())
                    .and_then(hex)
                    .unwrap_or(if nc == 1 {
                        [1.0; 3]
                    } else {
                        FALLBACK[i % FALLBACK.len()]
                    }),
                cmap: if ome.is_label {
                    Cmap::Labels
                } else {
                    Cmap::Solid
                },
                dmin,
                dmax,
                lo: w("start", dmin),
                hi: w("end", dmax),
                on: o.is_none_or(|o| o["active"].as_bool().unwrap_or(true)),
            }
        })
        .collect();

    Ok(Image {
        name: ome.name,
        legacy: ome.legacy,
        is_label: ome.is_label,
        labels,
        prefix,
        axes,
        units,
        levels,
        channels,
        start_t: ome.rdefs["defaultT"].as_u64().unwrap_or(0) as usize,
        start_z: ome.rdefs["defaultZ"].as_u64().map(|z| z as usize),
    })
}

/// The volume being filled: bytes once the quantisation range is known, floats on
/// the one load that still has to discover it.
enum Acc {
    U8(Vec<u8>),
    F32(Vec<f32>),
}

impl Acc {
    /// Copies the in-bounds part of one decoded chunk into the packed volume, one
    /// contiguous run of the fastest array axis at a time.
    ///
    /// `vals` is C-order over `eff`, so the last axis is contiguous at the source —
    /// and in `tczyx` it is `x`, which is contiguous in the destination too, making
    /// the run a straight slice copy. Walking rows instead of voxels is what keeps a
    /// 24 M voxel ROI off the frame budget: the old odometer did a rank-length loop,
    /// including an axis-name string match, for every single voxel.
    #[allow(clippy::too_many_arguments)]
    fn place(
        &mut self,
        vals: &[f32],
        eff: &[usize],
        base: &[usize], // global index of the chunk's origin, per axis
        want: &[Want],
        ds: &[usize],
        off: &[usize],
        (plane, nc): (usize, usize), // sx * sy, and the channel count
        q: &dyn Fn(f32, usize) -> u8,
    ) {
        let rank = eff.len();
        if rank == 0 || vals.is_empty() {
            return;
        }
        // the chunk's own index range that lies inside the ROI, per axis, starting
        // at a *sampled* index so the odometer below can just add `step`
        let (mut lo, mut hi) = (vec![0usize; rank], vec![0usize; rank]);
        for i in 0..rank {
            lo[i] = (want[i].from(base[i]) - base[i]).min(eff[i]);
            hi[i] = want[i].hi.saturating_sub(base[i]).min(eff[i]);
            if lo[i] >= hi[i] {
                return; // this chunk misses the ROI entirely
            }
        }
        let src: Vec<usize> = (0..rank).map(|i| eff[i + 1..].iter().product()).collect();
        let fast = rank - 1;
        let (dstep, n) = (ds[fast], hi[fast] - lo[fast]);
        // 1 only in the pathological layout where the channel axis is the fastest
        let cstep = usize::from(dstep == plane);
        let mut idx = lo.clone();
        loop {
            let (mut d, mut s) = (0usize, 0usize);
            for i in 0..rank {
                // a strided axis is `step` source planes per destination plane; the
                // division is exact because `idx` only ever sits on a sample
                d += (base[i] + idx[i] - off[i]) / want[i].step * ds[i];
                s += idx[i] * src[i];
            }
            match self {
                Acc::F32(v) if dstep == 1 => v[d..d + n].copy_from_slice(&vals[s..s + n]),
                Acc::F32(v) => {
                    for k in 0..n {
                        v[d + k * dstep] = vals[s + k];
                    }
                }
                Acc::U8(v) => {
                    let mut c = (d / plane) % nc;
                    for k in 0..n {
                        v[d + k * dstep] = q(vals[s + k], c);
                        c += cstep;
                    }
                }
            }
            // odometer over the outer axes; the fastest one was the run
            let mut i = fast;
            loop {
                if i == 0 {
                    return;
                }
                i -= 1;
                idx[i] += want[i].step;
                if idx[i] < hi[i] {
                    break;
                }
                idx[i] = lo[i];
            }
        }
    }
}

/// A contiguous read: `(start, end, the inner chunks it covers)`.
type Span = (u64, u64, Vec<(usize, u64, u64)>);

/// One chunk's stored bytes: the whole object, or just the inner chunks a ROI needs.
enum Raw {
    Whole(Arc<Vec<u8>>),
    Parts(Vec<(usize, Arc<Vec<u8>>)>),
}

/// A byte source read through the chunk cache. `span` is `(off, len)` for a range
/// read, `None` for the whole object.
async fn cached_get(
    store: &Store,
    cache: &Arc<Mutex<Cache>>,
    ckey: String,
    key: &str,
    span: Option<(i64, usize)>,
) -> Option<Arc<Vec<u8>>> {
    if let Some(v) = cache.lock().unwrap().get(&ckey) {
        return Some(v);
    }
    let b = Arc::new(match span {
        None => store.get(key).await?,
        Some((off, len)) => store.get_range(key, off, len).await?,
    });
    cache.lock().unwrap().insert(ckey, b.clone());
    Some(b)
}

/// Fetches chunk `ci`, reading only the inner chunks the ROI touches when that is
/// much less than the whole shard.
///
/// Shards are commonly a whole z stack (`idr0051`: one 13 MB object per timepoint,
/// inner chunks of one 66 KB xy plane) or ten planes of a big image (`idr0066`).
/// Browsing z or t then downloads two orders of magnitude more than it displays.
/// The shard index is a few KB at a known offset, so one suffix range gives the byte
/// range of every inner chunk, and the wanted ones are read directly.
///
/// Falls back to the whole object whenever ranges do not work out — a store that
/// ignores `Range`, a small object, or a ROI that wants most of the shard anyway.
async fn fetch_chunk(
    store: &Store,
    a: &Array,
    cache: &Arc<Mutex<Cache>>,
    prefix: &str,
    key: &str,
    ci: &[usize],
    want: &[Want],
) -> Option<Raw> {
    let whole = format!("{prefix}#{key}");
    let full = || cached_get(store, cache, whole.clone(), key, None);
    // a shard already in the cache beats any number of range requests
    if let Some(v) = cache.lock().unwrap().get(&whole) {
        return Some(Raw::Whole(v));
    }
    let Some(span) = a.index_span().filter(|_| a.worth_ranging(ci, want)) else {
        return full().await.map(Raw::Whole);
    };
    let Some(index) = cached_get(store, cache, format!("{whole}#i"), key, Some(span)).await else {
        return full().await.map(Raw::Whole); // no ranges here: read it all
    };
    let parts = a.wanted_inner(&index, ci, want);
    if parts.is_empty() {
        return None; // every inner chunk this ROI touches is empty: fill value
    }

    // Group what is missing into as few requests as possible: inner chunks are
    // written in order, so one plane is a run of adjacent ranges with at most a
    // little padding between them.
    // ponytail: fixed 64 KB bridge. Tune it if the Dev panel shows request storms.
    const BRIDGE: u64 = 64 << 10;
    let mut miss: Vec<(usize, u64, u64)> = parts
        .iter()
        .copied()
        .filter(|(s, ..)| cache.lock().unwrap().get(&format!("{whole}#{s}")).is_none())
        .collect();
    miss.sort_by_key(|p| p.1);
    // (first byte, last byte, the inner chunks it covers)
    let mut groups: Vec<Span> = vec![];
    for p in miss {
        match groups.last_mut() {
            Some(g) if p.1 <= g.1 + BRIDGE => {
                g.1 = g.1.max(p.1 + p.2);
                g.2.push(p);
            }
            _ => groups.push((p.1, p.1 + p.2, vec![p])),
        }
    }
    let w = &whole;
    let got = futures_util::future::join_all(groups.iter().map(|(lo, hi, ps)| async move {
        let buf = store.get_range(key, *lo as i64, (hi - lo) as usize).await?;
        let mut c = cache.lock().unwrap();
        for (s, off, len) in ps {
            let at = (off - lo) as usize;
            let b = Arc::new(buf.get(at..at + *len as usize)?.to_vec());
            c.insert(format!("{w}#{s}"), b);
        }
        Some(())
    }))
    .await;
    if got.iter().any(|g| g.is_none()) {
        return full().await.map(Raw::Whole);
    }
    let mut c = cache.lock().unwrap();
    Some(Raw::Parts(
        parts
            .iter()
            .filter_map(|(s, ..)| Some((*s, c.get(&format!("{whole}#{s}"))?)))
            .collect(),
    ))
}

/// Voxel range each array axis needs for `roi`. Axes we do not display (`t`, and
/// anything unrecognised) are pinned to one index.
fn want_of(img: &Image, a: &Array, roi: &Roi, nc: usize) -> Vec<Want> {
    (0..a.shape.len())
        .map(|i| match img.axes[i].as_str() {
            "x" => Want::new(roi.origin[0], roi.origin[0] + roi.size[0]),
            "y" => Want::new(roi.origin[1], roi.origin[1] + roi.size[1]),
            "z" => Want {
                lo: roi.origin[2],
                hi: roi.origin[2] + roi.size[2],
                step: roi.zstep.max(1),
            },
            "c" => Want::new(0, nc),
            "t" => {
                let p = roi.t.min(a.shape[i].saturating_sub(1));
                Want::new(p, p + 1)
            }
            _ => Want::new(0, 1),
        })
        .collect()
}

/// The chunk grid coordinates covering `want`.
fn chunk_ids(a: &Array, want: &[Want]) -> Vec<Vec<usize>> {
    let mut ids: Vec<Vec<usize>> = vec![vec![]];
    for (i, w) in want.iter().enumerate() {
        // a strided axis skips whole chunks: with one z plane per inner chunk and a
        // step of 10, nine chunks in ten hold nothing this load wants
        let range: Vec<usize> = (w.lo / a.chunks[i]..w.hi.div_ceil(a.chunks[i]))
            .filter(|c| w.hits(c * a.chunks[i], a.chunks[i]))
            .collect();
        ids = ids
            .iter()
            .flat_map(|p| range.iter().map(move |r| [p.clone(), vec![*r]].concat()))
            .collect();
    }
    ids
}

/// Warms the chunk cache for a region the view has not asked for yet — the next z
/// slab, the pane one pan to the left, the next timepoint.
///
/// Bytes only, never decoded: decompression is ~85% of a load and runs on the thread
/// that paints in the browser, so speculatively inflating a neighbour would cost more
/// than the wait it saves. What it removes is the round trip, which is what a v0.4
/// store is made of. Chunks the current view shares are already cached, so a
/// neighbour costs only its new edge.
///
/// `stop` is set the moment a real load starts; a prefetch is always the thing that
/// gives way.
pub async fn prefetch(
    store: &Store,
    img: &Image,
    roi: Roi,
    cache: &Arc<Mutex<Cache>>,
    stop: &AtomicBool,
) {
    let Some(lv) = img.levels.get(roi.level) else {
        return;
    };
    let (a, pre) = (&lv.array, join(&img.prefix, &lv.path));
    // already loaded whole: the volume cache answers it without touching the network
    if cache
        .lock()
        .unwrap()
        .vols
        .contains_key(&format!("{}#{pre}#{roi:?}", store.name()))
    {
        return;
    }
    let nc = img.len_of(roi.level, "c").min(MAX_CHANNELS);
    let want = want_of(img, a, &roi, nc);
    let ck = store.name();
    // half the batch size of a real load: this is background traffic
    for batch in chunk_ids(a, &want).chunks(8) {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let (ck, want) = (&ck, &want);
        futures_util::future::join_all(batch.iter().map(|ci| {
            let key = format!("{pre}/{}", a.key(ci));
            async move { fetch_chunk(store, a, cache, ck, &key, ci, want).await }
        }))
        .await;
        crate::store::breathe().await;
    }
}

/// Reads the chunks covering `roi` and packs them into a u8 volume.
/// One chunk's bytes, paired back with the chunk id so a buffered stream can be
/// consumed out of the order it was started in. A named `async fn` on purpose: the
/// same body written as a closure returning an async block fails to infer its
/// lifetimes through `buffered`.
async fn fetch_one<'a>(
    store: &'a Store,
    a: &'a Array,
    cache: &'a Arc<Mutex<Cache>>,
    ck: &'a str,
    pre: &'a str,
    ci: &'a Vec<usize>,
    want: &'a [Want],
) -> (&'a Vec<usize>, Option<Raw>) {
    let key = format!("{pre}/{}", a.key(ci));
    (ci, fetch_chunk(store, a, cache, ck, &key, ci, want).await)
}

pub async fn load_roi(
    store: &Store,
    img: &Image,
    roi: Roi,
    // quantisation range per channel; pass the previous volume's so a timelapse
    // keeps a stable brightness instead of auto-levelling every frame
    fixed: Option<&[(f32, f32)]>,
    cache: &Arc<Mutex<Cache>>,
    progress: &Arc<AtomicU32>,
    // The volume is handed back shared: the caller keeps it in an `Arc` anyway, and
    // the cache holds the same allocation. `String` is where this load's time went.
) -> Result<(Arc<Volume>, String), String> {
    let lv = &img.levels[roi.level];
    let (a, rank) = (&lv.array, lv.array.shape.len());
    let pre = join(&img.prefix, &lv.path);
    let level_dims = img.dims(roi.level);
    let nc = img.len_of(roi.level, "c").min(MAX_CHANNELS);
    // `sz` is how many z planes are *loaded*: with a step, fewer than the box is deep
    let (sx, sy, sz) = (roi.size[0], roi.size[1], roi.nz());
    if sx == 0 || sy == 0 || sz == 0 {
        return Err("empty region".into());
    }
    // Same store, same image, same box: hand back the packed bytes. `fixed` has to
    // agree, since it is what the voxels were quantised against.
    let vk = format!("{}#{pre}#{roi:?}", store.name());
    if let Some(v) = cache.lock().unwrap().get_vol(&vk) {
        if fixed.is_none_or(|f| f[..v.range.len().min(f.len())] == v.range[..]) {
            progress.store(100, Ordering::Relaxed);
            return Ok((v, "cached".into()));
        }
    }

    let nvox = sx * sy * sz * nc;
    let want = want_of(img, a, &roi, nc);
    // Where each array axis lands in the packed volume: the destination index is
    // `sum over axes of (global - off) * ds`, which is `layer = z * nc + c` written
    // out. Resolving the axis names once here is what keeps them out of the inner
    // loop — they used to be matched as strings per voxel.
    let (ds, off): (Vec<usize>, Vec<usize>) = (0..rank)
        .map(|i| match img.axes[i].as_str() {
            "x" => (1, roi.origin[0]),
            "y" => (sx, roi.origin[1]),
            "z" => (sx * sy * nc, roi.origin[2]),
            "c" => (sx * sy, 0),
            _ => (0, 0), // pinned: contributes nothing, and spans one index
        })
        .unzip();

    // Label ids must survive as ids: wrap them into the byte instead of rescaling,
    // which is what a random colour table does with them anyway.
    let is_label = img.is_label;
    let quant = move |v: f32, (lo, hi): (f32, f32)| -> u8 {
        if is_label {
            v as i64 as u8
        } else {
            (((v - lo) / (hi - lo)).clamp(0.0, 1.0) * 255.0) as u8
        }
    };

    // The quantisation range is locked from the first volume (`Doc::norm`), so every
    // streaming load already knows it and can pack straight to u8: a quarter of the
    // memory, and two fewer passes over the whole volume. Only the first load, which
    // has to discover the range, needs the f32 accumulator.
    let known: Option<Vec<(f32, f32)>> = fixed.map(|f| {
        (0..nc)
            .map(|c| {
                if is_label {
                    (0.0, 255.0)
                } else {
                    f[c.min(f.len() - 1)]
                }
            })
            .collect()
    });
    let mut acc = match &known {
        Some(r) => {
            let mut v = vec![0u8; nvox];
            for (p, plane) in v.chunks_mut(sx * sy).enumerate() {
                plane.fill(quant(a.fill, r[p % nc]));
            }
            Acc::U8(v)
        }
        None => Acc::F32(vec![a.fill; nvox]),
    };

    let chunk_ids = chunk_ids(a, &want);

    // the cache is shared between open images, so keys carry the store they came from
    let ck = store.name();
    let total = chunk_ids.len().max(1);
    let mut done = 0;
    let (t0, mut t_fetch, mut t_decode, mut t_place) = (now_ms(), 0.0, 0.0, 0.0);
    // 32 fetches in flight, consumed one at a time: a z-stack is hundreds of chunks
    // and one round trip each makes remote stores unusable, but fetching a whole
    // batch *then* decoding it left the network idle for the decode and the CPU idle
    // for the fetch. Buffered, they overlap, and the slower of the two is the load.
    // `t_fetch` is therefore only the wait that decoding did not already cover.
    use futures_util::StreamExt;
    let (ck2, pre2, want2) = (&ck, &pre, &want);
    let futs: Vec<_> = chunk_ids
        .iter()
        .map(|ci| fetch_one(store, a, cache, ck2, pre2, ci, want2))
        .collect();
    let mut fetching = futures_util::stream::iter(futs).buffered(32);
    loop {
        let t = now_ms();
        let Some((ci, got)) = fetching.next().await else {
            break;
        };
        t_fetch += now_ms() - t;
        progress.store((done * 100 / total) as u32, Ordering::Relaxed);
        done += 1;
        {
            let Some(raw) = got else {
                continue; // missing chunk == fill value, which acc already holds
            };
            let t = now_ms();
            let vals = match &raw {
                Raw::Whole(b) => a.decode(ci, b, &want)?,
                Raw::Parts(ps) => {
                    let ps: Vec<(usize, &[u8])> = ps.iter().map(|(s, b)| (*s, &b[..])).collect();
                    a.decode_parts(ci, &ps)?
                }
            };
            let eff = a.clipped(ci); // decode() returns only the in-bounds box
            t_decode += now_ms() - t;
            let t = now_ms();
            let base: Vec<usize> = (0..rank).map(|i| ci[i] * a.chunks[i]).collect();
            acc.place(
                &vals,
                &eff,
                &base,
                &want,
                &ds,
                &off,
                (sx * sy, nc),
                &|v, c| quant(v, known.as_ref().map_or((0.0, 1.0), |r| r[c])),
            );
            t_place += now_ms() - t;
            // decoding is on the paint thread in the browser; let it paint
            crate::store::breathe().await;
        }
    }

    let t = now_ms();
    // only the first load of an image bins: the doc keeps those and never asks again
    let first = matches!(acc, Acc::F32(_));
    let (data, range) = match acc {
        Acc::U8(v) => (v, known.unwrap()),
        Acc::F32(v) => {
            // Per-channel data range, then quantise to u8 for a filterable texture.
            // Channels are whole planes, so the plane counter gives the channel —
            // no divide per voxel.
            let mut range = vec![(f32::INFINITY, f32::NEG_INFINITY); nc];
            for (p, plane) in v.chunks(sx * sy).enumerate() {
                let r = &mut range[p % nc];
                for x in plane {
                    if x.is_finite() {
                        r.0 = r.0.min(*x);
                        r.1 = r.1.max(*x);
                    }
                }
            }
            for r in &mut range {
                if !r.0.lt(&r.1) {
                    *r = (0.0, 1.0); // empty or all-NaN channel
                }
            }
            if is_label {
                range.iter_mut().for_each(|r| *r = (0.0, 255.0));
            }
            let mut data = vec![0u8; nvox];
            for (p, (dst, src)) in data.chunks_mut(sx * sy).zip(v.chunks(sx * sy)).enumerate() {
                let r = range[p % nc];
                for (o, x) in dst.iter_mut().zip(src) {
                    *o = quant(*x, r);
                }
            }
            (data, range)
        }
    };
    let timing = format!(
        "{:.0} ms — fetch {:.0} · decode {:.0} · place {:.0} · pack {:.0}",
        now_ms() - t0,
        t_fetch,
        t_decode,
        t_place,
        now_ms() - t,
    );
    progress.store(100, Ordering::Relaxed);
    // Channels are whole planes, so the plane counter gives the channel.
    let mut bins = vec![[0u32; 64]; nc];
    if !is_label && first {
        for (p, plane) in data.chunks(sx * sy).enumerate() {
            let b = &mut bins[p % nc];
            for x in plane {
                b[(*x >> 2) as usize] += 1;
            }
        }
    }
    let v = Arc::new(Volume {
        roi,
        level_dims,
        nc,
        data,
        range,
        bins,
    });
    cache.lock().unwrap().put_vol(vk, v.clone());
    Ok((v, timing))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Acc::place` copies rows, not voxels, and derives every index from the
    /// precomputed axis tables. Drive it over a full tczyx grid — pinned t, an
    /// interleaved channel axis, chunks that clip at every edge — and check each
    /// voxel of the ROI against the value the source array holds there.
    ///
    /// Run at every z step: a step has to keep its phase across chunk boundaries (the
    /// z chunk here is 3 deep, so a step of 2 lands on a different offset in each
    /// chunk it crosses) and the destination index has to be the *sample* number, not
    /// the plane number.
    #[test]
    fn place_lands_every_voxel_where_the_full_array_has_it() {
        for zstep in 1..=3 {
            place_case(zstep);
        }
    }

    fn place_case(zstep: usize) {
        let axes = ["t", "c", "z", "y", "x"];
        let shape = [3usize, 2, 5, 7, 11];
        let chunks = [1usize, 2, 3, 4, 5];
        let (rank, nc, t) = (5, 2, 1);
        let origin = [2usize, 1, 1]; // x, y, z
        let (sx, sy, zspan) = (6usize, 5usize, 4usize); // zspan is the box; sz is what is loaded
        let sz = zspan.div_ceil(zstep);

        // the value stored at a global position: its flat index in the whole array
        let at = |g: [usize; 5]| ((((g[0] * 2 + g[1]) * 5 + g[2]) * 7 + g[3]) * 11 + g[4]) as f32;

        // the same tables `load_roi` builds
        let want: Vec<Want> = (0..rank)
            .map(|i| match axes[i] {
                "x" => Want::new(origin[0], origin[0] + sx),
                "y" => Want::new(origin[1], origin[1] + sy),
                "z" => Want {
                    lo: origin[2],
                    hi: origin[2] + zspan,
                    step: zstep,
                },
                "c" => Want::new(0, nc),
                _ => Want::new(t, t + 1),
            })
            .collect();
        let (ds, off): (Vec<usize>, Vec<usize>) = (0..rank)
            .map(|i| match axes[i] {
                "x" => (1, origin[0]),
                "y" => (sx, origin[1]),
                "z" => (sx * sy * nc, origin[2]),
                "c" => (sx * sy, 0),
                _ => (0, 0),
            })
            .unzip();

        let mut acc = Acc::F32(vec![f32::NAN; sx * sy * sz * nc]);
        let mut bytes = Acc::U8(vec![0u8; sx * sy * sz * nc]);
        let grid: Vec<usize> = (0..rank).map(|i| shape[i].div_ceil(chunks[i])).collect();
        let mut ci = vec![0usize; rank];
        loop {
            let eff: Vec<usize> = (0..rank)
                .map(|i| chunks[i].min(shape[i] - ci[i] * chunks[i]))
                .collect();
            let base: Vec<usize> = (0..rank).map(|i| ci[i] * chunks[i]).collect();
            // the chunk's own voxels, C order over `eff`
            let n: usize = eff.iter().product();
            let vals: Vec<f32> = (0..n)
                .map(|mut f| {
                    let mut g = [0usize; 5];
                    for i in (0..rank).rev() {
                        g[i] = base[i] + f % eff[i];
                        f /= eff[i];
                    }
                    at(g)
                })
                .collect();
            let ident = |v: f32, _: usize| v as i64 as u8;
            acc.place(&vals, &eff, &base, &want, &ds, &off, (sx * sy, nc), &ident);
            bytes.place(&vals, &eff, &base, &want, &ds, &off, (sx * sy, nc), &ident);
            let mut i = rank;
            loop {
                if i == 0 {
                    break;
                }
                i -= 1;
                ci[i] += 1;
                if ci[i] < grid[i] {
                    break;
                }
                ci[i] = 0;
            }
            if ci.iter().all(|&c| c == 0) {
                break;
            }
        }

        let (Acc::F32(got), Acc::U8(got8)) = (&acc, &bytes) else {
            unreachable!()
        };
        for z in 0..sz {
            for c in 0..nc {
                for y in 0..sy {
                    for x in 0..sx {
                        let w = at([t, c, origin[2] + z * zstep, origin[1] + y, origin[0] + x]);
                        let i = ((z * nc + c) * sy + y) * sx + x;
                        assert_eq!(got[i], w, "step {zstep} z{z} c{c} y{y} x{x}");
                        assert_eq!(got8[i], w as i64 as u8, "byte step {zstep} z{z} c{c} y{y}");
                    }
                }
            }
        }
    }

    /// Not a test — a stopwatch. Hits a real IDR store, then loads the same ROI a
    /// second time off the warm chunk cache (the volume cache is dropped in between)
    /// so the printed decode/place numbers are pure CPU. Run it on both sides of a
    /// change: `plane` is the 5D browsing case, the rest the whole-level one.
    /// `cargo test --release loader_stopwatch -- --ignored --nocapture`
    #[test]
    #[ignore = "network"]
    fn loader_stopwatch() {
        let url = std::env::var("BENCH_STORE").unwrap_or_else(|_| {
            "https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0062A/6001240_labels.zarr".into()
        });
        let store = Store::Http(url);
        let img = pollster::block_on(load_image(&store, "")).unwrap();
        // the finest level that would fit a texture, so this runs on any store
        let lvl = (0..img.levels.len())
            .find(|&l| img.dims(l).iter().product::<usize>() <= 48 << 20)
            .unwrap_or(0);
        let d = img.dims(lvl);
        println!("axes {} · level {lvl} {:?}", img.axes.join(""), d);
        let roi = Roi {
            level: lvl,
            t: 0,
            origin: [0; 3],
            size: d,
            zstep: 1,
        };
        let cache = Arc::new(Mutex::new(Cache::default()));
        let p = Arc::new(AtomicU32::new(0));
        let (cold, t_cold) =
            pollster::block_on(load_roi(&store, &img, roi, None, &cache, &p)).unwrap();
        // the volume cache would answer the warm run outright; this is timing the
        // decode path, so keep only the compressed chunks
        cache.lock().unwrap().clear_vols();
        println!("cold  (f32 path) {t_cold}");
        let (_, t_warm) =
            pollster::block_on(load_roi(&store, &img, roi, Some(&cold.range), &cache, &p)).unwrap();
        println!("warm  (u8 path)  {t_warm}");

        // what a zoomed-in pan actually asks for: one corner of each shard
        let zoom = Roi {
            level: lvl,
            t: 0,
            origin: [0, 0, 0],
            size: [128, 128, d[2]],
            zstep: 1,
        };
        let (_, t_zoom) =
            pollster::block_on(load_roi(&store, &img, zoom, Some(&cold.range), &cache, &p))
                .unwrap();
        println!("zoom  (u8 path)  {t_zoom}");

        // one z plane at level 0, from a cold cache: the 5D browsing case. Where a
        // shard spans z (or t), this is the load that used to pull whole volumes
        // over the wire for one displayed plane.
        {
            cache.lock().unwrap().clear_all();
        }
        let plane = Roi {
            level: lvl,
            t: 0,
            origin: [0, 0, d[2] / 2],
            size: [d[0], d[1], 1],
            zstep: 1,
        };
        let (_, t_plane) =
            pollster::block_on(load_roi(&store, &img, plane, Some(&cold.range), &cache, &p))
                .unwrap();
        println!("plane (cold)      {t_plane}");
    }

    /// `t` is pinned by axis *name*, never by position, and it must not leak into the
    /// spatial ROI. Checked against a real tczyx store: the same spatial box at two
    /// timepoints has to come back as two different planes, and each has to equal the
    /// same window of a full read at that timepoint.
    /// `cargo test --release timepoint_picks_its_own_plane -- --ignored --nocapture`
    #[test]
    #[ignore = "network"]
    fn timepoint_picks_its_own_plane() {
        let store = Store::Http(
            "https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0051/\
             180712_H2B_22ss_Courtney1_20180712-163837_p00_c00_preview.zarr"
                .into(),
        );
        let img = pollster::block_on(load_image(&store, "")).unwrap();
        assert_eq!(img.axes.join(""), "tczyx");
        assert_eq!(img.len_of(0, "t"), 79);
        assert_eq!(img.dims(0), [333, 333, 201]); // x, y, z — t and c are not in here

        let cache = Arc::new(Mutex::new(Cache::default()));
        let p = Arc::new(AtomicU32::new(0));
        let load = |roi, fixed: Option<&[(f32, f32)]>| {
            pollster::block_on(load_roi(&store, &img, roi, fixed, &cache, &p))
                .unwrap()
                .0
        };
        let plane = |t, origin, size| Roi {
            level: 0,
            t,
            origin,
            size,
            zstep: 1,
        };
        // one z plane, whole x/y, at two well-separated timepoints
        let a = load(plane(0, [0, 0, 100], [333, 333, 1]), None);
        let b = load(plane(40, [0, 0, 100], [333, 333, 1]), Some(&a.range));
        assert_eq!(a.data.len(), 333 * 333);
        assert_ne!(a.data, b.data, "t=0 and t=40 returned the same voxels");

        // and a tile of t=40 must equal that window of the full t=40 plane
        let tile = load(plane(40, [100, 40, 100], [50, 30, 1]), Some(&a.range));
        for y in 0..30 {
            for x in 0..50 {
                assert_eq!(
                    b.data[(40 + y) * 333 + 100 + x],
                    tile.data[y * 50 + x],
                    "y{y} x{x}"
                );
            }
        }
    }

    /// v0.5 metadata goes through `ome_zarr_metadata`: axes, units and scales typed.
    #[test]
    fn parses_v0_5() {
        let attrs = serde_json::json!({"ome": {
            "version": "0.5",
            "multiscales": [{
                "name": "img",
                "axes": [{"name": "C", "type": "channel"},
                         {"name": "y", "type": "space", "unit": "micrometer"},
                         {"name": "x", "type": "space", "unit": "micrometer"}],
                "datasets": [{"path": "0", "coordinateTransformations":
                                 [{"type": "scale", "scale": [1.0, 0.5, 0.5]}]},
                             {"path": "1", "coordinateTransformations":
                                 [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]}]
            }],
            "omero": {"rdefs": {"defaultT": 3, "defaultZ": 7},
                      "channels": [{"label": "Dapi", "color": "0000FF", "active": false,
                                    "window": {"min": 0, "max": 100, "start": 5, "end": 90}}]}
        }});
        let o = parse_ome(&attrs);
        assert!(!o.legacy && o.has_image);
        assert_eq!(o.name, "img");
        assert_eq!(
            o.axes,
            [
                ("c".into(), String::new()),
                ("y".into(), "micrometer".into()),
                ("x".into(), "micrometer".into())
            ]
        );
        assert_eq!(o.datasets.len(), 2);
        assert_eq!(o.datasets[0].scale, [1.0, 0.5, 0.5]);
        assert_eq!(o.channels[0]["label"], "Dapi");
        // rdefs must survive omero being lifted out of the strict parse
        assert_eq!(
            (o.rdefs["defaultT"].as_u64(), o.rdefs["defaultZ"].as_u64()),
            (Some(3), Some(7))
        );
    }

    /// Pre-0.4 files have no axes and a version the crate rejects; the minimal reader
    /// still has to find the levels, their scales, and the omero channels.
    #[test]
    fn parses_pre_0_4() {
        let attrs = serde_json::json!({
            "multiscales": [{"version": "0.1", "datasets": [
                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 2.0]}]},
                {"path": "1"}]}],
            "omero": {"channels": [{"label": "GFP", "color": "00FF00",
                                    "window": {"min": 0, "max": 10, "start": 1, "end": 9}}]}
        });
        let o = parse_ome(&attrs);
        assert!(o.legacy && o.has_image && !o.is_label);
        assert_eq!(o.datasets.len(), 2);
        assert_eq!(o.datasets[0].scale, [1.0, 2.0]);
        assert!(o.axes.is_empty()); // caller falls back to the canonical tczyx tail
        assert_eq!(o.channels[0]["label"], "GFP");
    }

    /// A malformed `omero` must not cost us the spec metadata around it.
    #[test]
    fn bad_omero_does_not_poison_the_parse() {
        let attrs = serde_json::json!({"ome": {
            "version": "0.5",
            "multiscales": [{"axes": [{"name": "x", "type": "space"}],
                             "datasets": [{"path": "0", "coordinateTransformations":
                                 [{"type": "scale", "scale": [1.0]}]}]}],
            "omero": {"channels": [{"color": "#00FF00", "window": {"start": 1, "end": 9}}]}
        }});
        let o = parse_ome(&attrs);
        assert!(!o.legacy && o.has_image, "spec metadata survived");
        assert_eq!(o.axes, [("x".into(), String::new())]);
        assert_eq!(o.channels.len(), 1);
    }

    const SAMPLE: &str = "/home/davide.panzeri/Documents/ome-ngff-holoviews/QEHF1_CC307-1_H9c2_Hoechst_DHAP_A43-5_1-3um_358x163.imzml_deconvolved.ome.zarr";

    fn load(roi: Roi, fixed: Option<&[(f32, f32)]>) -> (Image, Arc<Volume>) {
        let store = Store::Dir(SAMPLE.into());
        let img = pollster::block_on(load_image(&store, "")).unwrap();
        let cache = Arc::new(Mutex::new(Cache::default()));
        let p = Arc::new(AtomicU32::new(0));
        let (v, _) = pollster::block_on(load_roi(&store, &img, roi, fixed, &cache, &p)).unwrap();
        (img, v)
    }

    /// The volume cache must hand back the same bytes, and must not hand back a
    /// volume quantised against a different range.
    #[test]
    fn cached_volume_matches_the_load_it_replaces() {
        let store = Store::Dir(SAMPLE.into());
        let img = pollster::block_on(load_image(&store, "")).unwrap();
        let cache = Arc::new(Mutex::new(Cache::default()));
        let p = Arc::new(AtomicU32::new(0));
        let roi = Roi {
            level: 0,
            t: 0,
            origin: [0; 3],
            size: [358, 163, 1],
            zstep: 1,
        };
        let go = |fixed: Option<&[(f32, f32)]>| {
            pollster::block_on(load_roi(&store, &img, roi, fixed, &cache, &p)).unwrap()
        };
        let (a, _) = go(None);
        let (b, t_b) = go(None);
        assert_eq!(t_b, "cached");
        // and it is the *same* allocation, not a copy of it — `Volume::data` runs to
        // hundreds of MB, so a hit that memcpys is a hit that is not worth having
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(a.data, b.data);
        assert_eq!(a.range, b.range);

        // a different quantisation range means different bytes: no hit
        let other: Vec<(f32, f32)> = a.range.iter().map(|r| (r.0, r.1 * 2.0)).collect();
        let (c, t_c) = go(Some(&other));
        assert_ne!(t_c, "cached");
        assert_ne!(a.data, c.data);
    }

    #[test]
    fn loads_the_sample_dataset() {
        let full = Roi {
            level: 0,
            t: 0,
            origin: [0; 3],
            size: [358, 163, 1],
            zstep: 1,
        };
        let (img, v) = load(full, None);
        assert_eq!(img.axes, ["t", "c", "y", "x"]);
        assert_eq!(img.channels.len(), 3);
        assert_eq!(img.voxel(0), [1.0, 1.3, 1.3]);
        assert_eq!(v.nc, 3);
        assert_eq!(v.data.len(), 358 * 163 * 3);
        assert!((v.range[0].1 - 1478.255).abs() < 1e-2, "{:?}", v.range);
        assert!(v.data.iter().filter(|b| **b > 0).count() > 1000);
    }

    /// A sub-region must hold exactly the same voxels as the matching window of the
    /// full read — this is what makes streaming tiles safe.
    #[test]
    fn roi_matches_the_full_read() {
        let (_, full) = load(
            Roi {
                level: 0,
                t: 0,
                origin: [0; 3],
                size: [358, 163, 1],
                zstep: 1,
            },
            None,
        );
        let roi = Roi {
            level: 0,
            t: 0,
            origin: [100, 40, 0],
            size: [50, 30, 1],
            zstep: 1,
        };
        let (_, part) = load(roi, Some(&full.range));
        assert_eq!(part.data.len(), 50 * 30 * 3);
        for c in 0..3 {
            for y in 0..30 {
                for x in 0..50 {
                    let a = full.data[(c * 163 + 40 + y) * 358 + 100 + x];
                    let b = part.data[(c * 30 + y) * 50 + x];
                    assert_eq!(a, b, "c{c} y{y} x{x}");
                }
            }
        }
    }

    /// A strided axis must skip whole chunks — that is where the saving is, not in
    /// the decode. With one z plane per chunk and a step of 4, three chunks in four
    /// hold nothing this load wants and must never be fetched.
    #[test]
    fn chunk_ids_skips_the_chunks_a_step_jumps_over() {
        let meta: Value = serde_json::from_str(
            r#"{"zarr_format":3,"node_type":"array","shape":[16,8],"data_type":"uint8",
                "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,8]}},
                "chunk_key_encoding":{"name":"default"},"fill_value":0,
                "codecs":[{"name":"bytes","configuration":{"endian":"little"}}]}"#,
        )
        .unwrap();
        let a = crate::zarr::Array::parse(&meta).unwrap();
        let ids = |step| {
            chunk_ids(
                &a,
                &[
                    Want {
                        lo: 2,
                        hi: 16,
                        step,
                    },
                    Want::new(0, 8),
                ],
            )
            .iter()
            .map(|ci| ci[0])
            .collect::<Vec<_>>()
        };
        assert_eq!(ids(1), (2..16).collect::<Vec<_>>());
        assert_eq!(ids(4), vec![2, 6, 10, 14]); // the phase is the ROI's origin, not 0
        assert_eq!(ids(20), vec![2]);
    }

    /// Eviction must drop the *least recently used* chunk, not everything: a
    /// prefetched neighbour arriving must not take the chunks on screen with it.
    #[test]
    fn eviction_keeps_what_was_used_last() {
        let mut c = Cache::default();
        let mb = Arc::new(vec![0u8; 8 << 20]);
        let n = budgets().0 / mb.len(); // exactly on budget: nothing evicted yet
        for i in 0..n {
            c.insert(format!("k{i}"), mb.clone());
        }
        assert_eq!(c.map.len(), n);
        c.get("k0").unwrap(); // k0 is now the newest, k1 the oldest
        for i in n..n + 2 {
            c.insert(format!("k{i}"), mb.clone());
        }
        assert!(c.bytes <= budgets().0 && c.bytes == c.map.len() * mb.len());
        assert!(c.get("k0").is_some(), "the touched entry was evicted");
        assert!(c.get("k1").is_none(), "the oldest entry survived");
        assert!(c.get(&format!("k{}", n + 1)).is_some());
    }
}
