//! OME-NGFF model: image discovery (plain image / HCS plate / bioformats2raw series),
//! multiscales + omero metadata, and loading a region of interest into a 3D volume.
use crate::store::Store;
use crate::zarr::Array;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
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

impl Cmap {
    pub const ALL: [Cmap; 7] = [
        Cmap::Solid,
        Cmap::Gray,
        Cmap::Viridis,
        Cmap::Plasma,
        Cmap::Inferno,
        Cmap::Magma,
        Cmap::Labels,
    ];
    pub fn name(self) -> &'static str {
        [
            "solid", "gray", "viridis", "plasma", "inferno", "magma", "labels",
        ][self as usize]
    }

    /// A colour that stands for this map in the UI: its midpoint, which is what
    /// tells viridis from plasma at a glance. `Solid` has no colour of its own.
    pub fn tint(self) -> Option<[f32; 3]> {
        Some(match self {
            Cmap::Solid => return None,
            Cmap::Gray => [0.85, 0.85, 0.85],
            Cmap::Viridis => [0.13, 0.57, 0.55],
            Cmap::Plasma => [0.80, 0.28, 0.47],
            Cmap::Inferno => [0.73, 0.21, 0.33],
            Cmap::Magma => [0.72, 0.21, 0.48],
            Cmap::Labels => [0.55, 0.80, 0.45],
        })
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
}

/// Loaded voxels for one ROI. Channels are interleaved along the texture's z axis
/// (`layer = z * nc + c`) so the whole thing is a single 3D texture.
pub struct Volume {
    pub roi: Roi,
    /// Size of the level this came from, so the ROI can be placed in the full image.
    pub level_dims: [usize; 3],
    pub nc: usize,
    pub data: Vec<u8>,
    pub range: Vec<(f32, f32)>,
}

/// Compressed chunks kept around so panning and scrubbing don't refetch.
#[derive(Default)]
pub struct Cache {
    map: HashMap<String, Arc<Vec<u8>>>,
    bytes: usize,
}

impl Cache {
    // ponytail: drop everything once over budget. An LRU only pays off if this thrashes.
    fn insert(&mut self, key: String, v: Arc<Vec<u8>>) {
        if self.bytes > 96 << 20 {
            self.map.clear();
            self.bytes = 0;
        }
        self.bytes += v.len();
        self.map.insert(key, v);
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

fn hex(s: &str) -> Option<[f32; 3]> {
    let s = s.trim_start_matches('#');
    (s.len() >= 6).then(|| {
        let v = |i: usize| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or(255) as f32 / 255.0;
        [v(0), v(2), v(4)]
    })
}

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

/// User attributes of a zarr group, whichever spec version wrote them.
async fn group_attrs(store: &Store, path: &str) -> Option<Value> {
    if let Some(j) = get_json(store, &join(path, "zarr.json")).await {
        let a = j.get("attributes").cloned().unwrap_or(Value::Null);
        return Some(a.get("ome").cloned().unwrap_or(a));
    }
    get_json(store, &join(path, ".zattrs")).await
}

/// Lists the images a store offers: plate wells, bioformats2raw series, or just one.
pub async fn discover(store: &Store) -> Result<Vec<Source>, String> {
    let attrs = group_attrs(store, "")
        .await
        .ok_or("no zarr.json or .zattrs at this location")?;
    let one = vec![Source {
        label: "image".into(),
        path: String::new(),
    }];
    if attrs.get("multiscales").is_some() {
        return Ok(one);
    }
    if let Some(wells) = attrs["plate"]["wells"].as_array() {
        let v: Vec<Source> = wells
            .iter()
            .filter_map(|w| w["path"].as_str())
            .map(|p| Source {
                label: p.into(),
                path: p.into(),
            })
            .collect();
        if !v.is_empty() {
            return Ok(v);
        }
    }
    if attrs.get("bioformats2raw.layout").is_some() {
        let mut v = Vec::new();
        // no index file in this layout: probe series until one is missing
        for i in 0..64 {
            let p = i.to_string();
            if group_attrs(store, &p).await.is_none() {
                break;
            }
            v.push(Source {
                label: format!("series {i}"),
                path: p,
            });
        }
        if !v.is_empty() {
            return Ok(v);
        }
    }
    Ok(one)
}

/// Walks down `well` / `plate` / `bioformats2raw` groups until an image is found.
async fn resolve(store: &Store, mut path: String) -> Result<(String, Value), String> {
    for _ in 0..4 {
        let attrs = group_attrs(store, &path)
            .await
            .ok_or_else(|| format!("no group metadata at `{path}`"))?;
        if attrs.get("multiscales").is_some() {
            return Ok((path, attrs));
        }
        let next = attrs["well"]["images"][0]["path"]
            .as_str()
            .or_else(|| attrs["plate"]["wells"][0]["path"].as_str())
            .map(String::from)
            .or_else(|| attrs.get("bioformats2raw.layout").map(|_| "0".to_string()))
            .ok_or_else(|| format!("`{path}` is not an OME-NGFF image"))?;
        path = join(&path, &next);
    }
    Err("could not find an image in this store".into())
}

pub async fn load_image(store: &Store, path: &str) -> Result<Image, String> {
    let (prefix, attrs) = resolve(store, path.to_string()).await?;
    let ms = &attrs["multiscales"][0];
    let is_label = attrs.get("image-label").is_some();
    // an image may carry segmentation masks in a `labels` subgroup
    let mut labels = Vec::new();
    if !is_label {
        if let Some(l) = group_attrs(store, &join(&prefix, "labels")).await {
            for n in l["labels"].as_array().map(|v| &v[..]).unwrap_or(&[]) {
                if let Some(n) = n.as_str() {
                    labels.push(join(&prefix, &format!("labels/{n}")));
                }
            }
        }
    }

    let mut axes: Vec<String> = vec![];
    let mut units: Vec<String> = vec![];
    if let Some(list) = ms["axes"].as_array() {
        for a in list {
            axes.push(a["name"].as_str().unwrap_or("?").to_lowercase());
            units.push(a["unit"].as_str().unwrap_or("").into());
        }
    }
    let name = ms["name"].as_str().unwrap_or("").to_string();

    let mut levels = Vec::new();
    for d in ms["datasets"]
        .as_array()
        .ok_or("multiscales without datasets")?
    {
        let p = d["path"].as_str().unwrap_or("0").to_string();
        let full = join(&prefix, &p);
        let j = match get_json(store, &join(&full, "zarr.json")).await {
            Some(j) => j,
            None => get_json(store, &join(&full, ".zarray"))
                .await
                .ok_or(format!("array metadata missing for level `{p}`"))?,
        };
        let array = Array::parse(&j)?;
        let mut scale: Vec<f32> = d["coordinateTransformations"]
            .as_array()
            .and_then(|ts| ts.iter().find(|t| t["type"] == "scale"))
            .and_then(|t| t["scale"].as_array().cloned())
            .map(|v| v.iter().map(|x| x.as_f64().unwrap_or(1.0) as f32).collect())
            .unwrap_or_default();
        scale.resize(array.shape.len(), 1.0);
        levels.push(Level {
            path: p,
            array,
            scale,
        });
    }
    if levels.is_empty() {
        return Err("no resolution levels".into());
    }

    let rank = levels[0].array.shape.len();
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
    let omero = attrs["omero"]["channels"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let channels = (0..nc.min(MAX_CHANNELS))
        .map(|i| {
            let o = omero.get(i);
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
                cmap: if is_label { Cmap::Labels } else { Cmap::Solid },
                dmin,
                dmax,
                lo: w("start", dmin),
                hi: w("end", dmax),
                on: o.is_none_or(|o| o["active"].as_bool().unwrap_or(true)),
            }
        })
        .collect();

    Ok(Image {
        name,
        is_label,
        labels,
        prefix,
        axes,
        units,
        levels,
        channels,
    })
}

/// Reads the chunks covering `roi` and packs them into a u8 volume.
pub async fn load_roi(
    store: &Store,
    img: &Image,
    roi: Roi,
    // quantisation range per channel; pass the previous volume's so a timelapse
    // keeps a stable brightness instead of auto-levelling every frame
    fixed: Option<&[(f32, f32)]>,
    cache: &Arc<Mutex<Cache>>,
    progress: &Arc<AtomicU32>,
) -> Result<Volume, String> {
    let lv = &img.levels[roi.level];
    let (a, rank) = (&lv.array, lv.array.shape.len());
    let pre = join(&img.prefix, &lv.path);
    let level_dims = img.dims(roi.level);
    let nc = img.len_of(roi.level, "c").min(MAX_CHANNELS);
    let (sx, sy, sz) = (roi.size[0], roi.size[1], roi.size[2]);
    if sx == 0 || sy == 0 || sz == 0 {
        return Err("empty region".into());
    }

    let mut acc = vec![a.fill; sx * sy * sz * nc];
    // Axes we do not display (t, and anything unrecognised) are pinned to one index.
    let pin: Vec<Option<usize>> = (0..rank)
        .map(|i| match img.axes[i].as_str() {
            "x" | "y" | "z" | "c" => None,
            "t" => Some(roi.t.min(a.shape[i].saturating_sub(1))),
            _ => Some(0),
        })
        .collect();
    // Voxel range this ROI needs, per array axis.
    let want: Vec<(usize, usize)> = (0..rank)
        .map(|i| match img.axes[i].as_str() {
            "x" => (roi.origin[0], roi.origin[0] + sx),
            "y" => (roi.origin[1], roi.origin[1] + sy),
            "z" => (roi.origin[2], roi.origin[2] + sz),
            "c" => (0, nc),
            _ => {
                let p = pin[i].unwrap_or(0);
                (p, p + 1)
            }
        })
        .collect();

    let mut chunk_ids: Vec<Vec<usize>> = vec![vec![]];
    for (i, &(lo, hi)) in want.iter().enumerate() {
        let range: Vec<usize> = (lo / a.chunks[i]..hi.div_ceil(a.chunks[i])).collect();
        chunk_ids = chunk_ids
            .iter()
            .flat_map(|p| range.iter().map(move |r| [p.clone(), vec![*r]].concat()))
            .collect();
    }

    // the cache is shared between open images, so keys carry the store they came from
    let ck = store.name();
    let total = chunk_ids.len().max(1);
    let mut done = 0;
    // 16 requests in flight: a z-stack is hundreds of chunks, and one round trip each
    // makes remote stores unusable.
    for batch in chunk_ids.chunks(16) {
        progress.store((done * 100 / total) as u32, Ordering::Relaxed);
        done += batch.len();
        let fetched = futures_util::future::join_all(batch.iter().map(|ci| {
            let key = format!("{pre}/{}", a.key(ci));
            let ck = format!("{ck}#{key}");
            let hit = cache.lock().unwrap().map.get(&ck).cloned();
            async move {
                match hit {
                    Some(v) => Some((ck, v, false)),
                    None => store.get(&key).await.map(|b| (ck, Arc::new(b), true)),
                }
            }
        }))
        .await;

        for (ci, got) in batch.iter().zip(fetched) {
            let Some((key, raw, fresh)) = got else {
                continue; // missing chunk == fill value, which acc already holds
            };
            if fresh {
                cache.lock().unwrap().insert(key, raw.clone());
            }
            let vals = a.decode(ci, &raw)?;
            let cs = a.clipped(ci); // decode() returns only the in-bounds box
            let mut idx = vec![0usize; rank];
            'elem: for v in vals {
                let mut ok = true;
                let (mut x, mut y, mut z, mut c) = (0, 0, 0, 0);
                for i in 0..rank {
                    let g = ci[i] * a.chunks[i] + idx[i];
                    if g < want[i].0 || g >= want[i].1 {
                        ok = false;
                        break;
                    }
                    match img.axes[i].as_str() {
                        "x" => x = g - roi.origin[0],
                        "y" => y = g - roi.origin[1],
                        "z" => z = g - roi.origin[2],
                        "c" => c = g,
                        _ => {}
                    }
                }
                if ok {
                    acc[((z * nc + c) * sy + y) * sx + x] = v;
                }
                // odometer over the chunk's shape
                for i in (0..rank).rev() {
                    idx[i] += 1;
                    if idx[i] < cs[i] {
                        continue 'elem;
                    }
                    idx[i] = 0;
                }
                break;
            }
        }
    }

    // Per-channel data range, then quantise to u8 for a filterable texture everywhere.
    let mut range = vec![(f32::INFINITY, f32::NEG_INFINITY); nc];
    for (i, v) in acc.iter().enumerate() {
        if v.is_finite() {
            let r = &mut range[i / (sx * sy) % nc];
            r.0 = r.0.min(*v);
            r.1 = r.1.max(*v);
        }
    }
    for r in &mut range {
        if !r.0.lt(&r.1) {
            *r = (0.0, 1.0); // empty or all-NaN channel
        }
    }
    if let Some(f) = fixed {
        for (r, f) in range.iter_mut().zip(f) {
            *r = *f;
        }
    }
    // label ids must survive as ids: wrap them into the byte instead of rescaling,
    // which is what a random colour table does with them anyway
    let data: Vec<u8> = if img.is_label {
        range.iter_mut().for_each(|r| *r = (0.0, 255.0));
        acc.iter().map(|v| *v as i64 as u8).collect()
    } else {
        acc.iter()
            .enumerate()
            .map(|(i, v)| {
                let (lo, hi) = range[i / (sx * sy) % nc];
                (((v - lo) / (hi - lo)).clamp(0.0, 1.0) * 255.0) as u8
            })
            .collect()
    };
    progress.store(100, Ordering::Relaxed);
    Ok(Volume {
        roi,
        level_dims,
        nc,
        data,
        range,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "/home/davide.panzeri/Documents/ome-ngff-holoviews/QEHF1_CC307-1_H9c2_Hoechst_DHAP_A43-5_1-3um_358x163.imzml_deconvolved.ome.zarr";

    fn load(roi: Roi, fixed: Option<&[(f32, f32)]>) -> (Image, Volume) {
        let store = Store::Dir(SAMPLE.into());
        let img = pollster::block_on(load_image(&store, "")).unwrap();
        let cache = Arc::new(Mutex::new(Cache::default()));
        let p = Arc::new(AtomicU32::new(0));
        let v = pollster::block_on(load_roi(&store, &img, roi, fixed, &cache, &p)).unwrap();
        (img, v)
    }

    #[test]
    fn loads_the_sample_dataset() {
        let full = Roi {
            level: 0,
            t: 0,
            origin: [0; 3],
            size: [358, 163, 1],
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
            },
            None,
        );
        let roi = Roi {
            level: 0,
            t: 0,
            origin: [100, 40, 0],
            size: [50, 30, 1],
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
}
