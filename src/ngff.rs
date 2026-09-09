//! OME-NGFF model: multiscales/omero metadata, and loading one (level, timepoint)
//! into a single 3D u8 volume with the channels packed along z.
use crate::store::Store;
use crate::zarr::Array;
use serde_json::Value;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

pub const MAX_CHANNELS: usize = 16;

#[derive(Clone)]
pub struct Channel {
    pub label: String,
    pub color: [f32; 3],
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

#[derive(Clone)]
pub struct Image {
    pub name: String,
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
    /// Physical size of one voxel along z, y, x at this level.
    pub fn voxel(&self, level: usize) -> [f32; 3] {
        let s = &self.levels[level].scale;
        let g = |n: &str| self.axis(n).and_then(|i| s.get(i).copied()).unwrap_or(1.0);
        [g("z"), g("y"), g("x")]
    }
    pub fn unit(&self) -> String {
        self.axis("x")
            .and_then(|i| self.units.get(i).cloned())
            .unwrap_or_default()
    }
}

/// Volume for one timepoint: dims are x,y,z; channels are interleaved along the
/// texture's z axis (`layer = z * nc + c`) so the whole thing is one 3D texture.
pub struct Volume {
    pub dims: [usize; 3],
    pub nc: usize,
    pub data: Vec<u8>,
    pub range: Vec<(f32, f32)>,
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

async fn get_json(store: &Store, key: &str) -> Option<Value> {
    serde_json::from_slice(&store.get(key).await?).ok()
}

pub async fn load_image(store: &Store) -> Result<Image, String> {
    // v3 puts user attributes under `attributes.ome`; v2 keeps them in `.zattrs`.
    let (root, attrs) = match get_json(store, "zarr.json").await {
        Some(j) => {
            let a = j.get("attributes").cloned().unwrap_or(Value::Null);
            (j, a.get("ome").cloned().unwrap_or(a))
        }
        None => (
            Value::Null,
            get_json(store, ".zattrs")
                .await
                .ok_or("no zarr.json or .zattrs at this location")?,
        ),
    };
    let _ = root;

    let ms = attrs["multiscales"].get(0).cloned();
    let mut axes: Vec<String> = vec![];
    let mut units: Vec<String> = vec![];
    let mut paths: Vec<(String, Vec<f32>)> = vec![];
    let mut name = String::new();
    if let Some(ms) = &ms {
        name = ms["name"].as_str().unwrap_or("").into();
        if let Some(list) = ms["axes"].as_array() {
            for a in list {
                axes.push(a["name"].as_str().unwrap_or("?").to_lowercase());
                units.push(a["unit"].as_str().unwrap_or("").into());
            }
        }
        for d in ms["datasets"]
            .as_array()
            .ok_or("multiscales without datasets")?
        {
            let p = d["path"].as_str().unwrap_or("0").to_string();
            let scale = d["coordinateTransformations"]
                .as_array()
                .and_then(|ts| ts.iter().find(|t| t["type"] == "scale"))
                .and_then(|t| t["scale"].as_array().cloned())
                .map(|v| v.iter().map(|x| x.as_f64().unwrap_or(1.0) as f32).collect())
                .unwrap_or_default();
            paths.push((p, scale));
        }
    } else {
        paths.push((String::new(), vec![])); // plain array, no multiscales
    }

    let mut levels = Vec::new();
    for (p, mut scale) in paths {
        let pre = if p.is_empty() {
            String::new()
        } else {
            format!("{p}/")
        };
        let j = match get_json(store, &format!("{pre}zarr.json")).await {
            Some(j) => j,
            None => get_json(store, &format!("{pre}.zarray"))
                .await
                .ok_or(format!("array metadata missing for level `{p}`"))?,
        };
        let array = Array::parse(&j)?;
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
                    .unwrap_or(FALLBACK[i % FALLBACK.len()]),
                dmin,
                dmax,
                lo: w("start", dmin),
                hi: w("end", dmax),
                on: o.map_or(true, |o| o["active"].as_bool().unwrap_or(true)),
            }
        })
        .collect();

    Ok(Image {
        name,
        axes,
        units,
        levels,
        channels,
    })
}

/// Reads every chunk of one timepoint at one resolution level and packs it into a
/// u8 volume. Whole-level loads only: pick a coarse level for big data.
pub async fn load_volume(
    store: &Store,
    img: &Image,
    level: usize,
    t: usize,
    // quantisation range per channel; pass the previous volume's so a timelapse
    // keeps a stable brightness instead of auto-levelling every frame
    fixed: Option<&[(f32, f32)]>,
    progress: &Arc<AtomicU32>,
) -> Result<Volume, String> {
    let lv = &img.levels[level];
    let (a, rank) = (&lv.array, lv.array.shape.len());
    let pre = if lv.path.is_empty() {
        String::new()
    } else {
        format!("{}/", lv.path)
    };
    let ax = |n: &str| img.axis(n);
    let dim = |n: &str| ax(n).map_or(1, |i| a.shape[i]);
    let (nx, ny, nz) = (dim("x"), dim("y"), dim("z"));
    let nc = dim("c").min(MAX_CHANNELS);
    if nx == 0 || ny == 0 {
        return Err("image has an empty x or y axis".into());
    }

    let mut acc = vec![a.fill; nx * ny * nz * nc];
    let grid = a.grid();
    // Axes we do not display (t, and anything unrecognised) are pinned to one index.
    let pin: Vec<Option<usize>> = (0..rank)
        .map(|i| match img.axes[i].as_str() {
            "x" | "y" | "z" | "c" => None,
            "t" => Some(t.min(a.shape[i].saturating_sub(1))),
            _ => Some(0),
        })
        .collect();

    let mut chunk_ids: Vec<Vec<usize>> = vec![vec![]];
    for i in 0..rank {
        let range: Vec<usize> = match pin[i] {
            Some(v) => vec![v / a.chunks[i]],
            None => (0..grid[i]).collect(),
        };
        chunk_ids = chunk_ids
            .iter()
            .flat_map(|p| range.iter().map(move |r| [p.clone(), vec![*r]].concat()))
            .collect();
    }

    let total = chunk_ids.len().max(1);
    let mut done = 0;
    // 16 requests in flight: a z-stack is hundreds of chunks, and one round trip each
    // makes remote stores unusable.
    for batch in chunk_ids.chunks(16) {
        progress.store((done * 100 / total) as u32, Ordering::Relaxed);
        done += batch.len();
        let fetched = futures_util::future::join_all(batch.iter().map(|ci| {
            let key = format!("{pre}{}", a.key(ci));
            async move { store.get(&key).await }
        }))
        .await;
        for (ci, raw) in batch.iter().zip(fetched) {
            let Some(raw) = raw else {
                continue; // missing chunk == fill value, which acc already holds
            };
            let vals = a.decode(&raw)?;
            // walk the chunk in C order, mapping each element to its slot in `acc`
            let cs = &a.chunks;
            let mut idx = vec![0usize; rank];
            'elem: for v in vals {
                let mut ok = true;
                let (mut x, mut y, mut z, mut c) = (0, 0, 0, 0);
                for i in 0..rank {
                    let g = ci[i] * cs[i] + idx[i];
                    if g >= a.shape[i] {
                        ok = false;
                        break;
                    }
                    match img.axes[i].as_str() {
                        "x" => x = g,
                        "y" => y = g,
                        "z" => z = g,
                        "c" => c = g,
                        _ => {
                            if Some(g) != pin[i] {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if ok && c < nc {
                    acc[((z * nc + c) * ny + y) * nx + x] = v;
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

    // Per-channel data range, then quantise to u8 for a filterable texture on every backend.
    let mut range = vec![(f32::INFINITY, f32::NEG_INFINITY); nc];
    for (i, v) in acc.iter().enumerate() {
        if v.is_finite() {
            let r = &mut range[i / (nx * ny) % nc];
            r.0 = r.0.min(*v);
            r.1 = r.1.max(*v);
        }
    }
    for r in &mut range {
        if !(r.0 < r.1) {
            *r = (0.0, 1.0);
        }
    }
    if let Some(f) = fixed {
        for (r, f) in range.iter_mut().zip(f) {
            *r = *f;
        }
    }
    let data = acc
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let (lo, hi) = range[i / (nx * ny) % nc];
            (((v - lo) / (hi - lo)).clamp(0.0, 1.0) * 255.0) as u8
        })
        .collect();
    progress.store(100, Ordering::Relaxed);
    Ok(Volume {
        dims: [nx, ny, nz.max(1)],
        nc,
        data,
        range,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_the_sample_dataset() {
        let store = Store::Dir(
            "/home/davide.panzeri/Documents/ome-ngff-holoviews/QEHF1_CC307-1_H9c2_Hoechst_DHAP_A43-5_1-3um_358x163.imzml_deconvolved.ome.zarr".into(),
        );
        let img = pollster::block_on(load_image(&store)).unwrap();
        assert_eq!(img.axes, ["t", "c", "y", "x"]);
        assert_eq!(img.channels.len(), 3);
        assert_eq!(img.voxel(0), [1.0, 1.3, 1.3]);
        let p = Arc::new(AtomicU32::new(0));
        let v = pollster::block_on(load_volume(&store, &img, 0, 0, None, &p)).unwrap();
        assert_eq!(v.dims, [358, 163, 1]);
        assert_eq!(v.nc, 3);
        assert_eq!(v.data.len(), 358 * 163 * 3);
        assert!((v.range[0].1 - 1478.255).abs() < 1e-2, "{:?}", v.range);
        assert_eq!(v.data.iter().filter(|b| **b > 0).count() > 1000, true);
    }
}
