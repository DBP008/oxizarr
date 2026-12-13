//! Export what is on screen: the raw voxels as TIFF in the store's own dtype, and
//! the rendered RGB as PNG — window, gamma, colormaps, label overlays, optional scale bar
//! and crosshair — at a chosen pyramid level rather than at screen resolution.
//!
//! The RGB is shaded on the CPU from the *raw* values, with the same maths as the
//! slice path of `shade()` in `shader.wgsl`. Two copies of one formula: change the
//! colormaps or the blend in one place and the other has to follow.

use crate::app::{fmt, in_plane, rescale, um_per};
use crate::ngff::{self, Cache, Chans, Cmap, Image, Roi, MAX_CHANNELS};
use crate::store::{Sink, Store};
use crate::tiff::{Meta, Px, Tiff};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, PartialEq)]
pub enum Format {
    Ome,
    ImageJ,
}

/// How one stored channel is drawn.
#[derive(Clone, Copy)]
pub struct Chan {
    pub on: bool,
    pub color: [f32; 3],
    pub cmap: Cmap,
    /// The display window, in stored units.
    pub lo: f32,
    pub hi: f32,
}

/// One image as it is drawn.
#[derive(Clone)]
pub struct Layer {
    pub store: Store,
    pub img: Image,
    /// Per stored channel.
    pub chans: Vec<Chan>,
    pub gamma: f32,
    /// How strongly it covers what is under it: 1 for the image itself.
    pub opacity: f32,
}

impl Layer {
    fn on(&self) -> Vec<usize> {
        (0..self.chans.len())
            .filter(|&c| self.chans[c].on)
            .collect()
    }
}

pub struct Job {
    /// File name stem.
    pub name: String,
    pub layer: Layer,
    /// Label images drawn on top, in order.
    pub overlays: Vec<Layer>,
    pub level: usize,
    /// Stored channels to write raw.
    pub raw_ch: Vec<usize>,
    /// Slice export: the view axis (0 XY, 1 XZ, 2 ZY) and its box at `level`, in ROI
    /// order (x, y, z), one voxel deep along the axis it slices.
    pub planes: Vec<(usize, [[usize; 2]; 3])>,
    /// Datacube export instead: XY planes over this z range (at `level`) and t range,
    /// each cropped to `planes[0]`'s x and y.
    pub cube: Option<([usize; 2], [usize; 2])>,
    pub t: usize,
    pub raw: bool,
    pub rgb: bool,
    pub scalebar: bool,
    pub montage: bool,
    /// Crosshair thickness in pixels, and where it is (normalised, z/y/x).
    pub cross: Option<(usize, [f32; 3])>,
    pub fmt: Format,
    pub cache: Arc<Mutex<Cache>>,
    /// The plane being loaded, 0..100, and how many planes are done.
    pub progress: Arc<AtomicU32>,
    pub done: Arc<AtomicU32>,
    pub stop: Arc<AtomicBool>,
}

impl Job {
    /// Planes this job loads: what the progress counts against.
    pub fn total(&self) -> usize {
        match self.cube {
            Some((z, t)) => (z[1] - z[0]) * (t[1] - t[0]),
            None => self.planes.len(),
        }
    }
}

/// Largest single plane load, all its channels as f32. A wasm tab has a 4 GB address
/// space, and the viewer already holds a few hundred MB.
const PLANE_BUDGET: usize = 1 << 30;
/// Largest file held in memory for a download, where the browser cannot stream.
const MEM_BUDGET: u64 = 1_500_000_000;

/// The rendered pixel: the colour and how much of it the image covers.
pub fn shade(px: &[(Chan, f32)], gamma: f32, label_img: bool) -> [f32; 4] {
    let n_on = px.len();
    let (mut acc, mut cov) = ([0f32; 3], 0f32);
    for &(c, v) in px {
        if c.cmap == Cmap::Labels {
            // the byte is the id, as `load_roi` packs it, so the colours match the screen
            let n = v as i64 as u8;
            if n == 0 {
                continue;
            }
            let l = hsv((n as f32 * 0.618_034).fract(), 0.72, 1.0);
            (0..3).for_each(|i| acc[i] += l[i]);
            cov = 1.0;
            continue;
        }
        // a label image without the labels map shows its bytes, as the screen does
        let v = if label_img {
            (v as i64 as u8) as f32
        } else {
            v
        };
        let t = ((v - c.lo) / (c.hi - c.lo).max(1e-12))
            .clamp(0.0, 1.0)
            .powf(gamma);
        let mut rgb = colormap(c.cmap, t, c.color);
        if n_on > 1 && c.cmap as u8 > 1 {
            rgb = rgb.map(|x| x * t);
        }
        (0..3).for_each(|i| acc[i] += rgb[i]);
        cov = cov.max(t);
    }
    [acc[0], acc[1], acc[2], cov]
}

fn hsv(h: f32, s: f32, v: f32) -> [f32; 3] {
    [0.0, 2.0 / 3.0, 1.0 / 3.0].map(|o| {
        let k = (h + o).fract() * 6.0;
        v * (1.0 + s * (((k - 3.0).abs() - 1.0).clamp(0.0, 1.0) - 1.0))
    })
}

/// `colormap()` in `shader.wgsl`, coefficient for coefficient.
fn colormap(m: Cmap, t: f32, solid: [f32; 3]) -> [f32; 3] {
    let c: [[f32; 3]; 7] = match m {
        Cmap::Gray => return [t; 3],
        Cmap::Viridis => [
            [0.2777, 0.0054, 0.3341],
            [0.1051, 1.4046, 1.3846],
            [-0.3309, 0.2148, 0.0951],
            [-4.6342, -5.7991, -19.3324],
            [6.2283, 14.1799, 56.6906],
            [4.7764, -13.7451, -65.3530],
            [-5.4355, 4.6459, 26.3124],
        ],
        Cmap::Plasma => [
            [0.0587, 0.0233, 0.5433],
            [2.1765, 0.2384, 0.7540],
            [-2.6895, -7.4559, 3.1108],
            [6.1303, 42.3462, -28.5189],
            [-11.1074, -82.6663, 60.1398],
            [10.0231, 71.4136, -54.0722],
            [-3.6587, -22.9315, 18.1919],
        ],
        Cmap::Inferno => [
            [0.0002, 0.0017, -0.0195],
            [0.1065, 0.5640, 3.9327],
            [11.6025, -3.9729, -15.9424],
            [-41.7040, 17.4364, 44.3541],
            [77.1629, -33.4024, -81.8073],
            [-71.3194, 32.6261, 73.2095],
            [25.1311, -12.2427, -23.0703],
        ],
        Cmap::Magma => [
            [-0.0021, -0.0007, -0.0054],
            [0.2517, 0.6775, 2.4940],
            [8.3537, -3.5777, 0.3145],
            [-27.6687, 14.2647, -13.6492],
            [52.1761, -27.9436, 12.9442],
            [-50.7685, 29.0466, 4.2342],
            [18.6557, -11.4898, -5.6020],
        ],
        Cmap::Solid | Cmap::Labels => return solid.map(|x| x * t),
    };
    [0, 1, 2].map(|i| {
        let mut r = c[6][i];
        for k in (0..6).rev() {
            r = c[k][i] + t * r;
        }
        r.clamp(0.0, 1.0)
    })
}

/// The scale bar's length: the round number (1, 2, 5 × 10ⁿ) nearest `raw`.
pub fn nice(raw: f64) -> f64 {
    let mag = 10f64.powf(raw.log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|m| m * mag)
        .min_by(|a, b| (a - raw).abs().total_cmp(&(b - raw).abs()))
        .unwrap()
}

/// An RGB image, 3 bytes a pixel.
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

impl Rgb {
    fn new(w: usize, h: usize) -> Rgb {
        Rgb {
            w,
            h,
            px: vec![0; w * h * 3],
        }
    }
    /// Lays `c` over the pixel at `a` of its strength.
    fn blend(&mut self, x: usize, y: usize, c: [f32; 3], a: f32) {
        if x >= self.w || y >= self.h {
            return;
        }
        let i = (y * self.w + x) * 3;
        for (p, c) in self.px[i..i + 3].iter_mut().zip(c) {
            let d = *p as f32 / 255.0;
            *p = ((d * (1.0 - a) + c.clamp(0.0, 1.0) * a) * 255.0).round() as u8;
        }
    }
    fn rect(&mut self, x: usize, y: usize, w: usize, h: usize, c: [f32; 3], a: f32) {
        for j in y..(y + h).min(self.h) {
            for i in x..(x + w).min(self.w) {
                self.blend(i, j, c, a);
            }
        }
    }

    /// A bar of a round physical length in the bottom-left corner, labelled. `upp` is
    /// the physical size of one pixel, `unit` its display symbol.
    pub fn scale_bar(&mut self, upp: f64, unit: &str) {
        let raw = self.w as f64 * 0.15 * upp;
        if !(raw.is_finite() && raw > 0.0) {
            return;
        }
        let len = nice(raw);
        let px = (len / upp).round() as usize;
        let s = (self.w.min(self.h) / 300).max(1); // glyph pixel size
        let (m, th) = (8 * s, 2 * s);
        if px < 8 || px + 2 * m > self.w || 7 * s + th + 3 * m > self.h {
            return;
        }
        let y = self.h - m - th;
        let (shown, u) = rescale(len, unit);
        let label = format!("{} {u}", fmt(shown));
        let tw = label.chars().count() * 6 * s - s;
        let tx = (m + px / 2).saturating_sub(tw / 2);
        let ty = y - 2 * s - 7 * s;
        // a dark halo, so the bar reads on a bright image too
        for (dx, dy, c, a) in [(s, s, [0.0; 3], 0.6), (0, 0, [1.0; 3], 1.0)] {
            self.rect(m + dx, y + dy, px, th, c, a);
            self.text(tx + dx, ty + dy, s, &label, c, a);
        }
    }

    fn text(&mut self, x: usize, y: usize, s: usize, txt: &str, c: [f32; 3], a: f32) {
        for (n, ch) in txt.chars().enumerate() {
            let Some(g) = glyph(ch) else { continue };
            for (r, row) in g.iter().enumerate() {
                for b in 0..5 {
                    if row >> (4 - b) & 1 == 1 {
                        self.rect(x + n * 6 * s + b * s, y + r * s, s, s, c, a);
                    }
                }
            }
        }
    }

    /// Nearest-neighbour resample to `w` × `h`.
    fn resize(&self, w: usize, h: usize) -> Rgb {
        let mut o = Rgb::new(w, h);
        for y in 0..h {
            let sy = (y * self.h / h.max(1)).min(self.h - 1);
            for x in 0..w {
                let sx = (x * self.w / w.max(1)).min(self.w - 1);
                let (i, j) = ((y * w + x) * 3, (sy * self.w + sx) * 3);
                o.px[i..i + 3].copy_from_slice(&self.px[j..j + 3]);
            }
        }
        o
    }

    fn paste(&mut self, o: &Rgb, x: usize, y: usize) {
        for r in 0..o.h.min(self.h.saturating_sub(y)) {
            let n = o.w.min(self.w.saturating_sub(x)) * 3;
            let d = ((y + r) * self.w + x) * 3;
            self.px[d..d + n].copy_from_slice(&o.px[r * o.w * 3..r * o.w * 3 + n]);
        }
    }
}

/// 5×7 glyphs for what a scale bar label can hold: a number from `fmt` and a unit.
fn glyph(c: char) -> Option<[u8; 7]> {
    Some(match c {
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [30, 1, 1, 14, 1, 1, 30],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 30, 1, 1, 17, 14],
        '6' => [6, 8, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 2, 12],
        '.' => [0, 0, 0, 0, 0, 12, 12],
        '-' => [0, 0, 0, 31, 0, 0, 0],
        '+' => [0, 4, 4, 31, 4, 4, 0],
        'e' => [0, 0, 14, 17, 31, 16, 14],
        'µ' => [0, 0, 17, 17, 17, 30, 16],
        'n' => [0, 0, 22, 25, 17, 17, 17],
        'm' => [0, 0, 26, 21, 21, 21, 21],
        'c' => [0, 0, 14, 16, 16, 17, 14],
        'p' => [0, 0, 30, 17, 30, 16, 16],
        'x' => [0, 0, 17, 10, 4, 10, 17],
        'Å' => [4, 10, 14, 17, 31, 17, 17],
        ' ' => [0; 7],
        _ => return None,
    })
}

/// One plane of a layer, per requested stored channel, as `w × h` row-major in the
/// view's own orientation (`in_plane`): what the screen shows, the right way up.
async fn load_plane(
    l: &Layer,
    level: usize,
    axis: usize,
    bx: [[usize; 2]; 3],
    t: usize,
    chans: &[usize],
    job: &Job,
) -> Result<(usize, usize, Vec<Vec<f32>>), String> {
    let size = bx.map(|b| b[1] - b[0]);
    let (ha, va) = in_plane(axis);
    let (hr, vr) = (2 - ha, 2 - va);
    let (w, h) = (size[hr], size[vr]);
    if w * h * chans.len().min(MAX_CHANNELS) * 4 > PLANE_BUDGET {
        return Err(format!(
            "a {w}×{h} plane is past the {} MB a load may take — crop to the view or pick a coarser level",
            PLANE_BUDGET >> 20
        ));
    }
    let (sx, sy) = (size[0], size[1]);
    let mut out = vec![];
    // the loader packs at most the shader's 16 slots at a time
    for group in chans.chunks(MAX_CHANNELS) {
        let roi = Roi {
            level,
            t: t.min(l.img.len_of(level, "t").saturating_sub(1)),
            origin: bx.map(|b| b[0]),
            size,
            zstep: 1,
            ch: Chans::of(group.iter().copied()),
        };
        let buf = ngff::load_raw(&l.store, &l.img, roi, &job.cache, &job.progress).await?;
        let nc = group.len();
        for k in 0..nc {
            let mut p = Vec::with_capacity(w * h);
            for j in 0..h {
                for i in 0..w {
                    let mut q = [0usize; 3];
                    q[hr] = i;
                    q[vr] = j;
                    p.push(buf[(q[2] * nc + k) * sx * sy + q[1] * sx + q[0]]);
                }
            }
            out.push(p);
        }
    }
    Ok((w, h, out))
}

/// Shades one plane of `l` and lays it over `img` at the layer's opacity.
async fn render(
    img: &mut Rgb,
    l: &Layer,
    level: usize,
    axis: usize,
    bx: [[usize; 2]; 3],
    t: usize,
    job: &Job,
) -> Result<(), String> {
    let on = l.on();
    if on.is_empty() {
        return Ok(());
    }
    let (w, h, vals) = load_plane(l, level, axis, bx, t, &on, job).await?;
    let mut px = vec![];
    for y in 0..h.min(img.h) {
        for x in 0..w.min(img.w) {
            let i = y * w + x;
            px.clear();
            px.extend(on.iter().zip(&vals).map(|(&c, v)| (l.chans[c], v[i])));
            let s = shade(&px, l.gamma, l.img.is_label);
            img.blend(x, y, [s[0], s[1], s[2]], s[3] * l.opacity);
        }
    }
    Ok(())
}

/// The level of an overlay with the same grid as the image's `level`: label images
/// share the host's pyramid, but nothing says they have to.
fn twin(o: &Image, host: &Image, level: usize) -> Option<usize> {
    (0..o.levels.len()).find(|&l| o.dims(l) == host.dims(level))
}

/// A file written front to back, one page at a time.
struct Out {
    sink: Sink,
    tiff: Tiff,
    k: usize,
}

fn ext(f: Format) -> &'static str {
    match f {
        Format::Ome => "ome.tif",
        Format::ImageJ => "tif",
    }
}

/// Rendered RGB goes out as PNG — for figures and other programs; the TIFFs are the
/// raw data. `ppm` is pixels per metre, if the store says what a pixel is.
async fn write_png(name: &str, im: &Rgb, ppm: Option<f64>) -> Result<String, String> {
    let mut out = vec![];
    let mut e = png::Encoder::new(&mut out, im.w as u32, im.h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.set_compression(png::Compression::Fast);
    if let Some(p) = ppm {
        let p = p.round() as u32;
        e.set_pixel_dims(Some(png::PixelDimensions {
            xppu: p,
            yppu: p,
            unit: png::Unit::Meter,
        }));
    }
    let mut w = e.write_header().map_err(|e| e.to_string())?;
    w.write_image_data(&im.px).map_err(|e| e.to_string())?;
    w.finish().map_err(|e| e.to_string())?;
    let mut sink = Sink::open(name).await?;
    sink.write(&out).await?;
    sink.finish().await
}

/// Pixels per metre for a pixel `phys` units wide.
fn ppm(phys: f64, unit: &str) -> Option<f64> {
    um_per(unit).map(|u| 1e6 / (phys * u))
}

async fn open(name: &str, m: &Meta, spp: usize, pages: usize, f: Format) -> Result<Out, String> {
    let (desc, res) = match f {
        // ImageJ reads pixels per unit straight off XResolution, with no unit tag
        Format::ImageJ => (
            m.imagej(),
            if m.unit == "px" {
                (0.0, 1)
            } else {
                (1.0 / m.phys[0], 1)
            },
        ),
        // everyone else wants centimetres; OME readers take the XML anyway
        Format::Ome => (
            m.ome_xml(),
            um_per(&m.unit).map_or((0.0, 1), |u| (1e4 / (m.phys[0] * u), 3)),
        ),
    };
    let tiff = Tiff::new(
        (m.w, m.h, spp),
        m.px,
        pages,
        &desc,
        res,
        f == Format::ImageJ,
    )?;
    let mut sink = Sink::open(name).await?;
    if sink.in_memory() && tiff.total() > MEM_BUDGET {
        return Err(format!(
            "{name} is {:.1} GB, too big to hold in memory for a download — \
             Chrome or Edge stream it to a folder instead",
            tiff.total() as f64 / 1e9
        ));
    }
    sink.write(&tiff.head()).await?;
    Ok(Out { sink, tiff, k: 0 })
}

impl Out {
    async fn push(&mut self, bytes: &[u8]) -> Result<(), String> {
        debug_assert_eq!(bytes.len(), self.tiff.plane_bytes());
        self.sink.write(bytes).await?;
        self.sink.write(&self.tiff.page(self.k)).await?;
        self.k += 1;
        Ok(())
    }
}

/// Runs an export. Returns where the files went.
pub async fn run(job: Job) -> Result<String, String> {
    let l = &job.layer;
    let img = &l.img;
    let level = job.level;
    let vox = img.voxel(level); // z, y, x
    let unit = crate::app::unit(&img.unit());
    let px_type = Px::of(img.levels[level].array.dtype);
    let mut notes = vec![
        ("source".to_string(), l.store.name()),
        ("level".into(), level.to_string()),
        ("gamma".into(), l.gamma.to_string()),
    ];
    for (c, ch) in img.channels.iter().enumerate() {
        let k = &l.chans[c];
        notes.push((
            format!("channel {c} {}", ch.label),
            format!(
                "{} window {}..{} cmap {}",
                if k.on { "on" } else { "off" },
                k.lo,
                k.hi,
                k.cmap.name()
            ),
        ));
    }
    // overlays whose grid matches; the rest are named in the result rather than
    // painted somewhere they do not belong
    let mut skipped = vec![];
    let overlays: Vec<(&Layer, usize)> = job
        .overlays
        .iter()
        .filter_map(|o| {
            let t = twin(&o.img, img, level);
            if t.is_none() {
                skipped.push(o.img.name.clone());
            }
            t.map(|t| (o, t))
        })
        .collect();
    let meta = |w: usize,
                h: usize,
                czt: [usize; 3],
                phys: [f64; 3],
                rgb: bool,
                notes: &[(String, String)]| Meta {
        name: job.name.clone(),
        w,
        h,
        czt,
        px: if rgb { Px::U8 } else { px_type },
        phys,
        unit: unit.clone(),
        channels: job
            .raw_ch
            .iter()
            .map(|&c| {
                (
                    img.channels[c].label.clone(),
                    l.chans[c].color,
                    (l.chans[c].lo, l.chans[c].hi),
                )
            })
            .collect(),
        rgb,
        notes: notes.to_vec(),
    };
    let (tag, f) = (ext(job.fmt), job.fmt);
    let mut wrote = vec![];
    let stopped = || job.stop.load(Ordering::Relaxed);

    if let Some((zr, tr)) = job.cube {
        let bx0 = job.planes[0].1;
        let (w, h) = (bx0[0][1] - bx0[0][0], bx0[1][1] - bx0[1][0]);
        let (nz, nt) = (zr[1] - zr[0], tr[1] - tr[0]);
        let mut notes = notes.clone();
        notes.push((
            "origin".into(),
            format!("x {} y {} z {} t {}", bx0[0][0], bx0[1][0], zr[0], tr[0]),
        ));
        let phys = [vox[2] as f64, vox[1] as f64, vox[0] as f64];
        let stem = format!(
            "{}_z{}-{}_t{}-{}",
            job.name,
            zr[0],
            zr[1] - 1,
            tr[0],
            tr[1] - 1
        );
        let nc = job.raw_ch.len();
        let mut raw = match job.raw && nc > 0 {
            true => Some(
                open(
                    &format!("{stem}.{tag}"),
                    &meta(w, h, [nc, nz, nt], phys, false, &notes),
                    1,
                    nc * nz * nt,
                    f,
                )
                .await?,
            ),
            false => None,
        };
        'cube: for t in tr[0]..tr[1] {
            for z in zr[0]..zr[1] {
                if stopped() {
                    break 'cube;
                }
                let mut bx = bx0;
                bx[2] = [z, z + 1];
                if let Some(o) = raw.as_mut() {
                    let (_, _, v) = load_plane(l, level, 0, bx, t, &job.raw_ch, &job).await?;
                    for p in v {
                        o.push(&px_type.encode(&p)).await?;
                    }
                }
                if job.rgb {
                    let mut im = Rgb::new(w, h);
                    render(&mut im, l, level, 0, bx, t, &job).await?;
                    for &(ov, lv) in &overlays {
                        render(&mut im, ov, lv, 0, bx, t, &job).await?;
                    }
                    if job.scalebar {
                        im.scale_bar(vox[2] as f64, &unit);
                    }
                    let n = format!("{stem}_z{z}_t{t}_rgb.png");
                    wrote.push(write_png(&n, &im, ppm(vox[2] as f64, &unit)).await?);
                }
                job.done.fetch_add(1, Ordering::Relaxed);
            }
        }
        // a cancelled cube still closes its files; they hold whole pages up to the
        // cut, and the IFD chain was planned for the rest, so say what it is
        if let Some(o) = raw {
            wrote.push(o.sink.finish().await?);
        }
        if stopped() {
            return Err(format!("cancelled — {} is incomplete", wrote.join(", ")));
        }
    } else {
        let mut tiles = vec![];
        for &(axis, bx) in &job.planes {
            if stopped() {
                return Err("cancelled".into());
            }
            let (ha, va) = in_plane(axis);
            let (hr, vr) = (2 - ha, 2 - va);
            let (w, h) = (bx[hr][1] - bx[hr][0], bx[vr][1] - bx[vr][0]);
            let n = 2 - axis;
            let phys = [hr, vr, n].map(|r| vox[2 - r] as f64);
            let view = ["XY", "XZ", "ZY"][axis];
            let mut notes = notes.clone();
            notes.push(("view".into(), view.into()));
            notes.push((
                "origin".into(),
                format!("x {} y {} z {} t {}", bx[0][0], bx[1][0], bx[2][0], job.t),
            ));
            let stem = format!(
                "{}_t{}_{}{}_{view}",
                job.name,
                job.t,
                ["z", "y", "x"][axis],
                bx[n][0]
            );
            if job.raw && !job.raw_ch.is_empty() {
                let nc = job.raw_ch.len();
                let (_, _, v) = load_plane(l, level, axis, bx, job.t, &job.raw_ch, &job).await?;
                let mut o = open(
                    &format!("{stem}.{tag}"),
                    &meta(w, h, [nc, 1, 1], phys, false, &notes),
                    1,
                    nc,
                    f,
                )
                .await?;
                for p in v {
                    o.push(&px_type.encode(&p)).await?;
                }
                wrote.push(o.sink.finish().await?);
            }
            if job.rgb || job.montage {
                let mut im = Rgb::new(w, h);
                render(&mut im, l, level, axis, bx, job.t, &job).await?;
                for &(ov, lv) in &overlays {
                    render(&mut im, ov, lv, axis, bx, job.t, &job).await?;
                }
                if let Some((th, at)) = job.cross {
                    let dims = img.dims(level);
                    let at_px = |a: usize| {
                        let r = 2 - a;
                        ((at[a] * dims[r] as f32) as usize).saturating_sub(bx[r][0])
                    };
                    let (cx, cy) = (at_px(ha), at_px(va));
                    let half = th / 2;
                    im.rect(cx.saturating_sub(half), 0, th, h, [1.0; 3], 0.5);
                    im.rect(0, cy.saturating_sub(half), w, th, [1.0; 3], 0.5);
                }
                if job.rgb {
                    let mut one = Rgb {
                        w,
                        h,
                        px: im.px.clone(),
                    };
                    if job.scalebar {
                        one.scale_bar(phys[0], &unit);
                    }
                    wrote.push(
                        write_png(&format!("{stem}_rgb.png"), &one, ppm(phys[0], &unit)).await?,
                    );
                }
                tiles.push((axis, im));
            }
            job.done.fetch_add(1, Ordering::Relaxed);
        }
        if job.montage && tiles.len() == 3 {
            let m = montage(&tiles, vox);
            let mut m = m;
            if job.scalebar {
                m.scale_bar(vox[2] as f64, &unit);
            }
            let phys = [vox[2] as f64, vox[2] as f64, vox[0] as f64];
            let stem = format!("{}_t{}_ortho", job.name, job.t);
            wrote.push(write_png(&format!("{stem}_rgb.png"), &m, ppm(phys[0], &unit)).await?);
        }
    }
    let mut msg = format!("exported {}", wrote.join(", "));
    if !skipped.is_empty() {
        msg += &format!(
            " — overlay(s) {} skipped: no level on this grid",
            skipped.join(", ")
        );
    }
    Ok(msg)
}

/// A screenshot of the 3D view: RGB at screen resolution, with nothing physical to say.
pub async fn shot(name: &str, w: usize, h: usize, px: &[u8]) -> Result<String, String> {
    let im = Rgb {
        w,
        h,
        px: px.to_vec(),
    };
    write_png(&format!("{name}.png"), &im, None).await
}

/// The Ortho layout — XY top left, ZY to its right, XZ under it — with z stretched
/// to the in-plane pixel so the three share one scale, as they do on screen.
fn montage(tiles: &[(usize, Rgb)], vox: [f32; 3]) -> Rgb {
    let get = |a: usize| &tiles.iter().find(|t| t.0 == a).unwrap().1;
    let (xy, xz, zy) = (get(0), get(1), get(2));
    // ZY's horizontal is z, measured in y pixels; XZ's vertical is z, in x pixels
    let zy = zy.resize(
        ((zy.w as f32 * vox[0] / vox[1]).round() as usize).max(1),
        zy.h,
    );
    let xz = xz.resize(
        xz.w,
        ((xz.h as f32 * vox[0] / vox[2]).round() as usize).max(1),
    );
    let gap = (xy.w.max(xy.h) / 200).max(2);
    let left = xy.w.max(xz.w);
    let mut m = Rgb::new(left + gap + zy.w, xy.h.max(zy.h) + gap + xz.h);
    m.paste(xy, 0, 0);
    m.paste(&zy, left + gap, 0);
    m.paste(&xz, 0, xy.h.max(zy.h) + gap);
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chan(cmap: Cmap, lo: f32, hi: f32) -> Chan {
        Chan {
            on: true,
            color: [1.0, 0.5, 0.0],
            cmap,
            lo,
            hi,
        }
    }

    /// The window maps lo to black and hi to the full colour, gamma bends the middle,
    /// and a label id of 0 covers nothing.
    #[test]
    fn cpu_shade_matches_the_window() {
        let c = chan(Cmap::Solid, 100.0, 200.0);
        assert_eq!(shade(&[(c, 50.0)], 1.0, false), [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(shade(&[(c, 300.0)], 1.0, false), [1.0, 0.5, 0.0, 1.0]);
        let mid = shade(&[(c, 150.0)], 2.0, false);
        assert!((mid[0] - 0.25).abs() < 1e-6, "{mid:?}");
        // gray is t itself; viridis' ends are its documented colours
        assert_eq!(
            shade(&[(chan(Cmap::Gray, 0.0, 1.0), 0.5)], 1.0, false)[..3],
            [0.5; 3]
        );
        let v = shade(&[(chan(Cmap::Viridis, 0.0, 1.0), 0.0)], 1.0, false);
        assert!((v[0] - 0.2777).abs() < 1e-3 && (v[2] - 0.3341).abs() < 1e-3);
        // labels: 0 is transparent, anything else is fully covered
        let l = chan(Cmap::Labels, 0.0, 255.0);
        assert_eq!(shade(&[(l, 0.0)], 1.0, true)[3], 0.0);
        assert_eq!(shade(&[(l, 7.0)], 1.0, true)[3], 1.0);
    }

    #[test]
    fn scale_bar_lands_on_a_nice_length() {
        assert_eq!(nice(130.0), 100.0);
        assert_eq!(nice(0.18), 0.2);
        assert_eq!(nice(4.0), 5.0);
        // 1000 px wide at 0.5 µm a pixel: 75 µm wanted, 50 drawn → 100 px of bar
        let mut im = Rgb::new(1000, 400);
        im.scale_bar(0.5, "µm");
        let s = 1; // 400 px tall: the smallest glyph size
        let y = 400 - 8 * s - 1;
        let lit: Vec<usize> = (0..1000)
            .filter(|&x| im.px[(y * 1000 + x) * 3] == 255)
            .collect();
        assert_eq!(lit.len(), 100);
        assert_eq!(lit[0], 8 * s);
    }

    /// A real export, slice and cube, from the network sample store: every file it
    /// names exists and an independent reader finds the pages and sizes it should.
    /// `OXIZARR_EXPORT_DIR` keeps the files, to open them in Fiji or tifffile.
    #[test]
    #[ignore = "network"]
    fn exports_a_real_store() {
        let store = Store::Http(std::env::var("OXIZARR_STORE").unwrap_or_else(|_| {
            "https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0062A/6001240_labels.zarr".into()
        }));
        let img = pollster::block_on(ngff::load_image(&store, "")).unwrap();
        let dir = std::env::var("OXIZARR_EXPORT_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir().join("oxizarr-export-test"));
        std::fs::create_dir_all(&dir).unwrap();
        let level = 2;
        let d = img.dims(level);
        let layer = Layer {
            store,
            chans: img
                .channels
                .iter()
                .map(|c| Chan {
                    on: true,
                    color: c.color,
                    cmap: c.cmap,
                    lo: c.lo,
                    hi: c.hi,
                })
                .collect(),
            img: img.clone(),
            gamma: 1.0,
            opacity: 1.0,
        };
        let zc = d[2] / 2;
        let job = |fmt, cube, planes: Vec<(usize, [[usize; 2]; 3])>| Job {
            name: dir.join("t").display().to_string(),
            layer: layer.clone(),
            overlays: vec![],
            level,
            raw_ch: (0..img.channels.len()).collect(),
            planes,
            cube,
            t: 0,
            raw: true,
            rgb: true,
            scalebar: true,
            montage: true,
            cross: Some((2, [0.5; 3])),
            fmt,
            cache: Arc::new(Mutex::new(Cache::default())),
            progress: Arc::default(),
            done: Arc::default(),
            stop: Arc::default(),
        };
        let pages = |p: &str| {
            let f = std::fs::File::open(p).unwrap();
            let mut r = ::tiff::decoder::Decoder::new(std::io::BufReader::new(f)).unwrap();
            let (mut n, dims) = (1, r.dimensions().unwrap());
            while r.more_images() {
                r.next_image().unwrap();
                n += 1;
            }
            (n, dims)
        };
        let full = |a: usize| {
            let mut b = d.map(|n| [0, n]);
            b[2 - a] = [d[2 - a] / 2, d[2 - a] / 2 + 1];
            b
        };
        let ortho = vec![(0, full(0)), (1, full(1)), (2, full(2))];
        let msg = pollster::block_on(run(job(Format::Ome, None, ortho))).unwrap();
        let nc = img.channels.len();
        let (n, wh) = pages(
            &dir.join(format!("t_t0_z{zc}_XY.ome.tif"))
                .display()
                .to_string(),
        );
        assert_eq!((n, wh), (nc, (d[0] as u32, d[1] as u32)), "{msg}");
        for f in [
            format!("t_t0_x{}_ZY_rgb.png", d[0] / 2),
            "t_t0_ortho_rgb.png".into(),
        ] {
            assert!(dir.join(&f).exists(), "{f}: {msg}");
        }

        let cube = Some(([1, 4], [0, 1]));
        let msg = pollster::block_on(run(job(Format::ImageJ, cube, vec![(0, full(0))]))).unwrap();
        let (n, _) = pages(&dir.join("t_z1-3_t0-0.tif").display().to_string());
        assert_eq!(n, nc * 3, "{msg}");
        for z in 1..4 {
            assert!(
                dir.join(format!("t_z1-3_t0-0_z{z}_t0_rgb.png")).exists(),
                "{msg}"
            );
        }
    }

    #[test]
    fn png_reads_back() {
        let im = Rgb {
            w: 3,
            h: 2,
            px: (0..18).collect(),
        };
        let p = std::env::temp_dir().join(format!("oxizarr_{}.png", std::process::id()));
        pollster::block_on(write_png(&p.display().to_string(), &im, Some(10_000.0))).unwrap();
        let mut r = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&p).unwrap()))
            .read_info()
            .unwrap();
        let mut buf = vec![0; r.output_buffer_size().unwrap()];
        r.next_frame(&mut buf).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!(buf, im.px);
        assert_eq!(r.info().pixel_dims.unwrap().xppu, 10_000);
    }
}
