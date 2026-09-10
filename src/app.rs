use crate::ngff::{self, Cache, Channel, Cmap, Image, Roi, Source, Volume};
use crate::render::{Draw, Resources, Uni, TILES, VIEWS};
use crate::store::{spawn, Store};
use eframe::egui_wgpu;
use egui::{Color32, RichText, Vec2};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

#[derive(PartialEq, Clone, Copy)]
pub enum Mode {
    Two,
    Ortho,
    Three,
}

enum Msg {
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    Open(Store),
    Sources(u64, Box<Result<Vec<Source>, String>>),
    Image(u64, Box<Result<Image, String>>),
    Base(u64, Box<Result<Volume, String>>),
    Detail(u64, Box<Result<Volume, String>>),
}

impl Msg {
    /// The image this message is about. `Open` has none: it is handled before this.
    fn id(&self) -> u64 {
        match self {
            Msg::Sources(id, _) | Msg::Image(id, _) | Msg::Base(id, _) | Msg::Detail(id, _) => *id,
            Msg::Open(_) => unreachable!(),
        }
    }
}

/// Pan/zoom for one slice view. Centre is in normalised plane coords.
#[derive(Clone, Copy)]
struct View {
    c: [f32; 2],
    zoom: f32,
}
impl Default for View {
    fn default() -> Self {
        View {
            c: [0.5, 0.5],
            zoom: 1.0,
        }
    }
}

/// What a slice view showed last frame: units per pixel, plane offset and span.
#[derive(Clone, Copy, Default)]
struct Placed {
    upp: f32,
    off: [f32; 2],
    scale: [f32; 2],
    live: bool,
}

/// Where and how one viewport was drawn, so an overlay can be painted on top of it
/// with exactly the same geometry.
#[derive(Clone, Copy)]
struct Panel {
    rect: egui::Rect,
    p0: [f32; 4],
    p1: [f32; 4],
}

#[derive(PartialEq, Clone, Copy)]
enum Drag {
    None,
    Pan,
    Cross,
}

// =========================================================================
// One open image: its data, its view state, and its slice of the renderer.
// =========================================================================

struct Doc {
    id: u64,
    title: String,
    tx: Sender<Msg>,
    cache: Arc<Mutex<Cache>>,
    max_3d: usize,
    progress: Arc<AtomicU32>,

    store: Store,
    sources: Vec<Source>,
    source: usize,
    img: Option<Image>,

    base: Option<Arc<Volume>>,
    detail: Option<Arc<Volume>>,
    base_gen: u64,
    detail_gen: u64,
    busy_base: bool,
    busy_detail: bool,
    /// ROI a detail load is in flight for, the last one asked for, and when it may start.
    pending: Option<Roi>,
    last_want: Option<Roi>,
    due: f64,
    /// When a scrubbed timepoint may load. `INFINITY` when nothing is waiting.
    base_due: f64,
    /// The ROI whose neighbours are already being warmed, and the flag that calls a
    /// warm-up off the moment a real load needs the network.
    prefetched: Option<Roi>,
    stop_prefetch: Arc<AtomicBool>,
    norm: Option<Vec<(f32, f32)>>,

    status: String,
    /// Where the last streamed load's time went. Shown under the status line.
    timing: String,
    visible: bool,
    base_level: usize,
    t: usize,
    playing: bool,
    mode: Mode,
    /// Crosshair position, normalised, in z / y / x order.
    cross: [f32; 3],
    views: [View; 3],
    placed: [Placed; 3],
    drag: Drag,
    cam: (f32, f32, f32), // yaw, pitch, distance
    gamma: f32,
    steps: i32,
    /// First uniform slot this image's viewports write to; set when tiling.
    slot_base: u64,
    /// True until the first image loads, when the mode is still up for grabs.
    fresh: bool,
    /// Drawn on top of this image instead of in a pane of its own.
    overlay_on: Option<u64>,
    opacity: f32,
    panels: Vec<Panel>,
}

impl Doc {
    fn new(id: u64, store: Store, mode: Mode, tx: Sender<Msg>, app: &App) -> Doc {
        let title = store
            .name()
            .trim_end_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or("image")
            .to_string();
        Doc {
            id,
            title,
            tx,
            cache: app.cache.clone(),
            max_3d: app.max_3d,
            progress: Arc::new(AtomicU32::new(0)),
            store,
            sources: vec![],
            source: 0,
            img: None,
            base: None,
            detail: None,
            base_gen: 0,
            detail_gen: 0,
            busy_base: true,
            busy_detail: false,
            prefetched: None,
            stop_prefetch: Arc::new(AtomicBool::new(false)),
            pending: None,
            last_want: None,
            due: 0.0,
            base_due: f64::INFINITY,
            norm: None,
            status: "reading…".into(),
            timing: String::new(),
            visible: true,
            base_level: 0,
            t: 0,
            playing: false,
            mode,
            cross: [0.5; 3],
            views: [View::default(); 3],
            placed: [Placed::default(); 3],
            drag: Drag::None,
            cam: (0.7, 0.4, 2.5),
            gamma: 1.0,
            steps: 192,
            slot_base: 0,
            fresh: true,
            overlay_on: None,
            opacity: 0.6,
            panels: vec![],
        }
    }

    // ---- loading ---------------------------------------------------------

    fn discover(&self, ctx: &egui::Context) {
        let (store, tx, ctx, id) = (self.store.clone(), self.tx.clone(), ctx.clone(), self.id);
        spawn(async move {
            let r = ngff::discover(&store).await;
            let _ = tx.send(Msg::Sources(id, Box::new(r)));
            ctx.request_repaint();
        });
    }

    fn open_source(&mut self, ctx: &egui::Context) {
        let Some(src) = self.sources.get(self.source).cloned() else {
            return;
        };
        self.img = None;
        self.base = None;
        self.detail = None;
        self.norm = None;
        self.prefetched = None;
        self.busy_base = true;
        let (store, tx, ctx, id) = (self.store.clone(), self.tx.clone(), ctx.clone(), self.id);
        spawn(async move {
            let r = ngff::load_image(&store, &src.path).await;
            let _ = tx.send(Msg::Image(id, Box::new(r)));
            ctx.request_repaint();
        });
    }

    /// How coarsely to sample z, for a load at `level`.
    ///
    /// A pyramid level does not have to downsample z, and often does not: `idr0066`
    /// keeps all 1937 planes at every level, so at level 4 a z voxel is 5 µm against
    /// 105 µm in plane. Loading all of them spends the whole texture budget on an axis
    /// nothing can resolve, and `fits()` then pays for it by coarsening x and y —
    /// which are the axes you are actually looking at.
    ///
    /// So sample z at the level's own in-plane voxel size: the box is unchanged, it is
    /// just no longer 20× oversampled along one axis. A slice view picks the nearest
    /// sampled plane, so the crosshair can land up to half a step away — half an
    /// in-plane voxel, by construction. 2D is exempt: there the whole point is the
    /// exact plane, and its box is one chunk deep anyway.
    fn zstep(&self, level: usize) -> usize {
        let Some(img) = self.img.as_ref() else { return 1 };
        if self.mode == Mode::Two {
            return 1;
        }
        let v = img.voxel(level); // (z, y, x)
        if v[0] <= 0.0 {
            return 1;
        }
        ((v[2].max(v[1]) / v[0]).round() as usize).max(1)
    }

    fn fits(&self, d: [usize; 3], nc: usize) -> bool {
        d[0] <= self.max_3d
            && d[1] <= self.max_3d
            && d[2] * nc <= self.max_3d
            && d[0] * d[1] * d[2] * nc <= 48 << 20
    }

    fn request(&mut self, roi: Roi, detail: bool, ctx: &egui::Context) {
        let Some(img) = self.img.clone() else { return };
        self.stop_prefetch.store(true, Ordering::Relaxed);
        if detail {
            self.busy_detail = true;
            self.pending = Some(roi);
        } else {
            self.busy_base = true;
        }
        self.progress.store(0, Ordering::Relaxed);
        let (store, tx, ctx, id) = (self.store.clone(), self.tx.clone(), ctx.clone(), self.id);
        let (cache, norm, p) = (self.cache.clone(), self.norm.clone(), self.progress.clone());
        spawn(async move {
            let r = ngff::load_roi(&store, &img, roi, norm.as_deref(), &cache, &p).await;
            let m = if detail {
                Msg::Detail(id, Box::new(r))
            } else {
                Msg::Base(id, Box::new(r))
            };
            let _ = tx.send(m);
            ctx.request_repaint();
        });
    }

    /// The overview to hold: the coarsest level, whole in Ortho and 3D, but only the
    /// z slab in view in 2D.
    ///
    /// Levels do not have to downsample z, and often do not: `idr0066` keeps all 1937
    /// planes at every level, so its coarsest level is still 194 stored objects and
    /// ~250 MB of inflation. In 2D none of it is on screen but one plane. The slab is
    /// one chunk deep, so scrubbing z inside a chunk costs nothing and crossing one
    /// costs a chunk.
    fn base_roi(&self) -> Option<Roi> {
        let img = self.img.as_ref()?;
        let dims = img.dims(self.base_level);
        let mut roi = Roi {
            level: self.base_level,
            t: self.t,
            origin: [0; 3],
            size: dims,
            zstep: self.zstep(self.base_level),
        };
        if self.mode == Mode::Two && dims[2] > 1 {
            let g = img
                .axis("z")
                .map_or(1, |i| img.levels[self.base_level].array.grain()[i].max(1));
            let z = ((self.cross[0] * dims[2] as f32) as usize).min(dims[2] - 1);
            roi.origin[2] = z / g * g;
            roi.size[2] = g.min(dims[2] - roi.origin[2]);
        }
        Some(roi)
    }

    fn load_base(&mut self, ctx: &egui::Context) {
        let Some(roi) = self.base_roi() else { return };
        self.detail = None;
        self.pending = None;
        self.request(roi, false, ctx);
    }

    fn on_image(&mut self, img: Image, ctx: &egui::Context) {
        let v = img.voxel(0);
        self.status = format!(
            "{}{} level(s) · axes {} · voxel {:.3}×{:.3}×{:.3} {}",
            if img.legacy {
                "pre-0.4 metadata · "
            } else {
                ""
            },
            img.levels.len(),
            img.axes.join(""),
            v[2],
            v[1],
            v[0],
            unit(&img.unit()),
        );
        // a label image's own name is usually just "0", and some writers use "/";
        // in both cases the name we derived from the store is the better one
        if img.name.chars().any(char::is_alphanumeric) && !img.is_label {
            self.title = img.name.clone();
        }
        // the coarsest level is the whole-image context texture
        self.base_level = img.levels.len() - 1;
        let nc = img.channels.len().max(1);
        if !self.fits(img.dims(self.base_level), nc) {
            self.busy_base = false;
            self.status = "coarsest level is too big for this GPU".into();
            self.img = Some(img);
            return;
        }
        // omero's saved view, where there is one: some timelapses are blank at t=0
        self.t = img.start_t.min(img.len_of(0, "t").saturating_sub(1));
        self.views = [View::default(); 3];
        self.cross = [0.5; 3];
        if let Some(z) = img.start_z {
            let nz = img.dims(0)[2];
            self.cross[0] = ((z as f32 + 0.5) / nz as f32).clamp(0.0, 1.0);
        }
        // Always open in 2D: Ortho needs all three axes at once, so it settles on a
        // much coarser level. Let the user ask for it.
        if self.fresh {
            self.fresh = false;
            self.mode = Mode::Two;
        }
        self.img = Some(img);
        self.load_base(ctx);
    }

    fn on_base(&mut self, v: Volume, gen: u64) {
        // An empty volume has no range to lock: `Volume::range` falls back to (0, 1)
        // for a channel it found no signal in, and locking that blows every later
        // timepoint out to full intensity. `idr0044A/4007801` opens on t=0, which is
        // blank; its data starts around t=100.
        // ponytail: whole-volume, not per-channel — a permanently blank channel
        // alongside a live one keeps re-levelling. Per-channel needs `norm` to hold
        // an Option per channel, all the way through `load_roi`'s `fixed`.
        if self.norm.is_none() && v.data.iter().any(|&b| b != 0) {
            self.norm = Some(v.range.clone());
            if let Some(img) = self.img.as_mut() {
                for (c, r) in img.channels.iter_mut().zip(&v.range) {
                    c.dmin = r.0;
                    c.dmax = r.1;
                    c.lo = c.lo.clamp(r.0, r.1);
                    c.hi = c.hi.clamp(r.0, r.1);
                    if c.hi <= c.lo {
                        (c.lo, c.hi) = *r;
                    }
                }
            }
        }
        self.base_gen = gen;
        self.base = Some(Arc::new(v));
    }

    // ---- streaming -------------------------------------------------------

    /// Normalised interval of the image each axis needs, given the live viewports.
    fn visible_box(&self) -> [[f32; 2]; 3] {
        let mut r = [[1.0f32, 0.0f32]; 3];
        let mut add = |ax: usize, a: f32, b: f32| {
            r[ax][0] = r[ax][0].min(a);
            r[ax][1] = r[ax][1].max(b);
        };
        if self.mode == Mode::Three {
            return [[0.0, 1.0]; 3];
        }
        let axes: &[usize] = if self.mode == Mode::Two {
            &[0]
        } else {
            &[0, 1, 2]
        };
        for &a in axes {
            let p = self.placed[a];
            if !p.live {
                continue;
            }
            // `in_plane` and `cross` are indexed in view order (z, y, x); `r` is in
            // ROI order (x, y, z), which is the reverse. Mixing the two left x
            // untouched — so it stayed [0,1] and every load took the full plane width.
            let (h, v) = in_plane(a);
            add(2 - h, p.off[0], p.off[0] + p.scale[0]);
            add(2 - v, p.off[1], p.off[1] + p.scale[1]);
            add(2 - a, self.cross[a], self.cross[a]); // the slice normal
        }
        for e in &mut r {
            if e[0] > e[1] {
                *e = [0.0, 1.0];
            }
            let pad = (e[1] - e[0]) * 0.1;
            *e = [(e[0] - pad).max(0.0), (e[1] + pad).min(1.0)];
        }
        r
    }

    /// The region and level the current view wants loaded at full detail.
    fn desired(&self) -> Option<Roi> {
        let img = self.img.as_ref()?;
        let nc = img.channels.len().max(1);
        let vis = self.visible_box();
        // finest level still at or below one texel per screen pixel
        let upp = (0..3)
            .filter(|a| self.placed[*a].live)
            .map(|a| self.placed[a].upp)
            .fold(f32::INFINITY, f32::min);
        let mut level = 0;
        if upp.is_finite() {
            level = (0..img.levels.len())
                .rev()
                .find(|&l| img.voxel(l)[2] <= upp)
                .unwrap_or(0);
        }
        loop {
            let dims = img.dims(level);
            let zstep = self.zstep(level);
            let cs = img.levels[level].array.grain();
            let cd = |name: &str| img.axis(name).map_or(1, |i| cs[i].max(1));
            let chunk = [cd("x"), cd("y"), cd("z")];
            let mut origin = [0usize; 3];
            let mut size = [0usize; 3];
            for a in 0..3 {
                // lo must stay a valid index: the crosshair can sit exactly on 1.0,
                // and `clamp` panics when its bounds cross
                let lo = ((vis[a][0] * dims[a] as f32).max(0.0) as usize).min(dims[a] - 1);
                let hi = ((vis[a][1] * dims[a] as f32).ceil() as usize).clamp(lo + 1, dims[a]);
                let o = lo / chunk[a] * chunk[a];
                origin[a] = o;
                size[a] = (hi.div_ceil(chunk[a]) * chunk[a]).min(dims[a]) - o;
            }
            // the z step is what the budget is checked against: it is the loaded
            // depth, not the box's
            if self.fits([size[0], size[1], size[2].div_ceil(zstep)], nc) {
                return Some(Roi {
                    level,
                    t: self.t,
                    origin,
                    size,
                    zstep,
                });
            }
            if level + 1 >= img.levels.len() {
                return None;
            }
            level += 1;
        }
    }

    /// Kicks off a detail load when the view has settled on a new region.
    fn stream(&mut self, ctx: &egui::Context) {
        // The overview is a box now, not always the whole level: reload it when the z
        // slab or the timepoint it holds is no longer the one in view. Debounced like
        // a detail load, because a z or t drag would otherwise chase itself.
        let now = ctx.input(|i| i.time);
        if let (Some(b), Some(want)) = (&self.base, self.base_roi()) {
            if b.roi != want {
                if !self.base_due.is_finite() {
                    self.base_due = now + 0.2;
                }
                ctx.request_repaint_after(std::time::Duration::from_millis(80));
                if now >= self.base_due && !self.busy_base {
                    self.base_due = f64::INFINITY;
                    self.load_base(ctx);
                }
            } else {
                self.base_due = f64::INFINITY;
            }
        }
        if self.busy_base || self.base.is_none() {
            return;
        }
        let Some(want) = self.desired() else { return };
        // nothing to add when the overview already is the finest view
        if self.base.as_ref().is_some_and(|b| b.roi == want) {
            self.detail = None;
            self.last_want = Some(want);
            self.prefetch(want);
            return;
        }
        if self.pending == Some(want) {
            return;
        }
        if self.detail.as_ref().map(|v| v.roi) == Some(want) {
            self.prefetch(want);
            return;
        }
        let now = ctx.input(|i| i.time);
        // debounce: a drag moves the target every frame, so wait for it to settle
        if self.last_want != Some(want) {
            self.last_want = Some(want);
            self.due = now + 0.25;
        }
        ctx.request_repaint_after(std::time::Duration::from_millis(120));
        if self.busy_detail || now < self.due {
            return;
        }
        self.request(want, true, ctx);
    }

    /// Warms the chunk cache with what the next interaction is most likely to ask
    /// for: the region one chunk over in each direction, and the neighbouring
    /// timepoints. Only the new edge is actually fetched — the rest of each
    /// neighbour is the region already on screen, and hits the cache.
    ///
    /// Bytes only (`ngff::prefetch`), and it gives way to any real load.
    fn prefetch(&mut self, roi: Roi) {
        if self.busy_base || self.busy_detail || self.prefetched == Some(roi) {
            return;
        }
        let Some(img) = self.img.clone() else { return };
        self.prefetched = Some(roi);
        let dims = img.dims(roi.level);
        let g = img.levels[roi.level].array.grain();
        let step = ["x", "y", "z"].map(|n| img.axis(n).map_or(1, |i| g[i].max(1)));
        let mut next = vec![];
        for a in 0..3 {
            if a == 2 && roi.zstep > 1 {
                continue; // a strided box already spans z; nudging it one grain buys nothing
            }
            for dir in [1i64, -1] {
                let far = dims[a].saturating_sub(roi.size[a]) as i64;
                let o = (roi.origin[a] as i64 + dir * step[a] as i64).clamp(0, far) as usize;
                if o != roi.origin[a] {
                    next.push(Roi {
                        origin: [
                            if a == 0 { o } else { roi.origin[0] },
                            if a == 1 { o } else { roi.origin[1] },
                            if a == 2 { o } else { roi.origin[2] },
                        ],
                        ..roi
                    });
                }
            }
        }
        // forward first: that is the direction playback and a scrub both take
        for dir in [1i64, -1] {
            let t = roi.t as i64 + dir;
            if t >= 0 && (t as usize) < img.len_of(roi.level, "t") {
                next.push(Roi {
                    t: t as usize,
                    ..roi
                });
            }
        }
        let (store, cache) = (self.store.clone(), self.cache.clone());
        let stop = self.stop_prefetch.clone();
        stop.store(false, Ordering::Relaxed);
        spawn(async move {
            for r in next {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                ngff::prefetch(&store, &img, r, &cache, &stop).await;
            }
        });
    }

    // ---- drawing ---------------------------------------------------------

    fn uni(&self) -> Uni {
        let mut u = Uni {
            base: [1.0, 1.0, 1.0, self.gamma],
            ..Default::default()
        };
        let Some(img) = &self.img else { return u };
        if let Some(v) = &self.base {
            let (o, d, l) = (v.roi.origin, v.roi.size, v.level_dims);
            u.base = [d[0] as f32, d[1] as f32, v.roi.nz() as f32, self.gamma];
            for a in 0..3 {
                u.bmin[a] = o[a] as f32 / l[a] as f32;
                u.bmax[a] = (o[a] + d[a]) as f32 / l[a] as f32;
            }
            u.p0[2] = v.nc as f32;
        }
        if let Some(v) = &self.detail {
            let (o, s, l) = (v.roi.origin, v.roi.size, v.level_dims);
            u.det = [s[0] as f32, s[1] as f32, v.roi.nz() as f32, 1.0];
            for a in 0..3 {
                u.dmin[a] = o[a] as f32 / l[a] as f32;
                u.dmax[a] = (o[a] + s[a]) as f32 / l[a] as f32;
            }
        }
        u.p0[3] = self.steps as f32;
        u.misc = [
            self.opacity,
            self.overlay_on.is_some() as u8 as f32,
            0.0,
            0.0,
        ];
        if let (Some(v), Some(norm)) = (&self.base, &self.norm) {
            for (i, c) in img.channels.iter().enumerate().take(v.nc) {
                let (lo, hi) = norm[i];
                let n = |x: f32| ((x - lo) / (hi - lo).max(1e-9)).clamp(0.0, 1.0);
                u.color[i] = [c.color[0], c.color[1], c.color[2], c.on as u8 as f32];
                u.win[i] = [n(c.lo), n(c.hi), c.cmap as u8 as f32, 0.0];
            }
        }
        u
    }

    fn callback(&self, view: u64, uni: Uni) -> Draw {
        Draw {
            doc: self.id,
            slot: self.slot_base + view,
            over: self.overlay_on.is_some(),
            uni,
            base: self.base.clone().map(|v| (self.base_gen, v)),
            detail: self.detail.clone().map(|v| (self.detail_gen, v)),
        }
    }

    /// One slice viewport. `axis`: 0 = z-normal (xy), 1 = y-normal (xz), 2 = x-normal (yz).
    fn slice(&mut self, ui: &mut egui::Ui, axis: usize, size: Vec2, scalebar: bool) -> bool {
        let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
        if self.base.is_none() || rect.width() < 2.0 || rect.height() < 2.0 {
            return false;
        }
        let mut touched = resp.clicked() || resp.dragged();
        let img = self.img.as_ref().unwrap();
        let e = img.extent(0);
        let (w, h) = match axis {
            0 => (e[0], e[1]),
            1 => (e[0], e[2]),
            _ => (e[1], e[2]),
        };
        let (rw, rh) = (rect.width(), rect.height());
        if resp.hovered() {
            let sc = ui.input(|i| i.smooth_scroll_delta.y);
            if sc != 0.0 {
                touched = true;
                let old = self.views[axis].zoom;
                let new = (old * (sc * 0.002).exp()).clamp(1.0, 500.0);
                // keep whatever is under the cursor under the cursor
                if let Some(p) = resp.hover_pos() {
                    let f = [
                        (p.x - rect.left()) / rw - 0.5,
                        (p.y - rect.top()) / rh - 0.5,
                    ];
                    let k = 1.0 - old / new;
                    let fit = (w / rw).max(h / rh);
                    let sc0 = [rw * fit / old / w, rh * fit / old / h];
                    let v = &mut self.views[axis];
                    v.c[0] += f[0] * sc0[0] * k;
                    v.c[1] += f[1] * sc0[1] * k;
                }
                // the ortho panels share one zoom: otherwise the streamed region only
                // shrinks along two axes and stays as expensive as the whole volume
                if self.mode == Mode::Ortho {
                    for v in &mut self.views {
                        v.zoom = new;
                    }
                } else {
                    self.views[axis].zoom = new;
                }
            }
        }
        // units-per-pixel that fits the plane, then the zoom on top
        let upp = (w / rw).max(h / rh) / self.views[axis].zoom;
        let scale = [rw * upp / w.max(1e-6), rh * upp / h.max(1e-6)];
        let (ha, va) = in_plane(axis);

        let plane = |p: egui::Pos2, off: [f32; 2]| {
            [
                off[0] + (p.x - rect.left()) / rw * scale[0],
                off[1] + (p.y - rect.top()) / rh * scale[1],
            ]
        };
        let v = self.views[axis];
        let off0 = [v.c[0] - scale[0] / 2.0, v.c[1] - scale[1] / 2.0];

        if resp.drag_started() {
            let near = resp.interact_pointer_pos().is_some_and(|p| {
                let q = plane(p, off0);
                self.mode == Mode::Ortho
                    && ((q[0] - self.cross[ha]).abs() / scale[0] * rw < 14.0
                        || (q[1] - self.cross[va]).abs() / scale[1] * rh < 14.0)
            });
            self.drag = if near { Drag::Cross } else { Drag::Pan };
        }
        if resp.drag_stopped() {
            self.drag = Drag::None;
        }
        if resp.dragged() && self.drag == Drag::Pan {
            let d = resp.drag_delta();
            let v = &mut self.views[axis];
            v.c[0] -= d.x * upp / w.max(1e-6);
            v.c[1] -= d.y * upp / h.max(1e-6);
        }
        let v = self.views[axis];
        let off = [v.c[0] - scale[0] / 2.0, v.c[1] - scale[1] / 2.0];

        let moving = (resp.dragged() && self.drag == Drag::Cross) || resp.clicked();
        if moving && self.mode == Mode::Ortho {
            if let Some(p) = resp.interact_pointer_pos() {
                let q = plane(p, off);
                self.cross[ha] = q[0].clamp(0.0, 1.0);
                self.cross[va] = q[1].clamp(0.0, 1.0);
            }
        }
        self.placed[axis] = Placed {
            upp,
            off,
            scale,
            live: true,
        };

        let mut u = self.uni();
        u.p0[0] = axis as f32;
        u.p0[1] = self.cross[axis];
        u.p1 = [off[0], off[1], scale[0], scale[1]];
        self.panels.push(Panel {
            rect,
            p0: u.p0,
            p1: u.p1,
        });
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            self.callback(axis as u64, u),
        ));

        if self.mode == Mode::Ortho {
            let stroke =
                egui::Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 90));
            let x = rect.left() + (self.cross[ha] - off[0]) / scale[0] * rw;
            let y = rect.top() + (self.cross[va] - off[1]) / scale[1] * rh;
            if rect.x_range().contains(x) {
                ui.painter().vline(x, rect.y_range(), stroke);
            }
            if rect.y_range().contains(y) {
                ui.painter().hline(rect.x_range(), y, stroke);
            }
        }
        if scalebar {
            scale_bar(ui, rect, upp, &unit(&self.img.as_ref().unwrap().unit()));
        }
        ui.painter().text(
            rect.left_top() + Vec2::new(8.0, 6.0),
            egui::Align2::LEFT_TOP,
            format!(
                "{}  ×{:.1}",
                ["XY", "XZ", "YZ"][axis],
                self.views[axis].zoom
            ),
            egui::FontId::monospace(12.0),
            Color32::from_gray(190),
        );
        touched
    }

    fn volume_view(&mut self, ui: &mut egui::Ui, size: Vec2) -> bool {
        let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
        if self.base.is_none() || rect.width() < 2.0 {
            return false;
        }
        if resp.dragged() {
            let d = resp.drag_delta();
            self.cam.0 -= d.x * 0.01;
            self.cam.1 = (self.cam.1 + d.y * 0.01).clamp(-1.5, 1.5);
        }
        let mut touched = resp.clicked() || resp.dragged();
        if resp.hovered() {
            let sc = ui.input(|i| i.smooth_scroll_delta.y);
            if sc != 0.0 {
                touched = true;
                self.cam.2 = (self.cam.2 * (-sc * 0.002).exp()).clamp(0.6, 20.0);
            }
        }
        let e = self.img.as_ref().unwrap().extent(0);
        let m = e[0].max(e[1]).max(e[2]).max(1e-6);
        let ext = glam::Vec3::new(e[0] / m, e[1] / m, e[2] / m);
        let (yaw, pitch, dist) = self.cam;
        let eye = glam::Vec3::new(
            dist * pitch.cos() * yaw.sin(),
            dist * pitch.sin(),
            dist * pitch.cos() * yaw.cos(),
        );
        let view = glam::Mat4::look_at_rh(eye, glam::Vec3::ZERO, glam::Vec3::Y);
        let proj = glam::Mat4::perspective_rh(0.9, rect.width() / rect.height(), 0.01, 100.0);
        // unit-cube space -> world: centre it and stretch by the physical extent
        let model =
            glam::Mat4::from_scale(ext) * glam::Mat4::from_translation(glam::Vec3::splat(-0.5));
        let inv = (proj * view * model).inverse();

        let mut u = self.uni();
        u.cam = [eye.x, eye.y, eye.z, 1.0];
        u.inv_vp = inv.to_cols_array_2d();
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            self.callback(3, u),
        ));
        ui.painter().text(
            rect.left_top() + Vec2::new(8.0, 6.0),
            egui::Align2::LEFT_TOP,
            "3D MIP — drag to orbit, scroll to zoom",
            egui::FontId::monospace(12.0),
            Color32::from_gray(190),
        );
        touched
    }

    /// Draws this image into `rect`. Returns true if the user touched it.
    fn viewport(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        scalebar: bool,
        named: bool,
    ) -> bool {
        for p in &mut self.placed {
            p.live = false;
        }
        self.panels.clear();
        let mut hit = false;
        ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
            ui.set_clip_rect(rect);
            let s = rect.size();
            if self.base.is_none() {
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    &self.status,
                    egui::FontId::proportional(14.0),
                    Color32::from_gray(140),
                );
                return;
            }
            match self.mode {
                Mode::Two => hit |= self.slice(ui, 0, s, scalebar),
                Mode::Three => hit |= self.volume_view(ui, s),
                Mode::Ortho => {
                    ui.spacing_mut().item_spacing = Vec2::splat(2.0);
                    let h = (s - Vec2::splat(2.0)) / 2.0;
                    ui.horizontal(|ui| {
                        hit |= self.slice(ui, 0, h, scalebar);
                        hit |= self.slice(ui, 2, h, scalebar);
                    });
                    ui.horizontal(|ui| {
                        hit |= self.slice(ui, 1, h, scalebar);
                        ui.allocate_exact_size(h, egui::Sense::hover());
                    });
                }
            }
        });
        if named {
            ui.painter().text(
                rect.right_bottom() + Vec2::new(-10.0, -8.0),
                egui::Align2::RIGHT_BOTTOM,
                short(&self.title, 40),
                egui::FontId::proportional(13.0),
                Color32::from_gray(170),
            );
        }
        hit
    }

    /// Paints this image over another one, reusing that image's viewport geometry.
    fn draw_over(&self, ui: &mut egui::Ui, panels: &[Panel]) {
        if self.base.is_none() {
            return;
        }
        for (i, p) in panels.iter().enumerate().take(VIEWS as usize) {
            let mut u = self.uni();
            u.p0[0] = p.p0[0];
            u.p0[1] = p.p0[1];
            u.p1 = p.p1;
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                p.rect,
                self.callback(i as u64, u),
            ));
        }
    }

    /// What a load in flight is doing, for the dev panel's progress bar.
    fn busy(&self) -> Option<(&'static str, f32)> {
        let what = match (self.busy_base, self.busy_detail) {
            (true, _) => "loading",
            (_, true) => "streaming",
            _ => return None,
        };
        Some((what, self.progress.load(Ordering::Relaxed) as f32 / 100.0))
    }

    /// Everything the dev panel shows for this image: where the last load's time went,
    /// what is on the GPU, and what the view is asking for. The first thing to look at
    /// when the level stops improving as you zoom.
    fn dev_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.timing.is_empty() {
            out.push(self.timing.clone());
        }
        let Some(img) = self.img.as_ref() else {
            return out;
        };
        let show = |r: Roi| {
            format!(
                "L{} · {}×{}×{}{} at ({}, {}, {})",
                r.level,
                r.size[0],
                r.size[1],
                r.size[2],
                if r.zstep > 1 {
                    format!(" (z/{} = {})", r.zstep, r.nz())
                } else {
                    String::new()
                },
                r.origin[0],
                r.origin[1],
                r.origin[2]
            )
        };
        let base_roi = self.base.as_ref().map(|v| v.roi);
        out.push(
            match (self.detail.as_ref().map(|v| v.roi), self.desired()) {
                (Some(d), Some(w)) if d != w => format!("detail {} -> {}", show(d), show(w)),
                (Some(d), _) => format!("detail {}", show(d)),
                // the whole image already is what the view wants
                (None, w) if w.is_some() && w == base_roi => {
                    format!("level {} · all of it", self.base_level)
                }
                (None, Some(w)) => format!("overview: level {} -> {}", self.base_level, show(w)),
                _ => format!("overview: level {}", self.base_level),
            },
        );

        let lvl = self
            .detail
            .as_ref()
            .map_or(self.base_level, |v| v.roi.level);
        let arr = &img.levels[lvl].array;
        // chunk shapes are in array-axis order; show them as x, y, z like everything else
        let xyz = |v: &[usize]| {
            let g = |n: &str| img.axis(n).map_or(1, |i| v[i]);
            format!("{}×{}×{}", g("x"), g("y"), g("z"))
        };
        let d = img.dims(lvl);
        let shard = if arr.grain() == arr.chunks.as_slice() {
            String::new()
        } else {
            format!(" · shard {}", xyz(&arr.chunks))
        };
        out.push(format!(
            "L{lvl} · shape {}×{}×{} · chunk {}{shard}",
            d[0],
            d[1],
            d[2],
            xyz(arr.grain())
        ));
        let v = self.visible_box();
        out.push(format!(
            "in view x {:.3}–{:.3} · y {:.3}–{:.3} · z {:.3}–{:.3}",
            v[0][0], v[0][1], v[1][0], v[1][1], v[2][0], v[2][1]
        ));
        // shared between every open image, so it reads the same in each panel
        out.push(self.cache.lock().unwrap().dev_line());
        out
    }

    /// Level-0 voxel dimensions, used to decide what can overlay or sync with what.
    fn dims(&self) -> Option<[usize; 3]> {
        self.img.as_ref().map(|i| i.dims(0))
    }

    // ---- the per-image half of the sidebar -------------------------------

    fn controls(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.label(RichText::new(short(&self.title, 34)).strong())
            .on_hover_text(&self.title);
        ui.label(RichText::new(&self.status).small());
        let Some(img) = self.img.clone() else { return };
        ui.separator();
        // set only by playback: the t slider debounces through `base_due` instead
        let mut reload = false;

        if self.sources.len() > 1 {
            ui.horizontal(|ui| {
                ui.label("image");
                let old = self.source;
                egui::ComboBox::from_id_salt(("src", self.id))
                    .width(160.0)
                    .selected_text(self.sources[self.source].label.clone())
                    .show_ui(ui, |ui| {
                        for (i, s) in self.sources.iter().enumerate() {
                            ui.selectable_value(&mut self.source, i, &s.label);
                        }
                    });
                if old != self.source {
                    self.open_source(ctx);
                }
            });
        }

        let nz = img.len_of(0, "z"); // level 0 so every plane is reachable
        if nz > 1 && self.mode != Mode::Three {
            ui.horizontal(|ui| {
                ui.label("z");
                let mut z = ((self.cross[0] * nz as f32) as usize).min(nz - 1);
                if ui.add(egui::Slider::new(&mut z, 0..=nz - 1)).changed() {
                    self.cross[0] = (z as f32 + 0.5) / nz as f32;
                }
            });
        }

        let nt = img.len_of(0, "t");
        if nt > 1 {
            ui.horizontal(|ui| {
                ui.label("t");
                let mut t = self.t;
                if ui.add(egui::Slider::new(&mut t, 0..=nt - 1)).changed() {
                    self.t = t;
                }
                if ui.selectable_label(self.playing, "▶").clicked() {
                    self.playing = !self.playing;
                }
            });
            // gated on the overview only: a detail load in flight must not stall playback
            if self.playing && !self.busy_base {
                self.t = (self.t + 1) % nt;
                reload = true;
                ctx.request_repaint();
            }
        }
        ui.separator();

        if self.overlay_on.is_some() {
            ui.horizontal(|ui| {
                ui.label("opacity");
                ui.add(egui::Slider::new(&mut self.opacity, 0.05..=1.0));
            });
        }
        ui.horizontal(|ui| {
            ui.label("gamma");
            ui.add(egui::Slider::new(&mut self.gamma, 0.2..=3.0).logarithmic(true));
        });
        if self.mode == Mode::Three {
            ui.horizontal(|ui| {
                ui.label("steps");
                ui.add(egui::Slider::new(&mut self.steps, 32..=512));
            });
        }

        ui.separator();
        ui.label(RichText::new("Channels").strong());
        let nc = self.base.as_ref().map_or(img.channels.len(), |v| v.nc);
        if let Some(im) = &mut self.img {
            for (i, c) in im.channels.iter_mut().take(nc).enumerate() {
                channel_ui(ui, i, c);
            }
        }

        // playback advances one frame per completed load, so it needs no debounce;
        // a scrubbed `t` goes through `stream`, which debounces every base reload
        if reload {
            self.base_due = f64::INFINITY;
            self.load_base(ctx);
        }
    }
}

/// Titles come from dataset names and can be very long; keep the UI readable.
fn short(s: &str, n: usize) -> String {
    match s.char_indices().nth(n) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

/// Horizontal and vertical axis of a slice view, as **view indices** (0 z, 1 y, 2 x) —
/// the order `cross` and `views` use. Reverse them (`2 - i`) for ROI order (x, y, z).
fn in_plane(axis: usize) -> (usize, usize) {
    match axis {
        0 => (2, 1), // XY: x horizontal, y vertical
        1 => (2, 0), // XZ
        _ => (1, 0), // YZ
    }
}

// =========================================================================
// The app: a top bar, an optional sidebar, and a tiled grid of images.
// =========================================================================

pub struct App {
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    cache: Arc<Mutex<Cache>>,
    docs: Vec<Doc>,
    active: usize,
    next_id: u64,
    gen: u64,

    url: String,
    show_side: bool,
    dev: bool,
    scalebar: bool,
    /// Pan and zoom move together for images of the same size.
    sync: bool,
    /// "store#path" of everything already open, so labels are not opened twice.
    seen: std::collections::HashSet<String>,
    mode: Mode,
    shooting: bool,
    /// Column and row fractions of the tile grid; their lengths are its shape.
    cols: Vec<f32>,
    rows: Vec<f32>,
    backend: String,
    max_3d: usize,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut backend = "no wgpu render state".to_string();
        let mut max_3d = 256;
        if let Some(rs) = cc.wgpu_render_state.as_ref() {
            max_3d = rs.device.limits().max_texture_dimension_3d as usize;
            let info = rs.adapter.get_info();
            backend = format!("{:?} · {}", info.backend, info.name);
            rs.renderer
                .write()
                .callback_resources
                .insert(Resources::new(&rs.device, rs.target_format));
        }
        cc.egui_ctx.set_theme(egui::Theme::Dark);
        style(&cc.egui_ctx);
        let (tx, rx) = channel();
        #[allow(unused_mut)]
        let mut app = App {
            tx,
            rx,
            cache: Arc::new(Mutex::new(Cache::default())),
            docs: vec![],
            active: 0,
            next_id: 0,
            gen: 0,
            url: "https://uk1s3.embassy.ebi.ac.uk/idr/zarr/v0.4/idr0062A/6001240.zarr".into(),
            show_side: true,
            dev: false,
            scalebar: true,
            sync: true,
            seen: Default::default(),
            mode: Mode::Two,
            shooting: false,
            cols: vec![],
            rows: vec![],
            backend,
            max_3d,
        };
        // deep link: index.html#<store url> opens that dataset straight away
        #[cfg(target_arch = "wasm32")]
        if let Some(h) = web_sys::window().and_then(|w| w.location().hash().ok()) {
            let h = h.trim_start_matches('#');
            if !h.is_empty() {
                app.url = h.to_string();
                app.open(
                    Store::Http(h.trim_end_matches('/').to_string()),
                    &cc.egui_ctx,
                );
            }
        }
        app
    }

    fn open(&mut self, store: Store, ctx: &egui::Context) {
        self.next_id += 1;
        let doc = Doc::new(self.next_id, store, self.mode, self.tx.clone(), self);
        doc.discover(ctx);
        self.docs.push(doc);
        self.active = self.docs.len() - 1;
    }

    /// Opens a label image and pins it as an overlay on the image it belongs to.
    fn open_label(&mut self, store: Store, path: String, host: u64, ctx: &egui::Context) {
        if !self.seen.insert(format!("{}#{path}", store.name())) {
            return;
        }
        self.next_id += 1;
        let mut doc = Doc::new(self.next_id, store, self.mode, self.tx.clone(), self);
        doc.title = format!("labels: {}", path.rsplit('/').next().unwrap_or("0"));
        doc.overlay_on = Some(host);
        doc.sources = vec![Source {
            label: "labels".into(),
            path,
        }];
        doc.open_source(ctx);
        self.docs.push(doc);
    }

    fn poll(&mut self, ctx: &egui::Context) {
        while let Ok(m) = self.rx.try_recv() {
            if let Msg::Open(s) = m {
                self.open(s, ctx);
                continue;
            }
            let id = m.id();
            let Some(d) = self.docs.iter_mut().find(|d| d.id == id) else {
                continue; // the image was closed while loading
            };
            let mut labels: Vec<(Store, String, u64)> = vec![];
            match m {
                Msg::Open(_) => unreachable!(),
                Msg::Sources(_, r) => match *r {
                    Ok(list) => {
                        d.sources = list;
                        d.open_source(ctx);
                    }
                    Err(e) => {
                        d.busy_base = false;
                        d.status = format!("Error: {e}");
                    }
                },
                Msg::Image(_, r) => match *r {
                    Ok(img) => {
                        labels = img
                            .labels
                            .iter()
                            .map(|p| (d.store.clone(), p.clone(), id))
                            .collect();
                        d.on_image(img, ctx);
                    }
                    Err(e) => {
                        d.busy_base = false;
                        d.status = format!("Error: {e}");
                    }
                },
                Msg::Base(_, r) => {
                    d.busy_base = false;
                    match *r {
                        Ok(v) => {
                            self.gen += 1;
                            d.on_base(v, self.gen);
                        }
                        Err(e) => d.status = format!("Error: {e}"),
                    }
                }
                Msg::Detail(_, r) => {
                    d.busy_detail = false;
                    d.pending = None;
                    match *r {
                        Ok(v) => {
                            self.gen += 1;
                            d.detail_gen = self.gen;
                            d.timing = v.timing.clone();
                            d.detail = Some(Arc::new(v));
                        }
                        Err(e) => d.status = format!("Error: {e}"),
                    }
                }
            }
            for (store, path, host) in labels {
                self.open_label(store, path, host, ctx);
            }
        }
    }

    /// A floating, collapsible panel: one block per open image. Off by default —
    /// this is for debugging what the streamer decided, not for reading pixels.
    fn dev_panel(&mut self, ctx: &egui::Context) {
        let mut open = self.dev;
        egui::Window::new("Dev")
            .open(&mut open)
            .default_pos([80.0, 60.0])
            .resizable(false)
            .show(ctx, |ui| {
                for d in self.docs.iter().filter(|d| d.visible) {
                    ui.label(RichText::new(short(&d.title, 34)).small().strong());
                    if let Some((what, p)) = d.busy() {
                        ui.add(
                            egui::ProgressBar::new(p)
                                .desired_height(14.0)
                                .text(RichText::new(what).small()),
                        );
                    }
                    for l in d.dev_lines() {
                        ui.label(RichText::new(l).small().color(Color32::from_gray(150)));
                    }
                    ui.separator();
                }
            });
        self.dev = open;
    }

    fn top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .selectable_label(self.show_side, "Setup")
                    .on_hover_text("Open a dataset, pick the view mode")
                    .clicked()
                {
                    self.show_side = !self.show_side;
                }
                if ui
                    .selectable_label(self.dev, "Dev")
                    .on_hover_text("Streaming and ROI diagnostics")
                    .clicked()
                {
                    self.dev = !self.dev;
                }
                ui.separator();
                let mut activate = None;
                for (i, d) in self.docs.iter_mut().enumerate() {
                    if ui
                        .selectable_label(d.visible, short(&d.title, 22))
                        .on_hover_text(format!("{}\n(click to show or hide)", d.title))
                        .clicked()
                    {
                        d.visible = !d.visible;
                        if d.visible {
                            activate = Some(i);
                        }
                    }
                }
                if let Some(i) = activate {
                    self.active = i;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Save screenshot (PNG)").clicked() {
                        self.shooting = true;
                        ctx.send_viewport_cmd(
                            egui::ViewportCommand::Screenshot(Default::default()),
                        );
                    }
                    ui.checkbox(&mut self.scalebar, "scale bar");
                    ui.checkbox(&mut self.sync, "sync views")
                        .on_hover_text("Pan and zoom images of the same size together");
                });
            });
        });
    }

    fn setup(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.add_space(4.0);
        ui.heading("OME-NGFF viewer");
        ui.label(
            RichText::new(&self.backend)
                .small()
                .color(Color32::from_gray(140)),
        );
        compat_note(ui);
        ui.separator();

        ui.label("Remote store (http/s3 URL)");
        ui.add(egui::TextEdit::singleline(&mut self.url).desired_width(f32::INFINITY));
        ui.horizontal(|ui| {
            if ui.button("Open remote").clicked() && !self.url.is_empty() {
                let s = local_or_http(&self.url);
                self.open(s, ctx);
            }
            open_local_button(ui, &self.tx, ctx);
        });

        ui.horizontal(|ui| {
            ui.label(RichText::new("MODE:").strong());
            // an overlay follows its host, so the switches act on the host
            let target = self.docs.get(self.active).and_then(|d| match d.overlay_on {
                None => Some(self.active),
                Some(h) => self.docs.iter().position(|x| x.id == h),
            });
            let mut m = target.map_or(self.mode, |i| self.docs[i].mode);
            let before = m;
            ui.selectable_value(&mut m, Mode::Two, "2D");
            ui.selectable_value(&mut m, Mode::Ortho, "Ortho");
            ui.selectable_value(&mut m, Mode::Three, "3D");
            if m != before {
                self.mode = m; // also the default for the next image opened
                if let Some(i) = target {
                    self.docs[i].mode = m;
                }
            }
        });

        if self.docs.is_empty() {
            return;
        }
        ui.separator();
        ui.label(RichText::new("Images").strong());
        let dims: Vec<Option<[usize; 3]>> = self.docs.iter().map(|d| d.dims()).collect();
        let free: Vec<bool> = self.docs.iter().map(|d| d.overlay_on.is_none()).collect();
        let ids: Vec<u64> = self.docs.iter().map(|d| d.id).collect();
        let names: Vec<String> = self.docs.iter().map(|d| short(&d.title, 18)).collect();
        let mut close = None;
        let mut activate = None;
        for i in 0..self.docs.len() {
            // an image of the same size can be pinned on top of another
            let hosts: Vec<usize> = (0..self.docs.len())
                .filter(|&j| j != i && free[j] && dims[j].is_some() && dims[j] == dims[i])
                .collect();
            let d = &mut self.docs[i];
            ui.horizontal(|ui| {
                if d.overlay_on.is_some() {
                    ui.add_space(14.0);
                }
                ui.checkbox(&mut d.visible, "");
                if ui
                    .selectable_label(i == self.active, short(&d.title, 20))
                    .on_hover_text(format!("{}\n(click for this image's controls)", d.title))
                    .clicked()
                {
                    activate = Some(i);
                    d.visible = true;
                }
                if !hosts.is_empty() {
                    let text = match d.overlay_on {
                        None => "own pane".to_string(),
                        Some(h) => format!(
                            "over {}",
                            ids.iter()
                                .position(|x| *x == h)
                                .map_or("?".into(), |j| names[j].clone())
                        ),
                    };
                    egui::ComboBox::from_id_salt(("ov", d.id))
                        .width(112.0)
                        .selected_text(text)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut d.overlay_on, None, "own pane");
                            for j in hosts {
                                ui.selectable_value(
                                    &mut d.overlay_on,
                                    Some(ids[j]),
                                    format!("over {}", names[j]),
                                );
                            }
                        });
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("×").on_hover_text("Close").clicked() {
                        close = Some(i);
                    }
                });
            });
        }
        if let Some(i) = activate {
            self.active = i;
        }
        if let Some(i) = close {
            self.docs.remove(i);
            self.active = self.active.min(self.docs.len().saturating_sub(1));
        }
    }

    /// Splits `rect` into one cell per visible image, with draggable dividers.
    /// Images pinned as overlays are painted on top of their host instead.
    fn tiles(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        // an overlay whose host is gone goes back to having a pane of its own
        let ids: Vec<u64> = self.docs.iter().map(|d| d.id).collect();
        for d in &mut self.docs {
            if d.overlay_on.is_some_and(|h| !ids.contains(&h)) {
                d.overlay_on = None;
            }
        }
        let vis: Vec<usize> = (0..self.docs.len())
            .filter(|i| self.docs[*i].visible && self.docs[*i].overlay_on.is_none())
            .collect();
        if vis.is_empty() {
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "no image shown — open one from Setup",
                egui::FontId::proportional(15.0),
                Color32::from_gray(120),
            );
            return;
        }
        let n = vis.len();
        // pick the column count that leaves cells closest to square
        let cols = (1..=n)
            .min_by_key(|c| {
                let (w, h) = (
                    rect.width() / *c as f32,
                    rect.height() / n.div_ceil(*c) as f32,
                );
                ((w / h).max(h / w) * 1000.0) as i64
            })
            .unwrap_or(1);
        let rows = n.div_ceil(cols);
        if (self.cols.len(), self.rows.len()) != (cols, rows) {
            self.cols = vec![1.0 / cols as f32; cols];
            self.rows = vec![1.0 / rows as f32; rows];
        }

        let edges = |frac: &[f32], lo: f32, span: f32| {
            let mut e = vec![lo];
            let mut acc = 0.0;
            for f in frac {
                acc += f;
                e.push(lo + acc * span);
            }
            e
        };
        let xs = edges(&self.cols, rect.left(), rect.width());
        let ys = edges(&self.rows, rect.top(), rect.height());

        let mut hit = None;
        let mut slot = 0u64;
        for (k, &di) in vis.iter().enumerate() {
            let (r, c) = (k / cols, k % cols);
            // a short last row spreads its cells over the whole width
            let last = r == rows - 1 && n - r * cols < cols;
            let cell = if last {
                let m = n - r * cols;
                let w = rect.width() / m as f32;
                egui::Rect::from_min_max(
                    egui::pos2(rect.left() + c as f32 * w, ys[r]),
                    egui::pos2(rect.left() + (c + 1) as f32 * w, ys[r + 1]),
                )
            } else {
                egui::Rect::from_min_max(egui::pos2(xs[c], ys[r]), egui::pos2(xs[c + 1], ys[r + 1]))
            }
            .shrink(2.0);

            self.docs[di].slot_base = slot;
            slot = (slot + VIEWS) % (VIEWS * TILES);
            if self.docs[di].viewport(ui, cell, self.scalebar, n > 1) {
                hit = Some(di);
            }

            // overlays reuse the host's panels, so they need its view state
            let host = self.docs[di].id;
            let (panels, mode, cross, views, placed) = {
                let h = &self.docs[di];
                (h.panels.clone(), h.mode, h.cross, h.views, h.placed)
            };
            for oi in 0..self.docs.len() {
                let o = &mut self.docs[oi];
                if o.overlay_on != Some(host) || !o.visible {
                    continue;
                }
                o.mode = mode;
                o.cross = cross;
                o.views = views;
                o.placed = placed;
                o.slot_base = slot;
                slot = (slot + VIEWS) % (VIEWS * TILES);
                o.draw_over(ui, &panels);
            }

            if di == self.active && n > 1 {
                ui.painter().rect_stroke(
                    cell.expand(1.0),
                    2.0,
                    egui::Stroke::new(1.5_f32, ui.visuals().selection.bg_fill),
                    egui::StrokeKind::Outside,
                );
            }
        }
        if let Some(di) = hit {
            self.active = di;
        }

        // dividers
        let stroke = egui::Stroke::new(1.0_f32, Color32::from_gray(70));
        for (axis, frac) in [(0usize, xs), (1, ys)] {
            for i in 1..frac.len() - 1 {
                let p = frac[i];
                let hitbox = if axis == 0 {
                    egui::Rect::from_min_max(
                        egui::pos2(p - 4.0, rect.top()),
                        egui::pos2(p + 4.0, rect.bottom()),
                    )
                } else {
                    egui::Rect::from_min_max(
                        egui::pos2(rect.left(), p - 4.0),
                        egui::pos2(rect.right(), p + 4.0),
                    )
                };
                let resp = ui.interact(
                    hitbox,
                    ui.id().with(("div", axis, i)),
                    egui::Sense::click_and_drag(),
                );
                if resp.hovered() || resp.dragged() {
                    ui.ctx().set_cursor_icon(if axis == 0 {
                        egui::CursorIcon::ResizeHorizontal
                    } else {
                        egui::CursorIcon::ResizeVertical
                    });
                }
                if resp.dragged() {
                    let (d, span, f) = if axis == 0 {
                        (resp.drag_delta().x, rect.width(), &mut self.cols)
                    } else {
                        (resp.drag_delta().y, rect.height(), &mut self.rows)
                    };
                    let step = d / span.max(1.0);
                    if f[i - 1] + step > 0.08 && f[i] - step > 0.08 {
                        f[i - 1] += step;
                        f[i] -= step;
                    }
                }
                if axis == 0 {
                    ui.painter().vline(p, rect.y_range(), stroke);
                } else {
                    ui.painter().hline(rect.x_range(), p, stroke);
                }
            }
        }
    }

    /// Copies pan, zoom and crosshair from `from` to every other image of the same
    /// size, so equally shaped datasets move as one.
    fn sync_views(&mut self, from: usize) {
        if !self.sync || from >= self.docs.len() {
            return;
        }
        let Some(dims) = self.docs[from].dims() else {
            return;
        };
        let (views, cross, cam) = {
            let d = &self.docs[from];
            (d.views, d.cross, d.cam)
        };
        for (i, d) in self.docs.iter_mut().enumerate() {
            if i != from && d.overlay_on.is_none() && d.dims() == Some(dims) {
                d.views = views;
                d.cross = cross;
                d.cam = cam;
            }
        }
    }

    fn screenshot(&mut self, ctx: &egui::Context) {
        if !self.shooting {
            return;
        }
        // the frame carrying the screenshot only happens if we ask for it
        ctx.request_repaint();
        let shot = ctx.input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(image) = shot {
            self.shooting = false;
            let msg = save_png(&image)
                .and_then(deliver)
                .unwrap_or_else(|| "Screenshot failed.".into());
            if let Some(d) = self.docs.get_mut(self.active) {
                d.status = msg;
            }
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.poll(ctx);
        self.screenshot(ctx);
        self.top_bar(ctx);
        self.dev_panel(ctx);

        if self.show_side {
            egui::SidePanel::left("side")
                .default_width(330.0)
                .width_range(280.0..=560.0)
                .resizable(true)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            self.setup(ui, ctx);
                            if let Some(d) = self.docs.get_mut(self.active) {
                                ui.separator();
                                d.controls(ui, ctx);
                                ui.add_space(8.0);
                            }
                        });
                });
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::BLACK))
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                self.tiles(ui, rect);
            });

        self.sync_views(self.active);
        for d in &mut self.docs {
            d.stream(ctx);
        }
        // release the textures of images that were closed
        let alive: Vec<u64> = self.docs.iter().map(|d| d.id).collect();
        if let Some(rs) = frame.wgpu_render_state() {
            if let Some(r) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<Resources>()
            {
                r.retain(&alive);
            }
        }
    }
}

// ---- widgets -------------------------------------------------------------

fn style(ctx: &egui::Context) {
    use egui::{FontFamily::Proportional, FontId, TextStyle::*};
    let mut s = (*ctx.style()).clone();
    s.text_styles = [
        (Heading, FontId::new(19.0, Proportional)),
        (Body, FontId::new(14.5, Proportional)),
        (Button, FontId::new(14.5, Proportional)),
        (Small, FontId::new(12.0, Proportional)),
        (Monospace, FontId::new(13.0, egui::FontFamily::Monospace)),
    ]
    .into();
    s.spacing.item_spacing = Vec2::new(8.0, 6.0);
    s.spacing.slider_width = 150.0;
    s.spacing.button_padding = Vec2::new(8.0, 4.0);
    s.spacing.interact_size.y = 22.0;
    ctx.set_style(s);
}

fn channel_ui(ui: &mut egui::Ui, i: usize, c: &mut Channel) {
    ui.horizontal(|ui| {
        ui.checkbox(&mut c.on, "");
        // name in the channel's own colour, lifted towards white so it stays readable
        let t = c.cmap.tint().unwrap_or(c.color);
        let lit = |v: f32| ((v * 0.65 + 0.35) * 255.0) as u8;
        // fixed-width name slot so the colormap pickers line up into a column
        let name = RichText::new(&c.label)
            .color(Color32::from_rgb(lit(t[0]), lit(t[1]), lit(t[2])))
            .strong();
        ui.scope(|ui| {
            ui.set_min_width(108.0);
            ui.set_max_width(108.0);
            ui.add(egui::Label::new(name).truncate())
                .on_hover_text(&c.label);
        });
        egui::ComboBox::from_id_salt(("cmap", i))
            .width(78.0)
            .selected_text(c.cmap.name())
            .show_ui(ui, |ui| {
                for m in Cmap::ALL {
                    ui.selectable_value(&mut c.cmap, m, m.name());
                }
            });
        if c.cmap == Cmap::Solid {
            ui.color_edit_button_rgb(&mut c.color);
        }
    });
    // a label id is not an intensity, so a contrast window means nothing for it
    if c.cmap != Cmap::Labels {
        let (a, b) = (c.dmin, c.dmax.max(c.dmin + 1e-6));
        range_slider(ui, i, &mut c.lo, &mut c.hi, a, b);
    }
    ui.add_space(6.0);
}

/// Two-handle range slider: one track, one widget, `lo` and `hi` clamped in order.
fn range_slider(ui: &mut egui::Ui, id: usize, lo: &mut f32, hi: &mut f32, min: f32, max: f32) {
    let w = ui.available_width().min(280.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 34.0), egui::Sense::click_and_drag());
    let mid = rect.top() + 9.0;
    let track = egui::Rect::from_min_max(
        egui::pos2(rect.left() + 7.0, mid - 3.0),
        egui::pos2(rect.right() - 7.0, mid + 3.0),
    );
    let span = (max - min).max(1e-9);
    let at = |v: f32| track.left() + (v - min) / span * track.width();
    let val = |x: f32| min + ((x - track.left()) / track.width()).clamp(0.0, 1.0) * span;

    let key = egui::Id::new(("rs", id));
    if resp.drag_started() || resp.clicked() {
        if let Some(p) = resp.interact_pointer_pos() {
            let pick = ((p.x - at(*lo)).abs() > (p.x - at(*hi)).abs()) as u8;
            ui.data_mut(|d| d.insert_temp(key, pick));
        }
    }
    if (resp.dragged() || resp.clicked()) && resp.interact_pointer_pos().is_some() {
        let x = resp.interact_pointer_pos().unwrap().x;
        if ui.data(|d| d.get_temp::<u8>(key)).unwrap_or(0) == 0 {
            *lo = val(x).min(*hi);
        } else {
            *hi = val(x).max(*lo);
        }
    }

    let p = ui.painter();
    let vis = ui.visuals();
    p.rect_filled(track, 3.0, vis.widgets.inactive.bg_fill);
    p.rect_filled(
        egui::Rect::from_min_max(
            egui::pos2(at(*lo), track.top()),
            egui::pos2(at(*hi), track.bottom()),
        ),
        3.0,
        vis.selection.bg_fill,
    );
    for v in [*lo, *hi] {
        p.circle_filled(
            egui::pos2(at(v), track.center().y),
            6.0,
            vis.widgets.active.fg_stroke.color,
        );
    }
    p.text(
        egui::pos2(rect.center().x, rect.bottom() - 1.0),
        egui::Align2::CENTER_BOTTOM,
        format!("{}  –  {}", fmt(*lo as f64), fmt(*hi as f64)),
        egui::FontId::proportional(11.5),
        Color32::from_gray(155),
    );
}

fn fmt(v: f64) -> String {
    if v != 0.0 && (v.abs() < 0.01 || v.abs() >= 1e5) {
        format!("{v:.2e}")
    } else if v.fract() == 0.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.2}")
    }
}

fn unit(u: &str) -> String {
    match u {
        "micrometer" | "micron" => "µm",
        "nanometer" => "nm",
        "millimeter" => "mm",
        "centimeter" => "cm",
        "meter" => "m",
        "angstrom" => "Å",
        "picometer" => "pm",
        "" => "px", // no physical unit declared: the scale is in voxels
        other => other,
    }
    .to_string()
}

/// Metric prefixes, so a 20000 µm bar reads as 20 mm.
const LADDER: [(&str, f64); 5] = [
    ("pm", 1e-12),
    ("nm", 1e-9),
    ("µm", 1e-6),
    ("mm", 1e-3),
    ("m", 1.0),
];

fn rescale(v: f64, unit: &str) -> (f64, String) {
    let Some(base) = LADDER.iter().find(|(n, _)| *n == unit) else {
        return (v, unit.to_string());
    };
    let m = v * base.1;
    let (n, f) = LADDER
        .iter()
        .rev()
        .find(|(_, f)| m >= *f * 0.999)
        .unwrap_or(&LADDER[0]);
    (m / f, n.to_string())
}

/// Bar of a round physical length, about 110 px long, in the corner of a view.
fn scale_bar(ui: &mut egui::Ui, rect: egui::Rect, upp: f32, unit: &str) {
    let raw = (110.0 * upp) as f64;
    if !(raw.is_finite() && raw > 0.0) {
        return;
    }
    let mag = 10f64.powf(raw.log10().floor());
    let nice = [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|m| m * mag)
        .min_by(|a, b| (a - raw).abs().partial_cmp(&(b - raw).abs()).unwrap())
        .unwrap();
    let px = (nice / upp as f64) as f32;
    if px < 20.0 || px > rect.width() * 0.8 {
        return;
    }
    let y = rect.bottom() - 18.0;
    let x0 = rect.left() + 14.0;
    let p = ui.painter().with_clip_rect(rect);
    let stroke = egui::Stroke::new(2.5_f32, Color32::WHITE);
    p.hline(x0..=(x0 + px), y, stroke);
    p.vline(x0, (y - 4.0)..=(y + 4.0), stroke);
    p.vline(x0 + px, (y - 4.0)..=(y + 4.0), stroke);
    let (shown, unit) = rescale(nice, unit);
    p.text(
        egui::pos2(x0 + px / 2.0, y - 6.0),
        egui::Align2::CENTER_BOTTOM,
        format!("{} {unit}", fmt(shown)),
        egui::FontId::proportional(12.0),
        Color32::WHITE,
    );
}

fn local_or_http(s: &str) -> Store {
    #[cfg(not(target_arch = "wasm32"))]
    if !s.starts_with("http") {
        return Store::Dir(s.into());
    }
    Store::Http(s.trim_end_matches('/').to_string())
}

#[cfg(target_arch = "wasm32")]
fn compat_note(ui: &mut egui::Ui) {
    let gpu = web_sys::window()
        .and_then(|w| js_sys::Reflect::get(&w.navigator(), &"gpu".into()).ok())
        .is_some_and(|v| !v.is_undefined());
    let fs = crate::store::wasm_fs::supported();
    let ok = |b: bool| if b { "✔" } else { "✘" };
    ui.label(
        RichText::new(format!(
            "{} WebGPU   {} File System Access",
            ok(gpu),
            ok(fs)
        ))
        .small()
        .color(if gpu && fs {
            Color32::from_rgb(120, 190, 120)
        } else {
            Color32::from_rgb(210, 170, 90)
        }),
    );
    if !fs {
        ui.label(
            RichText::new("Local folders need Chrome/Edge; use a remote URL instead.")
                .small()
                .color(Color32::from_gray(150)),
        );
    }
}
#[cfg(not(target_arch = "wasm32"))]
fn compat_note(_: &mut egui::Ui) {}

#[cfg(target_arch = "wasm32")]
fn open_local_button(ui: &mut egui::Ui, tx: &Sender<Msg>, ctx: &egui::Context) {
    let enabled = crate::store::wasm_fs::supported();
    if ui
        .add_enabled(enabled, egui::Button::new("Open local folder…"))
        .clicked()
    {
        let (tx, ctx) = (tx.clone(), ctx.clone());
        spawn(async move {
            if let Some(d) = crate::store::wasm_fs::pick().await {
                let _ = tx.send(Msg::Open(Store::Fs(d)));
                ctx.request_repaint();
            }
        });
    }
}
#[cfg(not(target_arch = "wasm32"))]
fn open_local_button(ui: &mut egui::Ui, _: &Sender<Msg>, _: &egui::Context) {
    ui.label(RichText::new("(native: type a path above)").small());
}

// ---- screenshot ----------------------------------------------------------

fn save_png(img: &egui::ColorImage) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, img.width() as u32, img.height() as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let bytes: &[u8] = bytemuck::cast_slice(&img.pixels);
    enc.write_header().ok()?.write_image_data(bytes).ok()?;
    Some(out)
}

#[cfg(target_arch = "wasm32")]
fn deliver(png: Vec<u8>) -> Option<String> {
    use wasm_bindgen::JsCast;
    let doc = web_sys::window()?.document()?;
    let arr = js_sys::Array::of1(&js_sys::Uint8Array::from(&png[..]).into());
    let opts = web_sys::BlobPropertyBag::new();
    opts.set_type("image/png");
    let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&arr, &opts).ok()?;
    let url = web_sys::Url::create_object_url_with_blob(&blob).ok()?;
    let a: web_sys::HtmlAnchorElement = doc.create_element("a").ok()?.dyn_into().ok()?;
    a.set_href(&url);
    a.set_download("ome-ngff-viewer.png");
    a.click();
    let _ = web_sys::Url::revoke_object_url(&url);
    Some("Screenshot downloaded.".into())
}

#[cfg(not(target_arch = "wasm32"))]
fn deliver(png: Vec<u8>) -> Option<String> {
    let p = std::env::current_dir().ok()?.join("screenshot.png");
    std::fs::write(&p, png).ok()?;
    Some(format!("Screenshot saved to {}", p.display()))
}
