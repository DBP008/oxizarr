use crate::export;
use crate::ngff::{self, Cache, Channel, Chans, Cmap, Image, Roi, Source, Volume, MAX_CHANNELS};
use crate::render::{Draw, Resources, Uni, TILES, VIEWS};
use crate::store::{spawn, Store};
use eframe::egui_wgpu;
use egui::{Color32, RichText, Vec2};
use egui_phosphor::fill as ico;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

#[derive(PartialEq, Clone, Copy)]
pub enum Mode {
    Two,
    Ortho,
    Three,
}

/// What a 3D ray does with the samples it takes. The index is the shader's, so this
/// order is the one `fs` switches on.
const RAYS: [&str; 4] = ["max intensity", "mean", "composite", "isosurface"];

enum Msg {
    Sources(u64, Box<Result<Vec<Source>, String>>),
    Image(u64, Box<Result<Image, String>>),
    Base(u64, Box<Result<(Arc<Volume>, String), String>>),
    Detail(u64, Box<Result<(Arc<Volume>, String), String>>),
    /// An export finished: where the files went, or why it stopped.
    Exported(u64, Result<String, String>),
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
    u: Uni,
}

#[derive(PartialEq, Clone, Copy)]
enum Drag {
    None,
    Pan,
    Cross,
    /// An annotation being drawn, moved (`None`) or edited at one vertex (`Some(k)`).
    Ann(usize, Option<usize>),
    /// A pencil stroke, collecting points for as long as the button is down.
    Pencil(usize),
    /// A wand click being widened. The index is where its polygons start in `anns`:
    /// every frame of the drag throws them away and floods again.
    Wand(usize),
}

impl Drag {
    /// Is the annotations layer holding this drag? Miss a variant here and `slice` takes the
    /// drag back for panning halfway through a stroke.
    fn on_ann(self) -> bool {
        matches!(self, Drag::Ann(..) | Drag::Pencil(..) | Drag::Wand(..))
    }
}

// =========================================================================
// One open image: its data, its view state, and its slice of the renderer.
// =========================================================================

struct Doc {
    id: u64,
    title: String,
    /// The rename in progress (double-click the sidebar heading), and whether the
    /// title is the user's: then nothing the store says replaces it.
    renaming: Option<String>,
    renamed: bool,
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
    /// The locked quantisation range per *stored* channel, `None` until a load has
    /// measured one: a store with more channels than the shader has slots loads them
    /// a few at a time, so each locks when it is first on screen.
    norm: Vec<Option<(f32, f32)>>,
    /// Histograms, taken with `norm` and kept, per stored channel.
    bins: Vec<Option<[u32; 64]>>,

    status: String,
    /// Where the last streamed load's time went. Shown under the status line.
    timing: String,
    visible: bool,
    base_level: usize,
    t: usize,
    playing: bool,
    /// Cap on playback rate. Loads are the real ceiling, so this can only slow it
    /// down — which is the point on a store that plays faster than you can look.
    fps: f32,
    last_frame: f64,
    mode: Mode,
    /// Crosshair position, normalised, in z / y / x order.
    cross: [f32; 3],
    views: [View; 3],
    placed: [Placed; 3],
    drag: Drag,
    cam: (f32, f32, f32), // yaw, pitch, distance
    gamma: f32,
    steps: i32,
    /// Ray-march technique, indexing `RAYS`; the shader reads it from `u.misc.z`.
    ray: usize,
    /// Absorption per unit of ray (`composite`) and the surface threshold
    /// (`isosurface`) — they share `u.misc.w`, since only one is ever live.
    density: f32,
    iso: f32,
    /// First uniform slot this image's viewports write to; set when tiling.
    slot_base: u64,
    /// True until the first image loads, when the mode is still up for grabs.
    fresh: bool,
    /// Colormap forced on every channel when the image loads (the demo asks for one).
    cmap: Option<Cmap>,
    /// Drawn on top of this image instead of in a pane of its own.
    overlay_on: Option<u64>,
    opacity: f32,
    panels: Vec<Panel>,

    /// Annotations drawn on this image, the tool drawing them (`None` is select), the
    /// selected one, and the one being built a vertex at a time.
    anns: Vec<Ann>,
    tool: Option<Kind>,
    sel: Option<usize>,
    draw: Option<usize>,
    /// The annotation under the cursor, and which of its vertices if any — rewritten every
    /// frame, by the canvas from `pick` and by the table from a row hover. Both halves
    /// read it, so lighting up one lights the other.
    hover: Option<(usize, Option<usize>)>,
    /// The annotation a context menu was opened on: the menu outlives the hover.
    menu: Option<usize>,
    /// Where a two-corner drag began, so Alt can grow the shape about it.
    anchor: [f32; 3],
    /// Set when an annotation was clicked outside 2D, and drained by `App::update`,
    /// which switches to 2D and opens the pane. Only `App` can do either: it owns the
    /// mode default for the next image, an overlay follows its host, and the pane is
    /// its own.
    want_2d: bool,
    /// How far a pencil stroke may stray from the hand that drew it, in the image's
    /// own units — so a stroke smooths the same way however far it is zoomed in.
    /// Set from the voxel size when the image opens, since a nanometre store and a
    /// micrometre one have nothing in common on this scale.
    smooth: f32,
    /// How far the wand's traced outline is rounded off, in the image's own units and
    /// for the same reason as `smooth`. This one *moves* vertices — RDP only ever drops
    /// them, so without it a staircase thins into a coarser staircase.
    wand_smooth: f32,
    /// Whole-list snapshots, pushed at gesture boundaries (see `Doc::annotation`).
    undo: egui::util::undoer::Undoer<Vec<Ann>>,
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
            renaming: None,
            renamed: false,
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
            norm: vec![],
            bins: vec![],
            status: "reading…".into(),
            timing: String::new(),
            visible: true,
            base_level: 0,
            t: 0,
            playing: false,
            fps: 10.0,
            last_frame: 0.0,
            mode,
            cross: [0.5; 3],
            views: [View::default(); 3],
            placed: [Placed::default(); 3],
            drag: Drag::None,
            cam: (0.7, 0.4, 2.5),
            gamma: 1.0,
            steps: 192,
            ray: 0,
            density: 4.0,
            iso: 0.35,
            slot_base: 0,
            fresh: true,
            cmap: None,
            overlay_on: None,
            opacity: 0.6,
            panels: vec![],
            anns: vec![],
            tool: None,
            sel: None,
            draw: None,
            hover: None,
            menu: None,
            anchor: [0.0; 3],
            want_2d: false,
            smooth: 0.0,
            wand_smooth: 0.0,
            undo: Default::default(),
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
        self.norm.clear();
        self.bins.clear();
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
        let Some(img) = self.img.as_ref() else {
            return 1;
        };
        if self.mode == Mode::Two {
            return 1;
        }
        let v = img.voxel(level); // (z, y, x)
        if v[0] <= 0.0 {
            return 1;
        }
        ((v[2].max(v[1]) / v[0]).round() as usize).max(1)
    }

    /// Move the z plane by `d` planes, in level-0 indices — what the z slider shows.
    fn nudge_z(&mut self, d: i32) {
        let Some(img) = self.img.as_ref() else { return };
        let nz = img.len_of(0, "z");
        if nz <= 1 {
            return;
        }
        let z = ((self.cross[0] * nz as f32) as i32).clamp(0, nz as i32 - 1);
        let z = (z + d).clamp(0, nz as i32 - 1);
        self.cross[0] = (z as f32 + 0.5) / nz as f32;
    }

    /// Move the timepoint by `d`. `stream` notices and debounces the reload.
    fn nudge_t(&mut self, d: i32) {
        let Some(img) = self.img.as_ref() else { return };
        let nt = img.len_of(0, "t") as i32;
        if nt <= 1 {
            return;
        }
        self.t = (self.t as i32 + d).clamp(0, nt - 1) as usize;
    }

    /// Back to the opening view: no pan, no zoom, camera where it started. There is
    /// otherwise no way back from a zoom that went somewhere empty.
    fn fit(&mut self) {
        self.views = [View::default(); 3];
        self.cam = (0.7, 0.4, 2.5);
    }

    /// The physical position and channel values under a point, given normalised view
    /// coordinates in (z, y, x) order. `None` once there is nothing loaded to read.
    fn probe(&self, n: [f32; 3]) -> Option<String> {
        let img = self.img.as_ref()?;
        let dims = img.dims(0);
        let vox = img.voxel(0); // (z, y, x), in `unit`s
        let unit = unit(&img.unit());
        // ROI order is (x, y, z); view order is its reverse
        let idx = [0usize, 1, 2]
            .map(|a| ((n[2 - a] * dims[a] as f32) as usize).min(dims[a].saturating_sub(1)));
        let mut out = String::new();
        for (a, name) in ["x", "y", "z"].iter().enumerate() {
            let (p, u) = rescale((idx[a] as f32 * vox[2 - a]) as f64, &unit);
            out += &format!("{name} {} {u}  ", fmt(p));
        }
        // the same point in one loaded box, which is a level and possibly z-strided.
        // `detail` first where it reaches, as the shader and the wand both do: zoomed
        // in, the overview's value is a blockier answer than the pixel under the cursor
        let read = |v: &Volume| {
            let l = img.dims(v.roi.level);
            let mut c = [0usize; 3];
            for a in 0..3 {
                let g = ((n[2 - a] * l[a] as f32) as usize).min(l[a].saturating_sub(1));
                let o = v.roi.origin[a];
                if g < o || g >= o + v.roi.size[a] {
                    return None; // outside this box; the caller tries the next one
                }
                c[a] = if a == 2 { (g - o) / v.roi.zstep } else { g - o };
            }
            let (sx, sy) = (v.roi.size[0], v.roi.size[1]);
            let mut s = String::new();
            for ch in 0..v.nc {
                let i = (c[2] * v.nc + ch) * sx * sy + c[1] * sx + c[0];
                let Some(&b) = v.data.get(i) else { continue };
                let (lo, hi) = v.range[ch];
                // labels keep the id in the byte; intensities were quantised against range
                let val = if img.is_label {
                    b as f32
                } else {
                    lo + b as f32 / 255.0 * (hi - lo)
                };
                s += &format!("{}{}", if ch > 0 { " / " } else { "= " }, fmt(val as f64));
            }
            Some(s)
        };
        // outside every loaded box the honest answer is the position alone
        out += &[self.detail.as_ref(), self.base.as_ref()]
            .into_iter()
            .flatten()
            .find_map(|v| read(v))
            .unwrap_or_default();
        Some(out)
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
        let norm: Vec<_> = roi
            .ch
            .ids()
            .map(|c| self.norm.get(c).copied().flatten())
            .collect();
        let (cache, p) = (self.cache.clone(), self.progress.clone());
        spawn(async move {
            let r = ngff::load_roi(&store, &img, roi, &norm, &cache, &p).await;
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
            ch: self.chans(),
        };
        if self.mode == Mode::Two && dims[2] > 1 {
            let g = img.grain(self.base_level)[2];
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

    fn on_image(&mut self, mut img: Image, ctx: &egui::Context) {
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
        // a label image's own name is usually just "0", some writers use "/", and
        // plenty write a placeholder "Image": in each case the name we derived from
        // the store — its file name — is the better one
        let generic =
            !img.name.chars().any(char::is_alphanumeric) || img.name.eq_ignore_ascii_case("image");
        if !generic && !img.is_label && !self.renamed {
            self.title = img.name.clone();
        }
        // the pencil's tolerance is in this image's units, so it only has a sensible
        // default once the voxel size is known: two voxels across. The wand's rounding
        // is the same length for the same reason.
        self.smooth = 2.0 * v[2];
        self.wand_smooth = 2.0 * v[2];
        // the coarsest level is the whole-image context texture
        self.base_level = img.levels.len() - 1;
        let nc = chans_of(&img).len();
        let d = img.dims(self.base_level);
        if !self.fits(d, nc) {
            self.busy_base = false;
            self.status = format!(
                "coarsest level ({}×{}×{}) is too big for this GPU",
                d[0], d[1], d[2]
            );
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
        if let Some(m) = self.cmap {
            img.channels.iter_mut().for_each(|c| c.cmap = m);
        }
        self.img = Some(img);
        self.load_base(ctx);
    }

    /// The answer to "coarsest level is too big": strided levels below it, then open
    /// the image again as if the store had shipped them.
    fn build_pyramid(&mut self, ctx: &egui::Context) {
        let Some(mut img) = self.img.take() else {
            return;
        };
        let nc = chans_of(&img).len();
        img.extend_pyramid(|d| self.fits(d, nc));
        self.busy_base = true;
        self.on_image(img, ctx);
    }

    fn chans(&self) -> Chans {
        self.img.as_ref().map_or(Chans::first(1), chans_of)
    }

    fn on_base(&mut self, v: Arc<Volume>, gen: u64) {
        // An empty channel has no range to lock: `Volume::range` falls back to (0, 1)
        // for a channel it found no signal in, and locking that blows every later
        // timepoint out to full intensity. `idr0044A/4007801` opens on t=0, which is
        // blank; its data starts around t=100. Per channel, so a blank one alongside
        // a live one waits for its own signal.
        let plane = v.roi.size[0] * v.roi.size[1];
        if let Some(img) = self.img.as_mut() {
            let n = img.channels.len();
            self.norm.resize(n, None);
            self.bins.resize(n, None);
            for (k, ch) in v.roi.ch.ids().enumerate() {
                if ch >= n || self.norm[ch].is_some() {
                    continue;
                }
                let lit = v
                    .data
                    .chunks(plane)
                    .skip(k)
                    .step_by(v.nc)
                    .any(|p| p.iter().any(|&b| b != 0));
                if !lit {
                    continue;
                }
                let r = v.range[k];
                self.norm[ch] = Some(r);
                self.bins[ch] = v.bins.get(k).copied();
                let c = &mut img.channels[ch];
                c.dmin = r.0;
                c.dmax = r.1;
                c.lo = c.lo.clamp(r.0, r.1);
                c.hi = c.hi.clamp(r.0, r.1);
                if c.hi <= c.lo {
                    (c.lo, c.hi) = r;
                }
            }
        }
        self.base_gen = gen;
        self.base = Some(v);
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
        let nc = chans_of(img).len();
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
            let chunk = img.grain(level);
            let mut lo = [0usize; 3];
            let mut hi = [0usize; 3];
            for a in 0..3 {
                // lo must stay a valid index: the crosshair can sit exactly on 1.0,
                // and `clamp` panics when its bounds cross
                lo[a] = ((vis[a][0] * dims[a] as f32).max(0.0) as usize).min(dims[a] - 1);
                hi[a] = ((vis[a][1] * dims[a] as f32).ceil() as usize).clamp(lo[a] + 1, dims[a]);
            }
            // Snapping to whole chunks is what lets a small pan reuse the ROI it
            // already has, but a store with 512³ chunks (bioformats2raw writes those)
            // has a snapped box of 134 M voxels at *every* fine level — several times
            // the budget — so snapping alone would put levels 0..2 out of reach
            // forever. Give up the alignment one step at a time instead of coarsening:
            // the tail first, then the origin. Every candidate spans the same chunks
            // or fewer, so nothing extra is ever fetched.
            let al = [0, 1, 2].map(|a| lo[a] / chunk[a] * chunk[a]);
            let ah = [0, 1, 2].map(|a| (hi[a].div_ceil(chunk[a]) * chunk[a]).min(dims[a]));
            for (origin, e) in [(al, ah), (al, hi), (lo, hi)] {
                let size = [0, 1, 2].map(|a| e[a] - origin[a]);
                // the z step is what the budget is checked against: it is the loaded
                // depth, not the box's
                if self.fits([size[0], size[1], size[2].div_ceil(zstep)], nc) {
                    return Some(Roi {
                        level,
                        t: self.t,
                        origin,
                        size,
                        zstep,
                        ch: self.chans(),
                    });
                }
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
        // the shader's channel slots follow the base: a detail packing another set
        // would paint one channel's voxels in another's colour until the base caught up
        if self.base.as_ref().is_some_and(|b| b.roi.ch != self.chans()) {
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
        // A neighbour costs one grain of bytes per axis, and a grain of 512³ uint16 is
        // ~98 MB on the wire: six of those is 590 MB fetched to speculate with, into a
        // 512 MB cache it would evict entirely.
        // ponytail: a voxel count, not the compressed size the cache actually spends;
        // key it off `Cache`'s measured bytes per chunk if a store lands in between.
        if g.iter().product::<usize>() > 4 << 20 {
            return;
        }
        // one grain over, or one box over where the box is smaller than a grain —
        // `desired` gives up the chunk alignment when a grain will not fit the budget
        let g = img.grain(roi.level);
        let step = [0, 1, 2].map(|a| g[a].min(roi.size[a]));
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
            self.ray as f32,
            if self.ray == 3 {
                self.iso
            } else {
                self.density
            },
        ];
        if let Some(v) = &self.base {
            // per texture slot: whichever stored channel the base packed there
            for (k, ch) in v.roi.ch.ids().enumerate() {
                let (Some(c), Some(Some((lo, hi)))) = (img.channels.get(ch), self.norm.get(ch))
                else {
                    continue;
                };
                let n = |x: f32| ((x - lo) / (hi - lo).max(1e-9)).clamp(0.0, 1.0);
                u.color[k] = [c.color[0], c.color[1], c.color[2], c.on as u8 as f32];
                u.win[k] = [n(c.lo), n(c.hi), c.cmap as u8 as f32, 0.0];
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
        // take what the panel needs from the image up front: the rest of this
        // function nudges z, t and the view, which all want `self` mutably
        let Some((e, ustr)) = self.img.as_ref().map(|i| (i.extent(0), unit(&i.unit()))) else {
            return false;
        };
        let (ha, va) = in_plane(axis);
        // `in_plane` is in view order (z, y, x); `extent` is (x, y, z) — reverse it, so
        // the panel's aspect can never disagree with the axes it actually shows
        let (w, h) = (e[2 - ha], e[2 - va]);
        let (rw, rh) = (rect.width(), rect.height());
        let ortho = self.mode == Mode::Ortho;
        let pinched = pinch(ui, rect);
        if resp.hovered() || pinched.is_some() {
            let (d, mods) = ui.input(|i| (i.smooth_scroll_delta, i.modifiers));
            // the OS turns shift+wheel into horizontal scroll on some platforms, so
            // take whichever axis actually moved. A pinch has no modifiers: it is
            // always a zoom, never a scrub.
            let (sc, mods) = pinched.map_or(
                (if mods.shift { d.x + d.y } else { d.y }, mods),
                |(sc, _)| (sc, egui::Modifiers::NONE),
            );
            // wheel with a modifier scrubs the stack instead of zooming: z and t are
            // the two things you move constantly, and the sliders are in the sidebar
            if sc != 0.0 && (mods.shift || mods.ctrl || mods.alt || mods.command) {
                touched = true;
                let step = if sc > 0.0 { 1 } else { -1 };
                if mods.shift {
                    self.nudge_z(step);
                } else {
                    self.nudge_t(step);
                }
            } else if sc != 0.0 {
                touched = true;
                let old = self.views[axis].zoom;
                let new = (old * (sc * 0.002).exp()).clamp(1.0, 500.0);
                // keep whatever is under the cursor (or the pinch) under it
                if let Some(p) = pinched.map(|(_, p)| p).or(resp.hover_pos()) {
                    let f = [
                        (p.x - rect.left()) / rw - 0.5,
                        (p.y - rect.top()) / rh - 0.5,
                    ];
                    let k = 1.0 - old / new;
                    let m = e[0].max(e[1]).max(e[2]);
                    let fit = if self.mode == Mode::Ortho {
                        (m / rw).max(m / rh)
                    } else {
                        (w / rw).max(h / rh)
                    };
                    let sc0 = [rw * fit / old / w, rh * fit / old / h];
                    shift(
                        &mut self.views,
                        ortho,
                        axis,
                        f[0] * sc0[0] * k,
                        f[1] * sc0[1] * k,
                    );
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
        // units-per-pixel that fits the plane, then the zoom on top. In Ortho every
        // panel fits the *whole volume* instead, so all three share one scale and the
        // crosshair lands on the same screen offset in each of them
        let fit = if ortho {
            let m = e[0].max(e[1]).max(e[2]);
            (m / rw).max(m / rh)
        } else {
            (w / rw).max(h / rh)
        };
        let upp = fit / self.views[axis].zoom;
        let scale = [rw * upp / w.max(1e-6), rh * upp / h.max(1e-6)];

        let v = self.views[axis];
        let off0 = [v.c[0] - scale[0] / 2.0, v.c[1] - scale[1] / 2.0];
        // screen -> normalised (z, y, x) through the same mapping the annotations use:
        // a second copy of it here is how an annotation stops sitting where it was drawn
        let (_, un0) = plane_map(rect, axis, off0, scale, self.cross[axis]);

        // annotations claim the drag first: with a tool live, or an annotation under the
        // cursor, a drag is drawing, not panning — unless Space is held, which is the
        // way back to the view without putting the tool down. Held, not pressed: it is
        // a modifier for the drag, so `keys` leaves playback alone while a tool is live
        // and a drag already in flight keeps whatever it started as.
        let hand = ui.input(|i| i.key_down(egui::Key::Space));
        if hand && resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        }
        let took = !hand && self.ann_input(&resp, rect, axis, off0, scale);
        if resp.drag_started() && !self.drag.on_ann() {
            let near = resp.interact_pointer_pos().is_some_and(|p| {
                let q = un0(p);
                self.mode == Mode::Ortho
                    && ((q[ha] - self.cross[ha]).abs() / scale[0] * rw < 14.0
                        || (q[va] - self.cross[va]).abs() / scale[1] * rh < 14.0)
            });
            self.drag = if near { Drag::Cross } else { Drag::Pan };
        }
        if resp.drag_stopped() {
            self.drag = Drag::None;
        }
        if resp.dragged() && self.drag == Drag::Pan {
            let d = resp.drag_delta();
            shift(
                &mut self.views,
                ortho,
                axis,
                -d.x * upp / w.max(1e-6),
                -d.y * upp / h.max(1e-6),
            );
        }
        let v = self.views[axis];
        let off = [v.c[0] - scale[0] / 2.0, v.c[1] - scale[1] / 2.0];
        let (_, un) = plane_map(rect, axis, off, scale, self.cross[axis]);

        let annotating = took || self.tool.is_some() || self.drag.on_ann();
        if resp.double_clicked() && !annotating {
            self.fit();
        }
        // A click sets the crosshair in 2D as well as Ortho: it changes nothing on
        // screen there, but switching to Ortho then lands where you were looking.
        let moving =
            !annotating && ((resp.dragged() && self.drag == Drag::Cross) || resp.clicked());
        if moving {
            if let Some(p) = resp.interact_pointer_pos() {
                let q = un(p);
                self.cross[ha] = q[ha].clamp(0.0, 1.0);
                self.cross[va] = q[va].clamp(0.0, 1.0);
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
        self.panels.push(Panel { rect, u });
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
        self.ann_draw(ui, rect, axis, off, scale, resp.hover_pos());
        if scalebar {
            scale_bar(ui, rect, upp, &ustr);
        }
        if let Some(p) = resp.hover_pos() {
            let n = un(p);
            if n.iter().all(|v| (0.0..=1.0).contains(v)) {
                if let Some(txt) = self.probe(n) {
                    ui.painter().text(
                        rect.right_bottom() + Vec2::new(-8.0, -4.0),
                        egui::Align2::RIGHT_BOTTOM,
                        txt,
                        egui::FontId::monospace(11.5),
                        Color32::from_gray(205),
                    );
                }
            }
        }
        ui.painter().text(
            rect.left_top() + Vec2::new(8.0, 6.0),
            egui::Align2::LEFT_TOP,
            format!(
                "{}  ×{:.1}",
                ["XY", "XZ", "ZY"][axis],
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
        if resp.double_clicked() {
            self.fit();
        }
        let pinched = pinch(ui, rect);
        if resp.hovered() || pinched.is_some() {
            let (sc, mods) = ui.input(|i| (i.smooth_scroll_delta.y, i.modifiers));
            // a pinch carries no modifiers, so it never scrubs
            let sc = pinched.map_or(sc, |(sc, _)| sc);
            if sc != 0.0 && (mods.ctrl || mods.alt || mods.command) {
                touched = true;
                self.nudge_t(if sc > 0.0 { 1 } else { -1 });
            } else if sc != 0.0 {
                touched = true;
                self.cam.2 = (self.cam.2 * (-sc * 0.002).exp()).clamp(0.6, 20.0);
            }
        }
        let Some(img) = self.img.as_ref() else {
            return false;
        };
        let e = img.extent(0);
        let m = e[0].max(e[1]).max(e[2]).max(1e-6);
        let ext = glam::Vec3::new(e[0] / m, e[1] / m, e[2] / m);
        let (yaw, pitch, dist) = self.cam;
        let eye = glam::Vec3::new(
            dist * pitch.cos() * yaw.sin(),
            dist * pitch.sin(),
            dist * pitch.cos() * yaw.cos(),
        );
        let view = glam::camera::rh::view::look_at_mat4(eye, glam::Vec3::ZERO, glam::Vec3::Y);
        let proj = glam::camera::rh::proj::directx::perspective(0.9, rect.width() / rect.height(), 0.01, 100.0);
        // unit-cube space -> world: centre it and stretch by the physical extent
        let model =
            glam::Mat4::from_scale(ext) * glam::Mat4::from_translation(glam::Vec3::splat(-0.5));
        let inv = (proj * view * model).inverse();

        let mut u = self.uni();
        u.cam = [eye.x, eye.y, eye.z, 1.0];
        u.inv_vp = inv.to_cols_array_2d();
        self.panels.push(Panel { rect, u });
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            self.callback(3, u),
        ));
        // the hint is painted on the canvas, so a screenshot would keep it
        let shooting = ui.ctx().data(|d| d.get_temp(shooting())).unwrap_or(false);
        if !shooting { ui.painter().text(
            rect.left_top() + Vec2::new(8.0, 6.0),
            egui::Align2::LEFT_TOP,
            format!("3D {} — drag to orbit, scroll to zoom", RAYS[self.ray]),
            egui::FontId::monospace(12.0),
            Color32::from_gray(190),
        );
        }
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
                // Nothing to paint yet, so this is the whole app for the first few
                // seconds of a deep link. A spinner says "working" where a line of
                // grey text reads as "broken".
                if self.busy().is_some() {
                    ui.put(
                        egui::Rect::from_center_size(
                            rect.center() - Vec2::new(0.0, 26.0),
                            Vec2::splat(28.0),
                        ),
                        egui::Spinner::new().size(28.0),
                    );
                }
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    &self.status,
                    egui::FontId::proportional(14.0),
                    Color32::from_gray(140),
                );
                let too_big = self
                    .img
                    .as_ref()
                    .is_some_and(|i| !self.fits(i.dims(i.levels.len() - 1), chans_of(i).len()));
                if too_big && self.busy().is_none() {
                    let at = egui::Rect::from_center_size(
                        rect.center() + Vec2::new(0.0, 32.0),
                        Vec2::new(220.0, 28.0),
                    );
                    if ui
                        .put(at, egui::Button::new("Build a coarser level on the fly"))
                        .on_hover_text(
                            "Reads the coarsest stored level with a stride. Nothing is \
                             written, but the first load fetches and inflates all of it.",
                        )
                        .clicked()
                    {
                        self.build_pyramid(ui.ctx());
                    }
                }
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
        // A load takes seconds and used to show nothing but a black tile unless the
        // Dev panel happened to be open. `busy()` already had the numbers.
        if let Some((what, p)) = self.busy() {
            let strip = egui::Rect::from_min_max(
                rect.left_top(),
                egui::pos2(rect.right(), rect.top() + 3.0),
            );
            ui.painter().rect_filled(strip, 0.0, Color32::from_gray(55));
            let w = rect.width() * p.clamp(0.02, 1.0);
            ui.painter().rect_filled(
                egui::Rect::from_min_max(
                    strip.left_top(),
                    egui::pos2(rect.left() + w, strip.bottom()),
                ),
                0.0,
                ACCENT,
            );
            ui.painter().text(
                rect.right_top() + Vec2::new(-8.0, 8.0),
                egui::Align2::RIGHT_TOP,
                format!("{what} {:.0}%", p * 100.0),
                egui::FontId::monospace(11.5),
                Color32::from_gray(190),
            );
        }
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
            u.p0[0] = p.u.p0[0];
            u.p0[1] = p.u.p0[1];
            u.p1 = p.u.p1;
            u.cam = p.u.cam;
            u.inv_vp = p.u.inv_vp;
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
        match &mut self.renaming {
            Some(buf) => {
                let r = ui.add(egui::TextEdit::singleline(buf).desired_width(f32::INFINITY));
                // focus once, on the frame the editor appears; after that leaving it
                // is how the rename is committed
                if !r.has_focus() && !r.lost_focus() {
                    r.request_focus();
                }
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    self.renaming = None;
                } else if r.lost_focus() {
                    // Enter or a click elsewhere commits; an empty name is no name
                    let t = buf.trim().to_string();
                    if !t.is_empty() {
                        self.title = t;
                        self.renamed = true;
                    }
                    self.renaming = None;
                }
            }
            None => {
                let r = ui
                    .add(
                        egui::Label::new(RichText::new(&self.title).strong())
                            .truncate()
                            .sense(egui::Sense::click()),
                    )
                    .on_hover_text(format!("{}\n(double-click to rename)", self.title));
                if r.double_clicked() {
                    self.renaming = Some(self.title.clone());
                }
            }
        }
        // sliders sit between a label and their value box: leave room for both,
        // or the row is wider than the panel and drags the panel wider with it
        ui.spacing_mut().slider_width = (ui.available_width() - 140.0).max(60.0);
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
                    .width((ui.available_width() - 60.0).max(110.0))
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
                ui.spacing_mut().slider_width -= 26.0;
                if ui.add(egui::Slider::new(&mut t, 0..=nt - 1)).changed() {
                    self.t = t;
                }
                let play = if self.playing {
                    iconed(ico::PAUSE, AMBER, "")
                } else {
                    iconed(ico::PLAY, GREEN, "")
                };
                if ui.selectable_label(self.playing, play).clicked() {
                    self.playing = !self.playing;
                }
            });
            if self.playing {
                ui.horizontal(|ui| {
                    ui.label("fps");
                    ui.add(egui::Slider::new(&mut self.fps, 1.0..=30.0).logarithmic(true))
                        .on_hover_text("Upper bound only — playback waits for each load");
                });
            }
            // gated on the overview only: a detail load in flight must not stall playback
            let now = ctx.input(|i| i.time);
            if self.playing && !self.busy_base {
                if now - self.last_frame >= (1.0 / self.fps as f64) {
                    self.last_frame = now;
                    self.t = (self.t + 1) % nt;
                    reload = true;
                }
                ctx.request_repaint_after(std::time::Duration::from_millis(16));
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
                ui.label("render");
                egui::ComboBox::from_id_salt(("ray", self.id))
                    .selected_text(RAYS[self.ray])
                    .show_ui(ui, |ui| {
                        for (i, n) in RAYS.iter().enumerate() {
                            ui.selectable_value(&mut self.ray, i, *n);
                        }
                    });
            });
            if self.ray == 2 {
                ui.horizontal(|ui| {
                    ui.label("density");
                    ui.add(egui::Slider::new(&mut self.density, 0.5..=40.0).logarithmic(true))
                        .on_hover_text("How much each sample absorbs along the ray");
                });
            }
            if self.ray == 3 {
                ui.horizontal(|ui| {
                    ui.label("level");
                    ui.add(egui::Slider::new(&mut self.iso, 0.02..=1.0))
                        .on_hover_text(
                            "The intensity the surface is drawn at, after the contrast range",
                        );
                });
            }
            ui.horizontal(|ui| {
                ui.label("steps");
                ui.add(egui::Slider::new(&mut self.steps, 32..=512));
            });
        }

        ui.separator();
        ui.label(RichText::new("Channels").strong());
        if let Some(im) = &mut self.img {
            channels_ui(ui, &mut im.channels, &self.bins);
        }

        // playback advances one frame per completed load, so it needs no debounce;
        // a scrubbed `t` goes through `stream`, which debounces every base reload
        if reload {
            self.base_due = f64::INFINITY;
            self.load_base(ctx);
        }
    }
}

/// The demo: every sample, in the mode (and colormap) that shows it off.
const EXAMPLES: [(&str, Mode, Option<Cmap>); 5] = [
    ("https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0051/180712_H2B_22ss_Courtney1_20180712-163837_p00_c00_preview.zarr", Mode::Two, None),
    ("https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0066/ExpA_VIP_ASLM_on.zarr", Mode::Ortho, None),
    ("https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0066/ExpD_chicken_embryo_MIP.ome.zarr", Mode::Two, Some(Cmap::Viridis)),
    ("https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0062A/6001240_labels.zarr", Mode::Three, None),
    ("https://livingobjects.ebi.ac.uk/idr/zarr/v0.4/idr0044A/4007801.zarr", Mode::Ortho, None),
];

/// Titles come from dataset names and can be very long; keep the UI readable.
fn short(s: &str, n: usize) -> String {
    match s.char_indices().nth(n) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

/// Horizontal and vertical axis of a slice view, as **view indices** (0 z, 1 y, 2 x) —
/// the order `cross` and `views` use. Reverse them (`2 - i`) for ROI order (x, y, z).
/// Moves the centre of view `axis` by a normalised in-plane delta. In Ortho the three
/// panels share axes, so the delta is resolved into world axes and applied to every
/// panel showing one — otherwise their centres drift apart and only the panel under
/// the cursor follows what you did.
fn shift(views: &mut [View; 3], ortho: bool, axis: usize, dh: f32, dv: f32) {
    if !ortho {
        views[axis].c[0] += dh;
        views[axis].c[1] += dv;
        return;
    }
    let (ha, va) = in_plane(axis);
    let mut dw = [0.0_f32; 3];
    dw[ha] = dh;
    dw[va] = dv;
    for (a, v) in views.iter_mut().enumerate() {
        let (h, t) = in_plane(a);
        v.c[0] += dw[h];
        v.c[1] += dw[t];
    }
}

/// A pinch on a touchscreen, as a wheel delta. egui reports a multi-touch gesture
/// globally, so the panel under its centre claims it; both zoom paths apply
/// `exp(sc * 0.002)`, so a pinch is just a scroll in log space and needs no second
/// code path.
fn pinch(ui: &egui::Ui, rect: egui::Rect) -> Option<(f32, egui::Pos2)> {
    let t = ui.input(|i| i.multi_touch())?;
    rect.contains(t.center_pos)
        .then(|| (t.zoom_delta.ln() / 0.002, t.center_pos))
}

pub(crate) fn in_plane(axis: usize) -> (usize, usize) {
    match axis {
        0 => (2, 1), // XY: x horizontal, y vertical
        1 => (2, 0), // XZ: x horizontal, z vertical — under XY, sharing its x
        _ => (0, 1), // ZY: z horizontal, y vertical — beside XY, sharing its y
    }
}

// =========================================================================
// Annotations: points and shapes drawn on the slice views.
//
// One struct covers every tool. napari splits Points and Shapes into two layers
// because each layer is one ndarray of fixed width; there is no array here, so
// there is no reason to split. Nothing is written to the store — annotations round-trip
// through the clipboard as JSON, since there is no settled OME-NGFF geometry
// layout to conform to.
// =========================================================================

/// napari's `shape_type` names, so an export drops straight into `add_shapes`.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Point,
    Line,
    Path,
    Rect,
    Ellipse,
    Polygon,
    /// A stroke dragged freehand. It *is* a path — that is what it exports as — and
    /// only the way it is drawn differs.
    Pencil,
    /// The magic wand. A tool, never an annotation: what it commits is a `Polygon`, so
    /// no `Ann` ever carries this kind and the arms that answer for it below are only
    /// there to keep the matches exhaustive.
    Wand,
}

/// The tool palette, in the order `A` cycles through it. `None` is select. The third
/// field is what the tool does next: the palette shows it on hover and `Doc::hint`
/// shows it under the palette, so the two can never drift apart.
const TOOLS: [(Option<Kind>, &str, &str); 9] = [
    (
        None,
        ico::CURSOR,
        "select — drag an annotation to move it, a handle to reshape it",
    ),
    (Some(Kind::Point), ico::MAP_PIN, "point — click to place"),
    (
        Some(Kind::Line),
        ico::LINE_SEGMENT,
        "line — drag two ends · Shift squares it · Alt from the centre",
    ),
    (
        Some(Kind::Rect),
        ico::RECTANGLE,
        "rectangle — drag two corners · Shift squares it · Alt from the centre",
    ),
    (
        Some(Kind::Ellipse),
        ico::CIRCLE,
        "ellipse — drag two corners · Shift squares it · Alt from the centre",
    ),
    (
        Some(Kind::Path),
        ico::SCRIBBLE,
        "path — click each vertex · Enter ends · Backspace drops one · Esc cancels",
    ),
    (
        Some(Kind::Polygon),
        ico::POLYGON,
        "polygon — click each vertex · Enter closes · Backspace drops one · Esc cancels",
    ),
    // after `Polygon`, so `from_name` still resolves an imported "polygon" to `Polygon`
    (
        Some(Kind::Wand),
        ico::MAGIC_WAND,
        "wand — click a region · drag out to widen the tolerance · Shift takes every match in view",
    ),
    // last, so `from_name` still resolves an imported "path" to `Path`
    (
        Some(Kind::Pencil),
        ico::PENCIL,
        "pencil — drag to draw freehand · Enter closes it",
    ),
];

/// Annotations cycle through these so two drawn in a row never look alike.
const ANN_COLS: [Color32; 5] = [AMBER, GREEN, VIOLET, RED, ACCENT];

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Point => "point",
            Kind::Line => "line",
            Kind::Path | Kind::Pencil => "path",
            Kind::Rect => "rectangle",
            Kind::Ellipse => "ellipse",
            Kind::Polygon | Kind::Wand => "polygon",
        }
    }
    fn from_name(s: &str) -> Option<Kind> {
        TOOLS.iter().filter_map(|t| t.0).find(|k| k.name() == s)
    }
    /// Vertices arrive one click at a time, and the shape ends only when told to.
    fn freehand(self) -> bool {
        matches!(self, Kind::Path | Kind::Polygon)
    }
}

/// An annotation on one image, lying in one slice plane. Vertices are normalised, view
/// order (z, y, x) — the same order as `Doc::cross`, so the plane axes index it
/// directly. `axis` is the plane it was drawn on; `v[i][axis]` is that plane.
#[derive(Clone, PartialEq)]
struct Ann {
    kind: Kind,
    v: Vec<[f32; 3]>,
    axis: usize,
    t: usize,
    text: String,
    /// Outline colour. Its *alpha* is the fill's, so one picker covers both and an
    /// unfilled shape is just alpha 0.
    col: Color32,
}

impl Ann {
    fn new(kind: Kind, v: Vec<[f32; 3]>, axis: usize, t: usize, n: usize) -> Ann {
        let c = ANN_COLS[n % ANN_COLS.len()];
        Ann {
            kind,
            v,
            axis,
            t,
            text: String::new(),
            col: Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 60),
        }
    }
}

/// Signed doubled area (shoelace). Positive is counter-clockwise in maths axes and
/// clockwise on screen, which is why `ear_clip` only ever uses its *sign*.
fn area2(p: &[egui::Pos2]) -> f32 {
    (0..p.len())
        .map(|i| {
            let (a, b) = (p[i], p[(i + 1) % p.len()]);
            a.x * b.y - b.x * a.y
        })
        .sum()
}

fn cross(a: egui::Pos2, b: egui::Pos2, c: egui::Pos2) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

fn in_tri(p: egui::Pos2, a: egui::Pos2, b: egui::Pos2, c: egui::Pos2) -> bool {
    cross(a, b, p) >= 0.0 && cross(b, c, p) >= 0.0 && cross(c, a, p) >= 0.0
}

/// Triangulates a polygon so it can be filled. `Shape::convex_polygon` is only correct
/// while the polygon is convex, and an outline drawn around a cell usually is not.
///
/// **It always consumes the whole polygon.** Ear clipping is only defined on a *simple*
/// one, and this is handed outlines nobody checked: a stroke closed across itself, a
/// pasted table, a traced region. Stopping at the first corner it cannot clip is the
/// worst answer available — the outline still paints, so the shape looks right and its
/// fill is a couple of giant triangles across the middle of it, which reads as a
/// rendering bug and is not one. So a degenerate corner is skipped, and a polygon with
/// no ear left falls back to clipping the least bad corner rather than giving up. A
/// self-intersecting outline has no correct filling; what it gets is a complete one.
///
// ponytail: O(n²) ear clipping, no hole support. A traced region runs to hundreds of
// vertices and costs ~2 ms, which is per frame while it is on screen — `Doc::smooth` is
// what keeps it off that. Reach for a real tessellator if it stops being enough.
fn ear_clip(p: &[egui::Pos2]) -> Vec<[u32; 3]> {
    let n = p.len();
    if n < 3 {
        return vec![];
    }
    let mut idx: Vec<u32> = (0..n as u32).collect();
    if area2(p) < 0.0 {
        idx.reverse(); // work in one winding, so a convex corner is always cross > 0
    }
    // A repeated vertex is a corner with no ear, and one is enough to stall the whole
    // triangulation — which is exactly how a diagonal pinch used to empty a fill.
    // Indices are into `p`, so dropping one here costs nothing downstream.
    idx.dedup_by(|a, b| (p[*a as usize] - p[*b as usize]).length() < 1e-6);
    while idx.len() > 2 && (p[idx[0] as usize] - p[*idx.last().unwrap() as usize]).length() < 1e-6 {
        idx.pop(); // the wrap-around pair, which `dedup_by` cannot see
    }
    let mut out = Vec::with_capacity(idx.len().saturating_sub(2));
    while idx.len() > 2 {
        let m = idx.len();
        let corner = |i: usize| {
            let (a, b, c) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
            (p[a as usize], p[b as usize], p[c as usize])
        };
        let convex = |i: usize| {
            let (pa, pb, pc) = corner(i);
            cross(pa, pb, pc) > 0.0
        };
        let ear = |i: usize| {
            let (a, b, c) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
            let (pa, pb, pc) = corner(i);
            convex(i)
                && !idx
                    .iter()
                    .any(|&k| k != a && k != b && k != c && in_tri(p[k as usize], pa, pb, pc))
        };
        // A real ear first. Failing that the outline crosses itself somewhere, so take
        // any convex corner — the overlap is confined to where it already crossed.
        // Failing even that every corner is reflex, which only a winding this function
        // got wrong can produce: clip corner 0 to keep making progress. Each arm
        // removes exactly one vertex, so this always terminates in n-2 triangles.
        let i = (0..m)
            .find(|&i| ear(i))
            .or_else(|| (0..m).find(|&i| convex(i)));
        let i = i.unwrap_or(0);
        let (a, b, c) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
        out.push([a, b, c]);
        idx.remove(i);
    }
    out
}

/// Even-odd ray crossing. The same test ear clipping implies, and what makes clicking
/// the middle of a filled region select it.
fn inside(q: egui::Pos2, p: &[egui::Pos2]) -> bool {
    let mut hit = false;
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + p.len() - 1) % p.len()]);
        if (a.y > q.y) != (b.y > q.y)
            && q.x < (b.x - a.x) * (q.y - a.y) / (b.y - a.y + f32::EPSILON) + a.x
        {
            hit = !hit;
        }
    }
    hit
}

/// Ramer–Douglas–Peucker: drop every point that was never further than `eps` from the
/// line its neighbours already describe. A stroke is hundreds of samples and each one
/// is a row in the exported table.
fn simplify(p: &[egui::Pos2], eps: f32) -> Vec<egui::Pos2> {
    let n = p.len();
    if n < 3 {
        return p.to_vec();
    }
    let (mut worst, mut at) = (0.0, 0);
    for i in 1..n - 1 {
        let d = seg_dist(p[i], p[0], p[n - 1]);
        if d > worst {
            (worst, at) = (d, i);
        }
    }
    if worst <= eps {
        return vec![p[0], p[n - 1]];
    }
    let mut out = simplify(&p[..=at], eps);
    out.pop(); // the split point belongs to both halves
    out.extend(simplify(&p[at..], eps));
    out
}

/// `simplify` on a closed ring, but never down to nothing. RDP keeps the two ends,
/// which on a ring are neighbours, so a region smaller than the tolerance measures as
/// flat and comes back as a two-point line — no polygon at all. The wand traces one
/// voxel at a time when it is zoomed in far enough, and `smooth` is two voxels, so on
/// a ring that is the common case, not the corner one.
fn thin(ring: Vec<egui::Pos2>, eps: f32) -> Vec<egui::Pos2> {
    let out = simplify(&ring, eps);
    if out.len() < 3 {
        ring
    } else {
        out
    }
}

/// A closed ring resampled at one grid unit and blurred with a Gaussian of `sigma`,
/// also in grid units. What RDP cannot do: `thin` only ever *drops* vertices, so a
/// traced staircase thins into a coarser staircase. This moves them.
///
/// **Resampling first is what makes `sigma` a length.** `trace` emits one vertex per
/// *corner*, so the spacing runs from one unit along a staircase to the whole length of
/// a straight edge; convolving that directly weighs an edge's two endpoints as heavily
/// as every step of the stairs — it drags the straight parts off their pixels while
/// barely touching the blocky ones.
///
// ponytail: one wide Gaussian pass plus an area-restoring scale, not Taubin's lambda|mu
// iteration. The scale is exact on the area the size column reports and approximate
// everywhere else; reach for Taubin if the *shape* of a thin region starts to matter.
fn blur_ring(ring: &[egui::Pos2], sigma: f32) -> Vec<egui::Pos2> {
    if sigma <= 0.0 || ring.len() < 3 {
        return ring.to_vec();
    }
    let n = ring.len();
    // arc length round the closed ring, the last -> first segment included
    let seg: Vec<f32> = (0..n)
        .map(|i| (ring[(i + 1) % n] - ring[i]).length())
        .collect();
    let perim: f32 = seg.iter().sum();
    let m = perim.round() as usize;
    if m < 8 {
        return ring.to_vec(); // a one-pixel click is a 4-vertex square; nothing to round
    }
    // one sample per grid unit, so the kernel below measures in grid units too
    let (mut at, mut acc) = (0usize, 0.0f32);
    let mut pts = Vec::with_capacity(m);
    for i in 0..m {
        let want = i as f32 * perim / m as f32;
        while at + 1 < n && acc + seg[at] < want {
            acc += seg[at];
            at += 1;
        }
        let t = ((want - acc) / seg[at].max(1e-6)).clamp(0.0, 1.0);
        pts.push(ring[at] + (ring[(at + 1) % n] - ring[at]) * t);
    }
    let r = ((3.0 * sigma).ceil() as usize).clamp(1, m / 2 - 1);
    let w: Vec<f32> = (0..=r)
        .map(|k| (-((k * k) as f32) / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f32 = w[0] + 2.0 * w[1..].iter().sum::<f32>();
    let out: Vec<egui::Pos2> = (0..m)
        .map(|i| {
            let mut v = pts[i].to_vec2() * w[0];
            for k in 1..=r {
                v += (pts[(i + k) % m].to_vec2() + pts[(i + m - k) % m].to_vec2()) * w[k];
            }
            (v / sum).to_pos2()
        })
        .collect();
    // A Gaussian pulls every point toward its centre of curvature, so the ring comes
    // back *smaller* — 12% of the area on a five-pixel-wide band at the default sigma,
    // and that area is what the size column and the exported µm² report. Scale it back
    // about its centroid: the shape is what was asked to change, the size was not.
    let (a0, a1) = (area2(ring).abs(), area2(&out).abs());
    if a1 <= 1e-6 {
        return out;
    }
    let k = (a0 / a1).sqrt();
    let c = out.iter().fold(egui::Vec2::ZERO, |s, p| s + p.to_vec2()) / m as f32;
    out.iter()
        .map(|p| (c + (*p - c.to_pos2()) * k).to_pos2())
        .collect()
}

/// One Chaikin pass: every segment gives up its ends at a quarter and three quarters,
/// which rounds the corners off without pulling the curve away from them. The two
/// endpoints stay exactly where they were drawn.
fn chaikin(p: &[egui::Pos2]) -> Vec<egui::Pos2> {
    if p.len() < 3 {
        return p.to_vec();
    }
    let mut out = vec![p[0]];
    for w in p.windows(2) {
        let d = w[1] - w[0];
        out.push(w[0] + d * 0.25);
        out.push(w[0] + d * 0.75);
    }
    out.push(p[p.len() - 1]);
    out
}

fn seg_dist(q: egui::Pos2, a: egui::Pos2, b: egui::Pos2) -> f32 {
    let ab = b - a;
    // a zero-length segment divides by the floor and lands on t = 0, which is `a`
    let t = ((q - a).dot(ab) / ab.length_sq().max(1e-6)).clamp(0.0, 1.0);
    (q - (a + ab * t)).length()
}

/// An ellipse's bounding box, from the two corners every two-vertex shape stores.
fn bbox(p: &[egui::Pos2]) -> egui::Rect {
    egui::Rect::from_two_pos(p[0], p[p.len() - 1])
}

/// Length or area of an annotation in physical units. This is what makes a shape worth more
/// than a screenshot. `e` is the level-0 extent, in (x, y, z) order.
/// How big an annotation is: the length of a line or path, the area of a region, and
/// `None` for a point, which is neither. In `unit`s, and `true` means it is a length.
fn size_of(a: &Ann, e: [f32; 3]) -> Option<(f64, bool)> {
    let (ha, va) = in_plane(a.axis);
    // normalised -> physical, in the two axes this plane shows
    let p: Vec<[f64; 2]> =
        a.v.iter()
            .map(|q| [(q[ha] * e[2 - ha]) as f64, (q[va] * e[2 - va]) as f64])
            .collect();
    let span = |p: &[[f64; 2]]| ((p[1][0] - p[0][0]).abs(), (p[1][1] - p[0][1]).abs());
    match a.kind {
        Kind::Point => None,
        Kind::Line | Kind::Path | Kind::Pencil => Some((
            p.windows(2)
                .map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt())
                .sum(),
            true,
        )),
        Kind::Rect => {
            let (w, h) = span(&p);
            Some((w * h, false))
        }
        Kind::Ellipse => {
            let (w, h) = span(&p);
            Some((std::f64::consts::PI / 4.0 * w * h, false))
        }
        Kind::Polygon | Kind::Wand => Some((
            (0..p.len())
                .map(|i| {
                    let (a, b) = (p[i], p[(i + 1) % p.len()]);
                    a[0] * b[1] - b[0] * a[1]
                })
                .sum::<f64>()
                .abs()
                / 2.0,
            false,
        )),
    }
}

/// The same number for the sidebar, where a length may climb the metric ladder but an
/// area stays in the image's own unit.
fn measure(a: &Ann, e: [f32; 3], unit: &str) -> String {
    match size_of(a, e) {
        None => String::new(),
        Some((v, true)) => {
            let (v, u) = rescale(v, unit);
            format!("{} {u}", fmt(v))
        }
        Some((v, false)) => format!("{} {unit}²", fmt(v)),
    }
}

/// Marks the 4-connected component of `s` in `hit` into `out`. 4-connected, not 8:
/// with 8 the fill leaks through a diagonal touch, and the crack trace below assumes
/// a component whose boundary is a single loop.
fn fill_from(hit: &[bool], w: usize, h: usize, s: usize, out: &mut [bool]) {
    let mut stack = vec![s];
    out[s] = true;
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        let mut step = |j: usize, stack: &mut Vec<usize>| {
            if hit[j] && !out[j] {
                out[j] = true;
                stack.push(j);
            }
        };
        if x > 0 {
            step(i - 1, &mut stack);
        }
        if x + 1 < w {
            step(i + 1, &mut stack);
        }
        if y > 0 {
            step(i - w, &mut stack);
        }
        if y + 1 < h {
            step(i + w, &mut stack);
        }
    }
}

/// Traces one component's outline as a closed loop of pixel *corners*.
///
/// It walks the cracks between filled and empty pixels rather than the filled pixels
/// themselves: a crack walk is exact on a one-pixel-wide arm, where a centre trace
/// doubles back over itself, and it lands the outline on the pixel edge you can see
/// rather than half a pixel inside it. `start` must be the component's first pixel in
/// raster order, so the pixel above it is empty and the walk can set off rightwards
/// with the region on its right — the invariant every turn below preserves.
fn trace(mask: &[bool], w: usize, h: usize, start: usize) -> Vec<egui::Pos2> {
    let at = |x: i64, y: i64| {
        x >= 0
            && y >= 0
            && (x as usize) < w
            && (y as usize) < h
            && mask[y as usize * w + x as usize]
    };
    let (mut cx, mut cy) = ((start % w) as i64, (start / w) as i64);
    let (mut dx, mut dy) = (1i64, 0i64);
    let (sx, sy) = (cx, cy);
    let mut out = Vec::new();
    // every crack is walked at most once in each direction, plus a turn per corner
    for _ in 0..8 * w * h + 8 {
        // the two pixels either side of the edge about to be walked, as the midpoint
        // of that edge stepped half a pixel left and right of the direction of travel
        let l = at(
            (2 * cx + dx + dy).div_euclid(2),
            (2 * cy + dy - dx).div_euclid(2),
        );
        let r = at(
            (2 * cx + dx - dy).div_euclid(2),
            (2 * cy + dy + dx).div_euclid(2),
        );
        if !r || l {
            // nothing to hug on the right: turn right. Filled on both sides: the
            // boundary swings left.
            let (nx, ny) = if !r { (-dy, dx) } else { (dy, -dx) };
            // A corner where the component touches itself only diagonally is walked
            // **twice**, and two visits at the same point pinch the ring. A pinched
            // ring has no ear anywhere, so `ear_clip` gives up on the first pass and
            // the fill comes out as a couple of giant triangles across the whole
            // shape — the outline looks perfect and the fill is nonsense. Nudge each
            // visit a quarter pixel into the pixel it is hugging and the two separate.
            let (p00, p10) = (at(cx - 1, cy - 1), at(cx, cy - 1));
            let (p01, p11) = (at(cx - 1, cy), at(cx, cy));
            let pinch = (p00 && p11 && !p10 && !p01) || (p10 && p01 && !p00 && !p11);
            // the pixel the outgoing edge hugs on its right
            let (hx, hy) = (
                (2 * cx + nx - ny).div_euclid(2),
                (2 * cy + ny + nx).div_euclid(2),
            );
            let k = if pinch { 0.5 } else { 0.0 };
            out.push(egui::pos2(
                cx as f32 + k * (hx as f32 + 0.5 - cx as f32),
                cy as f32 + k * (hy as f32 + 0.5 - cy as f32),
            ));
            (dx, dy) = (nx, ny);
        } else {
            (cx, cy) = (cx + dx, cy + dy);
        }
        if (cx, cy, dx, dy) == (sx, sy, 1, 0) {
            break;
        }
    }
    out
}

/// The two-way mapping between a vertex and the screen for one slice viewport, from
/// the plane mapping `slice` computed. Both halves of the annotations layer need it, and a
/// vertex that maps one way in `ann_input` and another in `ann_draw` is an annotation that
/// does not sit where it was drawn.
fn plane_map(
    rect: egui::Rect,
    axis: usize,
    off: [f32; 2],
    scale: [f32; 2],
    cz: f32,
) -> (
    impl Fn(&[f32; 3]) -> egui::Pos2,
    impl Fn(egui::Pos2) -> [f32; 3],
) {
    let (ha, va) = in_plane(axis);
    let (rw, rh) = (rect.width(), rect.height());
    (
        move |q: &[f32; 3]| {
            egui::pos2(
                rect.left() + (q[ha] - off[0]) / scale[0] * rw,
                rect.top() + (q[va] - off[1]) / scale[1] * rh,
            )
        },
        move |p: egui::Pos2| {
            let mut q = [0.0f32; 3];
            q[axis] = cz;
            q[ha] = off[0] + (p.x - rect.left()) / rw * scale[0];
            q[va] = off[1] + (p.y - rect.top()) / rh * scale[1];
            q
        },
    )
}

impl Doc {
    /// What the live tool does next, shown under the palette — the half of "the tool
    /// stays live" that keeps it from being a trap. It is *not* painted on the canvas:
    /// bottom-left is where the scale bar sits, and the two overlapped.
    /// `TOOLS[0]` carries the select hint under `None`, so this answers for no tool too.
    fn hint(&self) -> &'static str {
        TOOLS.iter().find(|t| t.0 == self.tool).map_or("", |t| t.2)
    }

    /// An undo point, taken *before* whatever is about to change the annotations. Snapshots,
    /// not diffs — a document is tens of annotations, so the clone is not worth avoiding.
    fn undo_point(&mut self) {
        self.undo.add_undo(&self.anns);
    }

    /// Steps back to the previous snapshot. `Undoer` hands out a borrow of its own
    /// deque, so it has to be cloned before it can be assigned back.
    fn undo(&mut self) {
        if let Some(prev) = self.undo.undo(&self.anns) {
            self.anns = prev.clone();
            (self.sel, self.draw, self.menu) = (None, None, None);
        }
    }

    /// Ends the annotation being drawn a vertex at a time, dropping it if it never got
    /// enough vertices to be one.
    fn finish(&mut self) {
        let Some(i) = self.draw.take() else { return };
        // `double_clicked` implies `clicked`, and the double-click arm runs instead of
        // the one that pushes, so the finishing click never leaves a vertex behind
        let need = if self.anns[i].kind == Kind::Polygon {
            3
        } else {
            2
        };
        if self.anns[i].v.len() < need {
            self.anns.remove(i);
            self.sel = None;
        }
    }

    /// Closes a freehand stroke into a polygon, or opens a polygon back into a path.
    /// Drawing, hit testing, the size column and the export all key off `kind` alone,
    /// so flipping it is the whole change.
    fn close_ann(&mut self, i: usize) {
        let Some(a) = self.anns.get(i) else { return };
        let kind = match a.kind {
            Kind::Path | Kind::Pencil if a.v.len() >= 3 => Kind::Polygon,
            Kind::Polygon => Kind::Path,
            _ => return,
        };
        self.undo_point();
        self.anns[i].kind = kind;
    }

    /// The magic wand: flood the plane on screen out from `seed` and hand back what it
    /// filled, as closed outlines in normalised (z, y, x) — polygons, so nothing
    /// downstream has to learn a new shape.
    ///
    /// It floods a volume already in memory, so a click costs no network — and it
    /// prefers `detail` wherever that reaches, exactly as the shader's `fetch()` does
    /// and for the same reason. `detail` is the finest level that fits the region in
    /// view, so zooming in genuinely sharpens what the wand traces; `base` is the
    /// coarse overview, in 2D only the z slab in view, and tracing *that* while zoomed
    /// in would hand back an outline blockier than the pixels on screen. The fallback
    /// is the same one too: a seed the detail box does not cover still fills against
    /// the overview.
    ///
    /// `tol` is in quantised intensity units, the same byte the probe reads back —
    /// both volumes are quantised against the locked `Doc::norm`, so the number means
    /// the same thing whichever one answers. It is also why a label image needs no
    /// special case: its byte *is* the id, so tolerance 0 fills exactly one cell.
    fn wand(
        &self,
        seed: [f32; 3],
        axis: usize,
        tol: u8,
        global: bool,
        off: [f32; 2],
        scale: [f32; 2],
    ) -> Vec<Vec<[f32; 3]>> {
        // Which volume answers is whose box holds the seed, never whether the fill came
        // back empty. Emptiness has other causes — an outline thinned away to a line, a
        // seed off the visible patch — and reading it as "not in this box" quietly
        // promoted the overview, so a zoomed-in click came back as a blocky region from
        // the coarsest level: the very thing reading `detail` is here to prevent.
        [self.detail.as_ref(), self.base.as_ref()]
            .into_iter()
            .flatten()
            .find(|v| self.holds(v, seed))
            .map(|v| self.wand_in(v, seed, axis, tol, global, off, scale))
            .unwrap_or_default()
    }

    /// Does this volume's box hold the point? Normalised (z, y, x) in, ROI order
    /// inside — the same containment `Doc::probe` reads with.
    fn holds(&self, v: &Volume, n: [f32; 3]) -> bool {
        self.img.as_ref().is_some_and(|img| {
            let l = img.dims(v.roi.level);
            (0..3).all(|a| {
                let g = (n[2 - a] * l[a] as f32) as i64;
                let o = v.roi.origin[a] as i64;
                g >= o && g < o + v.roi.size[a] as i64
            })
        })
    }

    /// One volume's worth of `wand`. Everything here is in that volume's own level and
    /// z stride, which is why it is a parameter rather than a field read.
    #[allow(clippy::too_many_arguments)]
    fn wand_in(
        &self,
        v: &Volume,
        seed: [f32; 3],
        axis: usize,
        tol: u8,
        global: bool,
        off: [f32; 2],
        scale: [f32; 2],
    ) -> Vec<Vec<[f32; 3]>> {
        let Some(img) = self.img.as_ref() else {
            return vec![];
        };
        // whichever channel is on is the one being looked at, and alt-click already
        // solos one — so the existing gesture is how the wand is aimed
        let ch = img
            .channels
            .iter()
            .position(|c| c.on)
            // the texture slot that stored channel sits in
            .and_then(|c| v.roi.ch.ids().position(|x| x == c))
            .unwrap_or(0)
            .min(v.nc.saturating_sub(1));
        // ROI axis order, which `dims` shares, is (x, y, z); view order is its reverse
        let lvl = img.dims(v.roi.level);
        let (ha, va) = in_plane(axis);
        let (u, wx, f) = (2 - ha, 2 - va, 2 - axis);
        // a ROI axis' local extent and stride: only z is ever sampled sparsely
        let stride = |a: usize| if a == 2 { v.roi.zstep } else { 1 };
        let extent = |a: usize| if a == 2 { v.roi.nz() } else { v.roi.size[a] };
        // normalised -> local sample index on ROI axis `a`, or None outside the box
        let local = |a: usize, n: f32| -> Option<usize> {
            let g = (n * lvl[a] as f32) as i64;
            let o = v.roi.origin[a] as i64;
            (g >= o && g < o + v.roi.size[a] as i64)
                .then(|| ((g - o) as usize / stride(a)).min(extent(a).saturating_sub(1)))
        };
        let Some(plane) = local(f, seed[axis]) else {
            return vec![];
        };

        // The fill is clamped to what the viewport shows. A region you cannot see is
        // not one you meant to select, and it bounds the work to pixels-on-screen —
        // this runs every frame of the drag that sets the tolerance.
        //
        // ponytail: clamped to the visible box. Lift it to the whole plane only if a
        // wand ever has to reach off-screen.
        let span = |a: usize, lo: f32, hi: f32| {
            let n = extent(a);
            let p = |x: f32| {
                let g = (x * lvl[a] as f32) as i64 - v.roi.origin[a] as i64;
                (g.max(0) as usize / stride(a)).min(n)
            };
            (p(lo.min(hi)), p(lo.max(hi)).max(p(lo.min(hi)) + 1).min(n))
        };
        let (u0, u1) = span(u, off[0], off[0] + scale[0]);
        let (w0, w1) = span(wx, off[1], off[1] + scale[1]);
        let (bw, bh) = (u1.saturating_sub(u0), w1.saturating_sub(w0));
        let (Some(su), Some(sw)) = (local(u, seed[ha]), local(wx, seed[va])) else {
            return vec![];
        };
        if bw == 0 || bh == 0 || su < u0 || su >= u1 || sw < w0 || sw >= w1 {
            return vec![];
        }

        // lift the visible patch out of the volume once: the fill and the trace then
        // index a plain w*h grid instead of unpacking the interleaved layout per probe
        let (sx, sy) = (v.roi.size[0], v.roi.size[1]);
        let mut px = vec![0u8; bw * bh];
        let mut c = [0usize; 3];
        c[f] = plane;
        for j in 0..bh {
            c[wx] = w0 + j;
            for i in 0..bw {
                c[u] = u0 + i;
                let k = (c[2] * v.nc + ch) * sx * sy + c[1] * sx + c[0];
                px[j * bw + i] = v.data.get(k).copied().unwrap_or(0);
            }
        }

        let val = px[(sw - w0) * bw + (su - u0)] as i32;
        let hit: Vec<bool> = px
            .iter()
            .map(|&b| (b as i32 - val).abs() <= tol as i32)
            .collect();
        let si = (sw - w0) * bw + (su - u0);

        // contiguous is the component under the cursor; global is every component that
        // matches, which is what makes one click able to take all the nuclei in view
        let mut seen = vec![false; hit.len()];
        let mut out = Vec::new();
        let starts: Vec<usize> = if global {
            (0..hit.len()).filter(|&i| hit[i]).collect()
        } else {
            vec![si]
        };
        // The outline is thinned in the image's own units, the same tolerance the
        // pencil uses, so a traced staircase does not export a row per pixel. `smooth`
        // is a *physical* length, so what it divides by is the physical size of one step
        // of this grid — the level's voxel, times the z stride where the grid is strided.
        // Dividing by the level's downsample factor instead left µm pretending to be
        // grid units, a voxel size out.
        let per_grid = (img.voxel(v.roi.level)[2 - u] * stride(u) as f32).max(1e-6);
        let (eps, sig) = (self.smooth / per_grid, self.wand_smooth / per_grid);
        for s in starts {
            // ponytail: 64 regions a click, each with its own mask. Plenty for a field
            // of cells; label the components in one pass if that ever stops being true.
            if !hit[s] || seen[s] || out.len() >= 64 {
                continue;
            }
            let mut comp = vec![false; hit.len()];
            fill_from(&hit, bw, bh, s, &mut comp);
            for (a, b) in seen.iter_mut().zip(&comp) {
                *a |= *b;
            }
            let Some(top) = comp.iter().position(|&b| b) else {
                continue;
            };
            // blur the raw staircase and thin what comes back: `thin` then sees a
            // smooth curve, and `ear_clip` still gets a short ring
            let ring = thin(blur_ring(&trace(&comp, bw, bh, top), sig), eps);
            out.push(
                ring.iter()
                    .map(|q| {
                        // grid corner -> local sample -> level index -> normalised
                        let mut n = seed;
                        let g = |a: usize, lo: usize, x: f32| {
                            (v.roi.origin[a] as f32 + (lo as f32 + x) * stride(a) as f32)
                                / lvl[a].max(1) as f32
                        };
                        n[ha] = g(u, u0, q.x);
                        n[va] = g(wx, w0, q.y);
                        n
                    })
                    .collect(),
            );
        }
        out
    }

    /// Replaces everything from `n` on with what the wand finds now. The live preview
    /// during a drag and the click that commits it are the same call, so what you let
    /// go of is exactly what you were shown.
    #[allow(clippy::too_many_arguments)]
    fn apply_wand(
        &mut self,
        n: usize,
        seed: [f32; 3],
        axis: usize,
        tol: u8,
        global: bool,
        off: [f32; 2],
        scale: [f32; 2],
    ) {
        self.anns.truncate(n);
        for v in self.wand(seed, axis, tol, global, off, scale) {
            let m = self.anns.len();
            self.anns.push(Ann::new(Kind::Polygon, v, axis, self.t, m));
        }
        self.sel = (self.anns.len() > n).then(|| self.anns.len() - 1);
    }

    /// Annotation input for one slice viewport. `off`/`scale` are the plane mapping
    /// `slice` computed; everything here is in normalised view coords (z, y, x).
    /// Returns true if the annotations took the click, so the crosshair leaves it alone.
    fn ann_input(
        &mut self,
        resp: &egui::Response,
        rect: egui::Rect,
        axis: usize,
        off: [f32; 2],
        scale: [f32; 2],
    ) -> bool {
        let (ha, va) = in_plane(axis);
        let (rw, rh) = (rect.width(), rect.height());
        let (cz, t, dims) = (self.cross[axis], self.t, self.dims().unwrap_or([1; 3]));
        let (sp, un) = plane_map(rect, axis, off, scale, cz);
        let on = |a: &Ann| on_plane(a, axis, t, cz, dims);

        // Editing is a 2D business. Ortho's panels would let you draw on three planes
        // at once through one crosshair, and the volume view has no plane at all — so
        // outside 2D annotations are shown and nothing more. **Clicking one is the
        // exception**: it is how you ask for the mode where it can be edited, and it
        // lands on its plane and timepoint on the way, like the menu's "Go to".
        if self.mode != Mode::Two {
            // A *click*, never a drag: a drag out here is still Ortho's to pan and to
            // move the crosshair with. And what is pickable is what is drawn, ghosts
            // on nearby planes included — clicking something you can see and having
            // nothing happen is the worse answer, and the jump puts you on its plane.
            let seen = |a: &Ann| plane_dist(a, axis, t, cz, dims).is_some_and(|d| d < 0.5 + FADE);
            let hit = resp
                .clicked()
                .then(|| resp.interact_pointer_pos())
                .flatten()
                .and_then(|p| pick(&self.anns, p, &sp, &seen));
            if let Some((i, _)) = hit {
                self.sel = Some(i);
                (self.cross, self.t) = (self.anns[i].v[0], self.anns[i].t);
                self.want_2d = true;
                return true;
            }
            return false;
        }

        // What the cursor is over, every frame — the table reads this too, so hovering
        // an annotation lights its row. Cleared once a frame in `update`, never here: the
        // other two Ortho panels would wipe what this one found.
        if let Some(h) = resp.hover_pos() {
            // The pane paints before the canvas does, so a value written here lands
            // there one frame later — ask for that frame, or the highlight only ever
            // appears while the mouse keeps moving.
            let now = pick(&self.anns, h, &sp, &on);
            if now != self.hover {
                self.hover = now;
                resp.ctx.request_repaint();
            }
            let icon = match (self.drag, self.tool, self.hover) {
                (d, _, _) if d.on_ann() => Some(egui::CursorIcon::Grabbing),
                (_, Some(_), _) => Some(egui::CursorIcon::Crosshair),
                (_, None, Some((_, Some(_)))) => Some(egui::CursorIcon::ResizeNwSe),
                (_, None, Some((_, None))) => Some(egui::CursorIcon::Grab),
                _ => None,
            };
            if let Some(c) = icon {
                resp.ctx.set_cursor_icon(c);
            }
        }
        // the menu outlives the hover that opened it, so remember what it is about
        if resp.secondary_clicked() {
            self.menu = self.hover.map(|(i, _)| i);
        }
        self.ann_menu(resp);

        let Some(p) = resp.interact_pointer_pos() else {
            if resp.drag_stopped() {
                self.drag = Drag::None;
            }
            return false;
        };

        if resp.drag_started() {
            match self.tool {
                // the stroke starts at the pen and collects points until you let go
                Some(Kind::Pencil) => {
                    self.undo_point();
                    let n = self.anns.len();
                    self.anns
                        .push(Ann::new(Kind::Pencil, vec![un(p)], axis, t, n));
                    self.sel = Some(n);
                    self.drag = Drag::Pencil(n);
                }
                // the press picks the seed; the drag away from it is the tolerance
                Some(Kind::Wand) => {
                    self.undo_point();
                    self.anchor = un(p);
                    self.drag = Drag::Wand(self.anns.len());
                }
                // a two-corner shape is born the size of nothing and grows with the drag
                Some(k) if !k.freehand() && k != Kind::Point => {
                    let q = un(p);
                    self.undo_point();
                    let n = self.anns.len();
                    self.anns.push(Ann::new(k, vec![q, q], axis, t, n));
                    self.sel = Some(n);
                    self.drag = Drag::Ann(n, Some(1));
                    self.anchor = q;
                }
                None => {
                    if let Some((i, v)) = pick(&self.anns, p, &sp, &on) {
                        self.undo_point();
                        self.sel = Some(i);
                        self.drag = Drag::Ann(i, v);
                    }
                }
                _ => {}
            }
        }
        if let (Drag::Pencil(i), true) = (self.drag, resp.dragged()) {
            // one sample every couple of pixels: the hand does not need more, and each
            // one is a row in the exported table
            if let Some(a) = self.anns.get_mut(i) {
                if a.v.last().is_none_or(|l| (sp(l) - p).length() >= 2.0) {
                    a.v.push(un(p));
                }
            }
        }
        if let (Drag::Wand(n), true) = (self.drag, resp.dragged()) {
            // how far the cursor has been pulled off the seed, in quantised intensity
            // units: ~200 px of drag opens the tolerance to the whole range
            let seed = self.anchor;
            let tol = ((sp(&seed) - p).length() * 1.25).min(255.0) as u8;
            let global = resp.ctx.input(|i| i.modifiers.shift);
            self.apply_wand(n, seed, axis, tol, global, off, scale);
        }
        if let (Drag::Ann(i, v), true) = (self.drag, resp.dragged()) {
            let q = un(p);
            let d = resp.drag_delta();
            let mods = resp.ctx.input(|i| i.modifiers);
            let anchor = self.anchor;
            if let Some(a) = self.anns.get_mut(i) {
                match v {
                    Some(k) => {
                        if let Some(x) = a.v.get_mut(k) {
                            x[ha] = q[ha];
                            x[va] = q[va];
                        }
                        // shift squares it off, alt grows it about where the drag began
                        if a.v.len() == 2 && k == 1 {
                            // square in *pixels*: the mapping is linear per axis, so
                            // the longer side measured on screen is the side to copy
                            if mods.shift {
                                let (dh, dv) = (a.v[1][ha] - a.v[0][ha], a.v[1][va] - a.v[0][va]);
                                let (fh, fv) = (rw / scale[0], rh / scale[1]);
                                let m = (dh * fh).abs().max((dv * fv).abs());
                                a.v[1][ha] = a.v[0][ha] + m / fh * dh.signum();
                                a.v[1][va] = a.v[0][va] + m / fv * dv.signum();
                            }
                            if mods.alt {
                                a.v[0][ha] = 2.0 * anchor[ha] - a.v[1][ha];
                                a.v[0][va] = 2.0 * anchor[va] - a.v[1][va];
                            }
                        }
                    }
                    None => {
                        for x in &mut a.v {
                            x[ha] += d.x / rw * scale[0];
                            x[va] += d.y / rh * scale[1];
                        }
                    }
                }
            }
        }
        if resp.drag_stopped() {
            if let Drag::Pencil(i) = self.drag {
                // the tolerance is in the image's own units and the stroke is in
                // screen pixels, so it converts through this viewport's zoom
                let smooth = self.smooth
                    * self
                        .img
                        .as_ref()
                        .map(|im| rw / scale[0] / im.extent(0)[2 - ha].max(1e-6))
                        .unwrap_or(1.0);
                match self.anns.get_mut(i) {
                    // a click with the pencil is not a stroke
                    Some(a) if a.v.len() < 2 => {
                        self.anns.remove(i);
                        self.sel = None;
                    }
                    // thin the samples out, then round off what is left. At zero
                    // tolerance the samples are already the answer.
                    Some(a) if smooth > 0.0 => {
                        let px: Vec<egui::Pos2> = a.v.iter().map(&sp).collect();
                        a.v = chaikin(&simplify(&px, smooth))
                            .iter()
                            .map(|&q| un(q))
                            .collect();
                    }
                    _ => {}
                }
            }
            // a tool click that never moved leaves a zero-size shape behind
            if let Drag::Ann(i, _) = self.drag {
                if self
                    .anns
                    .get(i)
                    .is_some_and(|a| a.v.len() == 2 && (sp(&a.v[0]) - sp(&a.v[1])).length() < 3.0)
                {
                    self.anns.remove(i);
                    self.sel = None;
                }
            }
            self.drag = Drag::None;
        }

        let Some(k) = self.tool else {
            // select: a plain click picks an annotation, and picks nothing off an empty spot.
            // Without this only a drag could select, which is not where a hand goes.
            if resp.clicked() {
                self.sel = pick(&self.anns, p, &sp, &on).map(|(i, _)| i);
                return self.sel.is_some();
            }
            return false;
        };
        if resp.double_clicked() {
            self.finish();
        } else if resp.clicked() {
            let q = un(p);
            match self.draw {
                Some(i) => self.anns[i].v.push(q),
                None if k == Kind::Wand => {
                    // a click that never moved is the wand at zero tolerance
                    self.undo_point();
                    let global = resp.ctx.input(|i| i.modifiers.shift);
                    self.apply_wand(self.anns.len(), q, axis, 0, global, off, scale);
                }
                None => {
                    if k == Kind::Point || k.freehand() {
                        self.undo_point();
                        let n = self.anns.len();
                        self.anns.push(Ann::new(k, vec![q], axis, t, n));
                        self.sel = Some(n);
                        self.draw = k.freehand().then_some(n);
                    }
                }
            }
        }
        false
    }

    /// Right-click on the canvas: what to do with the annotation that was under the cursor,
    /// or with all of them when there was none.
    fn ann_menu(&mut self, resp: &egui::Response) {
        let who = self.menu.filter(|&i| i < self.anns.len());
        resp.context_menu(|ui| {
            ui.set_max_width(190.0);
            let Some(i) = who else {
                if ui
                    .button(iconed(ico::TRASH, RED, "Clear all annotations"))
                    .clicked()
                {
                    self.undo_point();
                    self.anns.clear();
                    (self.sel, self.draw) = (None, None);
                    ui.close();
                }
                return;
            };
            // colour and label belong to the table row; the menu is the three things
            // only it offers
            ui.label(RichText::new(self.anns[i].kind.name()).strong());
            if ui.button(iconed(ico::CROSSHAIR, ACCENT, "Go to")).clicked() {
                self.sel = Some(i);
                (self.cross, self.t) = (self.anns[i].v[0], self.anns[i].t);
                ui.close();
            }
            // a stroke closes by becoming a polygon, and opens back into a path
            let shut = match self.anns[i].kind {
                Kind::Path | Kind::Pencil if self.anns[i].v.len() >= 3 => Some("Close"),
                Kind::Polygon => Some("Open"),
                _ => None,
            };
            if let Some(txt) = shut {
                if ui.button(iconed(ico::POLYGON, ACCENT, txt)).clicked() {
                    self.close_ann(i);
                    ui.close();
                }
            }
            if ui.button(iconed(ico::COPY, ACCENT, "Duplicate")).clicked() {
                self.undo_point();
                let mut c = self.anns[i].clone();
                // offset it a little, or it hides exactly under the original
                for v in &mut c.v {
                    let (ha, va) = in_plane(c.axis);
                    v[ha] += 0.01;
                    v[va] += 0.01;
                }
                self.anns.push(c);
                self.sel = Some(self.anns.len() - 1);
                ui.close();
            }
            if ui.button(iconed(ico::TRASH, RED, "Delete")).clicked() {
                self.undo_point();
                self.anns.remove(i);
                (self.sel, self.draw, self.menu) = (None, None, None);
                ui.close();
            }
        });
    }

    /// Paints the annotations of one slice viewport, fill first and outline over it, plus
    /// square handles on the selected one. Annotations on nearby planes are drawn faded.
    fn ann_draw(
        &self,
        ui: &egui::Ui,
        rect: egui::Rect,
        axis: usize,
        off: [f32; 2],
        scale: [f32; 2],
        hover: Option<egui::Pos2>,
    ) {
        let (cz, t, dims) = (self.cross[axis], self.t, self.dims().unwrap_or([1; 3]));
        let (sp, _) = plane_map(rect, axis, off, scale, cz);
        let paint = ui.painter().with_clip_rect(rect);
        for (i, a) in self.anns.iter().enumerate() {
            let Some(d) = plane_dist(a, axis, t, cz, dims).filter(|d| *d < 0.5 + FADE) else {
                continue;
            };
            // on the slice, or a ghost of one nearby: `Color32` is premultiplied, so
            // fading is `gamma_multiply`, never a new alpha
            let here = d < 0.5;
            let fade = if here { 1.0 } else { 1.0 - (d - 0.5) / FADE };
            let (sel, hot) = (
                here && self.sel == Some(i),
                here && self.hover.is_some_and(|(h, _)| h == i),
            );
            let fill = a.col.gamma_multiply(fade);
            let mut line = a.col.to_opaque();
            if hot {
                line = line.lerp_to_gamma(Color32::WHITE, 0.4);
            }
            let line = line.gamma_multiply(fade);
            let mut p: Vec<egui::Pos2> = a.v.iter().map(&sp).collect();
            // the vertex the cursor would place next, so a polygon shows where it is going
            if self.draw == Some(i) {
                if let Some(h) = hover {
                    p.push(h);
                }
            }
            let w: f32 = if sel {
                2.5
            } else if hot {
                2.0
            } else {
                1.5
            };
            let stroke = egui::Stroke::new(w, line);
            match a.kind {
                Kind::Point => {
                    paint.circle(p[0], 5.0, fill, stroke);
                }
                Kind::Line => {
                    paint.line_segment([p[0], p[p.len() - 1]], stroke);
                }
                Kind::Path | Kind::Pencil => {
                    paint.add(egui::Shape::line(p.clone(), stroke));
                }
                Kind::Rect => {
                    paint.rect(bbox(&p), 0.0, fill, stroke, egui::StrokeKind::Inside);
                }
                Kind::Ellipse => {
                    let r = bbox(&p);
                    paint.add(egui::Shape::ellipse_filled(
                        r.center(),
                        r.size() / 2.0,
                        fill,
                    ));
                    paint.add(egui::Shape::ellipse_stroke(
                        r.center(),
                        r.size() / 2.0,
                        stroke,
                    ));
                }
                Kind::Polygon | Kind::Wand => {
                    let mut mesh = egui::Mesh::default();
                    for &v in &p {
                        mesh.colored_vertex(v, fill);
                    }
                    for [x, y, z] in ear_clip(&p) {
                        mesh.add_triangle(x, y, z);
                    }
                    paint.add(egui::Shape::mesh(mesh));
                    paint.add(egui::Shape::closed_line(p.clone(), stroke));
                }
            }
            if sel || hot {
                let vtx = self
                    .hover
                    .and_then(|(h, v)| (h == i).then_some(v))
                    .flatten();
                for (k, &v) in p.iter().enumerate() {
                    let s = if vtx == Some(k) { 9.0 } else { 6.0 };
                    paint.rect_filled(egui::Rect::from_center_size(v, Vec2::splat(s)), 0.0, line);
                }
            }
            if !a.text.is_empty() && here {
                paint.text(
                    p[0] + Vec2::new(8.0, -8.0),
                    egui::Align2::LEFT_BOTTOM,
                    &a.text,
                    egui::FontId::proportional(12.0),
                    line,
                );
            }
        }
    }
}

/// Annotations as a dataframe: one row per vertex, with both the level-0 pixel index and
/// the physical position of every dimension. `pd.DataFrame(json.loads(text))`, and
/// `groupby("id")` gets an annotation back:
///
/// ```python
/// df = pd.DataFrame(json.loads(text))
/// g = df[df.shape_type != "point"].groupby("id", sort=False)
/// viewer.add_shapes([d[list("tzyx")].values for _, d in g],
///                   shape_type=[d.shape_type.iloc[0] for _, d in g])
/// viewer.add_points(df[df.shape_type == "point"][list("tzyx")].values)
/// ```
///
/// `vox` is the level-0 voxel size in (z, y, x), in `unit`s. A store that declares no
/// physical unit gets nulls in the micron columns rather than a made-up number.
fn export(anns: &[Ann], dims: [usize; 3], vox: [f32; 3], unit: &str) -> String {
    let um = um_per(unit);
    // `Image::extent`, from the two things already here
    let e = [
        dims[0] as f32 * vox[2],
        dims[1] as f32 * vox[1],
        dims[2] as f32 * vox[0],
    ];
    let mut rows = vec![];
    for (id, a) in anns.iter().enumerate() {
        // one size per annotation, repeated on its rows: a length in µm, an area in µm²,
        // and an area is two factors of the conversion, not one
        let (size, size_unit) = match size_of(a, e) {
            None => (serde_json::Value::Null, serde_json::Value::Null),
            Some((v, len)) => {
                let (v, u) = match um {
                    Some(f) if len => (v * f, "µm".to_string()),
                    Some(f) => (v * f * f, "µm²".to_string()),
                    None if len => (v, unit.to_string()),
                    None => (v, format!("{unit}²")),
                };
                (serde_json::json!(v), serde_json::json!(u))
            }
        };
        for (n, q) in a.v.iter().enumerate() {
            // napari puts pixel *centres* on integers, so a normalised coordinate
            // loses the half. The plane axis is snapped to its slice — an annotation has to
            // land on one to be drawn, and coming back half a voxel out would take it
            // off its own plane.
            let px = |view: usize, len: usize| {
                let v = (q[view] * len as f32 - 0.5) as f64;
                if view == a.axis {
                    v.round()
                } else {
                    v
                }
            };
            let (z, y, x) = (px(0, dims[2]), px(1, dims[1]), px(2, dims[0]));
            let phys = |v: f64, view: usize| um.map(|f| v * vox[view] as f64 * f);
            rows.push(serde_json::json!({
                "id": id,
                "shape_type": a.kind.name(),
                "vertex": n,
                "axis": a.axis,
                "label": a.text,
                "color": a.col.to_hex(),
                "t": a.t,
                "z": z, "y": y, "x": x,
                "z_um": phys(z, 0), "y_um": phys(y, 1), "x_um": phys(x, 2),
                "size": size, "size_unit": size_unit,
            }));
        }
    }
    serde_json::Value::Array(rows).to_string()
}

/// Microns per `unit`, if it is a metric length at all. A store with no declared unit
/// measures in pixels, and there is no honest micron to give for those.
pub(crate) fn um_per(unit: &str) -> Option<f64> {
    LADDER
        .iter()
        .find(|(n, _)| *n == unit)
        .map(|(_, f)| f / 1e-6)
}

/// The inverse of `export`: consecutive rows sharing an `id` are one annotation. Returns how
/// many were read, so a paste that is not an annotation table can fall through to the
/// URL branch. The micron columns are output only — the pixel index is the coordinate.
fn import(anns: &mut Vec<Ann>, j: &serde_json::Value, dims: [usize; 3]) -> usize {
    let n0 = anns.len();
    let Some(rows) = j.as_array() else { return 0 };
    // the id of the last row and the annotation it landed in, so the next row can join it
    let mut prev: Option<(u64, usize)> = None;
    for r in rows {
        let Some(o) = r.as_object() else { continue };
        let g = |k: &str| o.get(k);
        let f = |k: &str| g(k)?.as_f64();
        let u = |k: &str, d: u64| g(k).and_then(|v| v.as_u64()).unwrap_or(d);
        // (t, z, y, x) in level-0 pixels, centres on integers; dims is (x, y, z)
        let (Some(z), Some(y), Some(x)) = (f("z"), f("y"), f("x")) else {
            continue;
        };
        let v = [
            (z as f32 + 0.5) / dims[2] as f32,
            (y as f32 + 0.5) / dims[1] as f32,
            (x as f32 + 0.5) / dims[0] as f32,
        ];
        // rows sharing an id are the vertices of one annotation; a row with no id is its own
        let id = g("id").and_then(|v| v.as_u64());
        if let (Some(id), Some((p, at))) = (id, prev) {
            if id == p {
                anns[at].v.push(v);
                continue;
            }
        }
        anns.push(Ann {
            kind: g("shape_type")
                .and_then(|v| v.as_str())
                .and_then(Kind::from_name)
                .unwrap_or(Kind::Point),
            v: vec![v],
            axis: (u("axis", 0) as usize).min(2),
            t: u("t", 0) as usize,
            text: g("label")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            col: g("color")
                .and_then(|v| v.as_str())
                .and_then(|s| Color32::from_hex(s).ok())
                .unwrap_or(Color32::from_rgba_unmultiplied(255, 255, 255, 60)),
        });
        prev = id.map(|id| (id, anns.len() - 1));
    }
    anns.len() - n0
}

/// The annotation under a screen point: the nearest vertex within 10 px wins, then the
/// topmost body containing it. `sp` maps a vertex to the screen, `on` says which
/// annotations this viewport is showing.
fn pick(
    anns: &[Ann],
    q: egui::Pos2,
    sp: &impl Fn(&[f32; 3]) -> egui::Pos2,
    on: &impl Fn(&Ann) -> bool,
) -> Option<(usize, Option<usize>)> {
    let mut best: Option<(f32, usize, usize)> = None;
    for (i, a) in anns.iter().enumerate().filter(|(_, a)| on(a)) {
        for (k, v) in a.v.iter().enumerate() {
            let d = (sp(v) - q).length();
            if d < 10.0 && best.is_none_or(|(b, _, _)| d < b) {
                best = Some((d, i, k));
            }
        }
    }
    if let Some((_, i, k)) = best {
        return Some((i, Some(k)));
    }
    anns.iter()
        .enumerate()
        .rev()
        .find(|(_, a)| on(a) && body(a.kind, &a.v.iter().map(sp).collect::<Vec<_>>(), q))
        .map(|(i, _)| (i, None))
}

/// Planes either side of the slice on screen where an annotation is still drawn, faded.
/// An annotation you cannot see is one you forget you made — but it must not become clutter
/// on a 2000-plane stack either.
// ponytail: fixed depth. Make it a setting only if someone asks for one.
const FADE: f32 = 4.0;

/// How far this annotation is from the slice on screen, **in level-0 planes**, or `None` if
/// it belongs to another plane axis or another timepoint. `dims` is (x, y, z) and view
/// order is its reverse — get the `2 - axis` wrong and annotations either all show or none do.
fn plane_dist(a: &Ann, axis: usize, t: usize, cross: f32, dims: [usize; 3]) -> Option<f32> {
    (a.axis == axis && a.t == t)
        .then(|| (a.v[0][axis] - cross).abs() * dims[2 - axis].max(1) as f32)
}

/// A kind's palette glyph, so the table reads in the same alphabet as the tools.
fn glyph(k: Kind) -> &'static str {
    TOOLS.iter().find(|t| t.0 == Some(k)).map_or("", |t| t.1)
}

/// The order the table shows its rows in. This sorts an **index vec**, never `anns`
/// itself: the export's `id` is a position in that list, so reordering it would
/// renumber every annotation the moment someone sorted by size.
fn sort_order(anns: &[Ann], sort: (u8, bool), e: [f32; 3], dims: [usize; 3]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..anns.len()).collect();
    if sort.0 == 0 {
        return order; // as drawn
    }
    order.sort_by(|&x, &y| {
        let (a, b) = (&anns[x], &anns[y]);
        let sz = |m: &Ann| size_of(m, e).map_or(-1.0, |s| s.0);
        let o = match sort.0 {
            1 => a.kind.name().cmp(b.kind.name()),
            2 => a.text.cmp(&b.text),
            3 => sz(a).total_cmp(&sz(b)),
            4 => a.t.cmp(&b.t),
            _ => plane_of(a, dims).cmp(&plane_of(b, dims)),
        };
        if sort.1 {
            o
        } else {
            o.reverse()
        }
    });
    order
}

/// The plane an annotation sits on, as a level-0 index — what the table shows and sorts on.
fn plane_of(a: &Ann, dims: [usize; 3]) -> usize {
    (a.v[0][a.axis] * dims[2 - a.axis] as f32) as usize
}

/// Is this annotation *on* the slice on screen — within half a level-0 voxel of it. Picking
/// and hit testing use this; drawing is looser by `FADE`.
fn on_plane(a: &Ann, axis: usize, t: usize, cross: f32, dims: [usize; 3]) -> bool {
    plane_dist(a, axis, t, cross, dims).is_some_and(|d| d < 0.5)
}

/// Is a screen point on the body of an annotation? A filled region counts as its inside; a
/// line or a path, which have no inside, count as within a few pixels of themselves.
fn body(kind: Kind, p: &[egui::Pos2], q: egui::Pos2) -> bool {
    match kind {
        Kind::Point => (p[0] - q).length() <= 8.0,
        Kind::Line | Kind::Path | Kind::Pencil => {
            p.windows(2).any(|w| seg_dist(q, w[0], w[1]) <= 6.0)
        }
        Kind::Rect => bbox(p).contains(q),
        Kind::Ellipse => {
            let r = bbox(p);
            let (c, h) = (r.center(), r.size() / 2.0);
            ((q.x - c.x) / h.x.abs().max(1e-3)).powi(2)
                + ((q.y - c.y) / h.y.abs().max(1e-3)).powi(2)
                <= 1.0
        }
        Kind::Polygon | Kind::Wand => inside(q, p),
    }
}

// =========================================================================
// The app: a top bar, an optional sidebar, and a tiled grid of images.
// =========================================================================

pub struct App {
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    /// Stores picked from the local-folder dialog, which resolves asynchronously.
    picked: (Sender<Store>, Receiver<Store>),
    cache: Arc<Mutex<Cache>>,
    docs: Vec<Doc>,
    active: usize,
    next_id: u64,
    gen: u64,

    url: String,
    show_side: bool,
    dev: bool,
    help: bool,
    /// The annotations pane: shown, and the table's sort column with its direction.
    ann: bool,
    ann_sort: (u8, bool),
    scalebar: bool,
    /// Pan and zoom move together for images of the same size.
    sync: bool,
    /// "store#path" of everything already open, so labels are not opened twice.
    seen: std::collections::HashSet<String>,
    mode: Mode,
    backend: String,
    max_3d: usize,
    export: ExportUi,
}

/// The Export menu's settings, kept between exports, and the one in flight.
struct ExportUi {
    cube: bool,
    crop: bool,
    level: usize,
    fmt: export::Format,
    raw: bool,
    rgb: bool,
    scalebar: bool,
    montage: bool,
    cross: bool,
    thick: usize,
    /// Burn the annotations into the RGB.
    anns: bool,
    /// Stream into a folder (File System Access API) rather than download each file.
    folder: bool,
    /// Datacube ranges, at `level` for z: half-open.
    z: [usize; 2],
    t: [usize; 2],
    /// Stored channels to write raw, and the image they were set up for: another
    /// image starts again from its visible channels.
    ch: Vec<bool>,
    doc: u64,
    run: Option<Running>,
    /// A 3D screenshot was asked for and has not arrived. The backend captures a
    /// frame or two later and reads it back asynchronously, so frames have to keep
    /// coming until it does — an idle canvas would never deliver it.
    shooting: bool,
    /// Where the screenshot callback drops its frame, tagged with the doc it was for.
    shots: Arc<Mutex<Vec<(u64, Arc<egui::ColorImage>)>>>,
}

struct Running {
    progress: Arc<AtomicU32>,
    done: Arc<AtomicU32>,
    total: usize,
    stop: Arc<AtomicBool>,
}

impl Default for ExportUi {
    fn default() -> Self {
        ExportUi {
            cube: false,
            crop: true,
            level: 0,
            fmt: export::Format::Ome,
            raw: true,
            rgb: true,
            scalebar: true,
            montage: true,
            cross: true,
            thick: 1,
            anns: true,
            folder: true,
            z: [0, 1],
            t: [0, 1],
            ch: vec![],
            doc: u64::MAX,
            run: None,
            shooting: false,
            shots: Default::default(),
        }
    }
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
        let mut fonts = egui::FontDefinitions::default();
        egui_phosphor::add_to_fonts(&mut fonts, egui_phosphor::Variant::Fill);
        cc.egui_ctx.set_fonts(fonts);
        style(&cc.egui_ctx);
        let (tx, rx) = channel();
        let picked = channel();
        #[allow(unused_mut)]
        let mut app = App {
            tx,
            rx,
            picked,
            cache: Arc::new(Mutex::new(Cache::default())),
            docs: vec![],
            active: 0,
            next_id: 0,
            gen: 0,
            url: String::new(),
            show_side: true,
            dev: false,
            help: false,
            ann: false,
            ann_sort: (0, true),
            scalebar: true,
            sync: true,
            seen: Default::default(),
            mode: Mode::Two,
            backend,
            max_3d,
            export: ExportUi::default(),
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
        // right after its host, so a 3D label pane tiles next to the data
        let at = self
            .docs
            .iter()
            .position(|d| d.id == host)
            .map_or(self.docs.len(), |i| i + 1);
        if self.active >= at {
            self.active += 1;
        }
        self.docs.insert(at, doc);
    }

    fn poll(&mut self, ctx: &egui::Context) {
        while let Ok(s) = self.picked.1.try_recv() {
            self.open(s, ctx);
        }
        while let Ok(m) = self.rx.try_recv() {
            let (Msg::Sources(id, _)
            | Msg::Image(id, _)
            | Msg::Base(id, _)
            | Msg::Detail(id, _)
            | Msg::Exported(id, _)) = &m;
            let id = *id;
            if matches!(m, Msg::Exported(..)) {
                self.export.run = None;
            }
            let Some(d) = self.docs.iter_mut().find(|d| d.id == id) else {
                continue; // the image was closed while loading
            };
            let mut labels: Vec<(Store, String, u64)> = vec![];
            match m {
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
                        Ok((v, _)) => {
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
                        Ok((v, timing)) => {
                            self.gen += 1;
                            d.detail_gen = self.gen;
                            d.timing = timing;
                            d.detail = Some(v);
                        }
                        Err(e) => d.status = format!("Error: {e}"),
                    }
                }
                Msg::Exported(_, r) => {
                    d.status = match r {
                        Ok(s) => s,
                        Err(e) => format!("Export: {e}"),
                    };
                    // the status line lives in the sidebar, which may be closed
                    self.show_side = true;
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

    /// The keyboard vocabulary, in a window like Dev's. Everything here is also in
    /// `App::keys` — if the two disagree, `keys` is the one that is right.
    fn help_panel(&mut self, ctx: &egui::Context) {
        const KEYS: [(&str, &str); 23] = [
            ("Shift + wheel", "z, one plane at a time"),
            ("Ctrl / Alt + wheel", "t, one timepoint at a time"),
            ("↑  .  /  ↓  ,", "z one plane forward / back"),
            ("→  /  ←", "t one frame forward / back"),
            ("Space", "play / pause the timelapse"),
            (
                "Space + drag",
                "pan without putting the annotation tool down",
            ),
            ("1  2  3", "2D / Ortho / 3D"),
            ("F", "fit: pan, zoom and camera back to default"),
            ("Tab", "show or hide the sidebar"),
            ("wheel / pinch", "zoom, around the cursor or the gesture"),
            ("drag", "pan — or orbit in 3D, or the crosshair in Ortho"),
            ("click / double-click", "set the crosshair / fit"),
            (
                "Ctrl + V",
                "open the store URL on the clipboard, or paste annotations",
            ),
            ("A", "next annotation tool"),
            (
                "wand: drag / Shift",
                "widen the tolerance / take every matching region in view",
            ),
            (
                "Enter",
                "close the shape being drawn, or the selected stroke",
            ),
            ("Esc", "cancel a half-drawn shape, then drop the tool"),
            (
                "Backspace",
                "drop the last vertex, or delete the selected annotation",
            ),
            (
                "Shift + Del / Backspace",
                "delete the vertex under the cursor",
            ),
            ("Del", "delete the selected annotation"),
            ("Ctrl + Z", "undo the last change to the annotations"),
            (
                "Shift / Alt + drag",
                "square off a shape / grow it from its centre",
            ),
            ("right-click", "menu for the annotation under the cursor"),
        ];
        let mut open = self.help;
        egui::Window::new(iconed(ico::KEYBOARD, ACCENT, "  Help"))
            .open(&mut open)
            .default_pos([120.0, 90.0])
            .resizable(false)
            .show(ctx, |ui| {
                egui::Grid::new("keys").spacing([18.0, 6.0]).show(ui, |ui| {
                    for (k, what) in KEYS {
                        ui.label(RichText::new(k).monospace().color(ACCENT));
                        ui.label(RichText::new(what).color(Color32::from_gray(190)));
                        ui.end_row();
                    }
                });
                ui.separator();
                ui.label(
                    RichText::new(
                        "Keys act on the active image — the one with the outline, or \
                         whichever you last clicked. They are off while a text field \
                         has focus.",
                    )
                    .small()
                    .color(Color32::from_gray(140)),
                );
                ui.label(
                    RichText::new("Alt-click a channel's eye to solo it.")
                        .small()
                        .color(Color32::from_gray(140)),
                );
            });
        self.help = open;
    }

    /// The annotations pane: tool palette, a line saying what the tool does, the table, and
    /// the clipboard. Snapped to the right edge, because a `SidePanel` shrinks the
    /// central rect for free and a `Window` over it would cover the canvas.
    fn ann_panel(&mut self, root: &mut egui::Ui) {
        let ctx = &root.ctx().clone();
        if !self.ann_shown() {
            return;
        }
        egui::Panel::right("annotations")
            // Fixed, not resizable: the striped table asks for the full width it is
            // given *plus* its scrollbar, so any resizable panel grows by ~10 px the
            // first time an annotation appears — which slides the whole palette sideways
            // under the cursor. The columns do not resize either, so there is
            // nothing here a drag handle would buy.
            .exact_size(440.0)
            .resizable(false)
            .show(root, |ui| self.ann_body(ui, ctx));
    }

    fn ann_body(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut sort = self.ann_sort;
        // annotations belong to the image on screen: a label overlay's viewport never runs,
        // so an annotation owned by one could never be drawn or picked
        let target = self.mode_target();
        let img = target.and_then(|i| self.docs[i].img.clone());

        let Some((di, img)) = target.zip(img) else {
            ui.label(
                RichText::new("Open an image to annotate it.")
                    .small()
                    .color(Color32::from_gray(140)),
            );
            return;
        };
        let (e, unit) = (img.extent(0), unit(&img.unit()));
        let dims = img.dims(0);
        let d = &mut self.docs[di];

        // no greyed-out palette and no line explaining it: `App::ann_shown` means this
        // body only ever runs in 2D, so the tools here are always live
        ui.horizontal(|ui| {
            for (k, glyph, tip) in TOOLS {
                let sel = d.tool == k;
                if ui
                    .selectable_label(sel, iconed(glyph, on(sel, ACCENT), ""))
                    .on_hover_text(tip)
                    .clicked()
                {
                    d.finish();
                    d.tool = if sel { None } else { k };
                }
            }
        });
        ui.label(RichText::new(d.hint()).small().color(if d.tool.is_some() {
            AMBER
        } else {
            Color32::from_gray(140)
        }));
        if d.tool == Some(Kind::Pencil) {
            ui.horizontal(|ui| {
                ui.label("smoothing");
                ui.spacing_mut().slider_width = (ui.available_width() - 70.0).max(60.0);
                // in the image's units, up to twenty voxels: a fixed range would be
                // all of a nanometre store and none of a micrometre one
                let vox = e[0] / dims[0].max(1) as f32;
                ui.add(
                    egui::Slider::new(&mut d.smooth, 0.0..=20.0 * vox)
                        .suffix(format!(" {unit}"))
                        .max_decimals(3),
                )
                .on_hover_text(
                    "How far the finished stroke may stray from the samples, in \
                         the image's own units: thinned out, then rounded off. \
                         0 keeps every sample.",
                );
            });
        }
        if d.tool == Some(Kind::Wand) {
            ui.horizontal(|ui| {
                ui.label("smoothing");
                ui.spacing_mut().slider_width = (ui.available_width() - 70.0).max(60.0);
                let vox = e[0] / dims[0].max(1) as f32;
                ui.add(
                    egui::Slider::new(&mut d.wand_smooth, 0.0..=20.0 * vox)
                        .suffix(format!(" {unit}"))
                        .max_decimals(3),
                )
                .on_hover_text(
                    "How far the traced outline is rounded off, in the image's own \
                         units. 0 follows the pixel edges exactly.",
                );
            });
        }
        ui.separator();

        if d.anns.is_empty() {
            ui.label(
                RichText::new("Nothing annotated yet. Pick a tool and draw on a slice view.")
                    .small()
                    .color(Color32::from_gray(140)),
            );
        } else {
            // sort an *index* vec — never `anns` itself, since the export's `id` is a
            // position in it and paste would come back renumbered
            let order = sort_order(&d.anns, sort, e, dims);
            let mut head = |ui: &mut egui::Ui, col: u8, txt: &str| {
                let act = sort.0 == col;
                // the caret is a phosphor glyph, not a unicode arrow: egui's bundled
                // font has no ▲ and would draw a box
                let job = iconed(
                    if !act {
                        ""
                    } else if sort.1 {
                        ico::CARET_UP
                    } else {
                        ico::CARET_DOWN
                    },
                    ACCENT,
                    txt,
                );
                if ui.selectable_label(act, job).clicked() {
                    sort = if act { (col, !sort.1) } else { (col, true) };
                }
            };
            let (mut jump, mut kill, mut hov) = (None, None, None);
            // vertical only: `both()` reserves a horizontal scrollbar on top of a
            // full-width viewport, which is 11 px the panel then has to grow by
            egui::ScrollArea::vertical()
                .max_height(320.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    egui::Grid::new("annotations")
                        .num_columns(7)
                        .striped(true)
                        .min_col_width(0.0)
                        .spacing([6.0, 4.0])
                        .show(ui, |ui| {
                            ui.label("");
                            head(ui, 1, "kind");
                            head(ui, 2, "label");
                            head(ui, 3, "size");
                            head(ui, 4, "t");
                            head(ui, 5, "z");
                            ui.label("");
                            ui.end_row();

                            for &i in &order {
                                let sel = d.sel == Some(i);
                                let hot = d.hover.is_some_and(|(h, _)| h == i);
                                let (m, t, z) = {
                                    let a = &d.anns[i];
                                    (measure(a, e, &unit), a.t, plane_of(a, dims))
                                };
                                let a = &mut d.anns[i];
                                ui.color_edit_button_srgba(&mut a.col)
                                    .on_hover_text("Outline colour; its alpha is the fill");
                                let mut row = ui
                                    .selectable_label(
                                        sel,
                                        iconed(glyph(a.kind), on(sel, VIOLET), ""),
                                    )
                                    .on_hover_text(format!("{} — go to it", a.kind.name()));
                                if row.clicked() {
                                    jump = Some(i);
                                }
                                row |= ui.add(
                                    egui::TextEdit::singleline(&mut a.text)
                                        .desired_width(60.0)
                                        .hint_text("label"),
                                );
                                row |= ui.label(RichText::new(m).small());
                                row |= ui.label(RichText::new(t.to_string()).small());
                                row |= ui.label(RichText::new(z.to_string()).small());
                                if ui
                                    .selectable_label(false, iconed(ico::TRASH, RED, ""))
                                    .clicked()
                                {
                                    kill = Some(i);
                                }
                                // hovering a row lights the annotation, and the canvas lights
                                // the row back — one field, read by both. An outline,
                                // not the selected look, or the two are indistinguishable
                                if row.hovered() {
                                    hov = Some(i);
                                }
                                if hot {
                                    ui.painter().rect_stroke(
                                        row.rect.expand(2.0),
                                        3.0,
                                        egui::Stroke::new(1.0_f32, ACCENT),
                                        egui::StrokeKind::Outside,
                                    );
                                }
                                ui.end_row();
                            }
                        });
                });
            // the canvas clears this when the pointer is over a tile; the pane has to
            // do the same for itself, or a stale annotation stays lit while you use the table
            let now = hov.map(|i| (i, None));
            if (now.is_some() || ui.ui_contains_pointer()) && now != d.hover {
                d.hover = now;
                ctx.request_repaint();
            }
            if let Some(i) = jump {
                d.sel = Some(i);
                (d.cross, d.t) = (d.anns[i].v[0], d.anns[i].t);
            }
            if let Some(i) = kill {
                d.undo_point();
                d.anns.remove(i);
                (d.sel, d.draw, d.menu) = (None, None, None);
            }
        }

        ui.separator();
        ui.horizontal(|ui| {
            if ui
                .button(iconed(ico::COPY, ACCENT, "Copy"))
                .on_hover_text(
                    "One row per vertex: level-0 pixel index and microns, \
                     every dimension. pd.DataFrame(json.loads(text))",
                )
                .clicked()
            {
                ctx.copy_text(export(&d.anns, dims, img.voxel(0), &unit));
            }
            if ui
                .add_enabled(
                    !d.anns.is_empty(),
                    egui::Button::new(iconed(ico::TRASH, RED, "Clear")),
                )
                .on_hover_text("Ctrl+Z brings them back")
                .clicked()
            {
                d.undo_point();
                d.anns.clear();
                (d.sel, d.draw, d.menu) = (None, None, None);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(
                        d.undo.has_undo(&d.anns),
                        egui::Button::new(iconed(ico::ARROW_COUNTER_CLOCKWISE, ACCENT, "")),
                    )
                    .on_hover_text("Undo (Ctrl+Z)")
                    .clicked()
                {
                    d.undo();
                }
            });
        });
        ui.label(
            RichText::new("Paste a copied table anywhere to load it back.")
                .small()
                .color(Color32::from_gray(140)),
        );
        self.ann_sort = sort;
    }

    fn top_bar(&mut self, root: &mut egui::Ui) {
        let ctx = root.ctx().clone();
        let ctx = &ctx;
        egui::Panel::top("bar").show(root, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .selectable_label(
                        self.show_side,
                        iconed(ico::SLIDERS, on(self.show_side, ACCENT), "Image"),
                    )
                    .on_hover_text("Open a dataset, pick the view mode")
                    .clicked()
                {
                    self.show_side = !self.show_side;
                }
                let shown = self.ann_shown();
                if ui
                    .selectable_label(
                        shown,
                        iconed(ico::POLYGON, on(shown, VIOLET), "Annotations"),
                    )
                    .on_hover_text("Points and shapes drawn on the slice views (2D)")
                    .clicked()
                {
                    // the button toggles what is on screen, not a hidden intent: asking
                    // for the pane from Ortho is asking for the mode that can use it
                    self.ann = !shown;
                    if self.ann {
                        self.set_mode(Mode::Two);
                    }
                }
                if ui
                    .selectable_label(
                        self.help,
                        iconed(ico::KEYBOARD, on(self.help, ACCENT), "Help"),
                    )
                    .on_hover_text("Keyboard and mouse shortcuts")
                    .clicked()
                {
                    self.help = !self.help;
                }
                if ui
                    .selectable_label(self.dev, iconed(ico::BUG, on(self.dev, AMBER), "Dev"))
                    .on_hover_text("Streaming and ROI diagnostics")
                    .clicked()
                {
                    self.dev = !self.dev;
                }
                ui.separator();
                let mut activate = None;
                for (i, d) in self.docs.iter_mut().enumerate() {
                    let r = ui
                        .selectable_label(d.visible, short(&d.title, 22))
                        .on_hover_text(format!(
                            "{}\n(click to show or hide, double-click to rename)",
                            d.title
                        ));
                    if r.clicked() {
                        d.visible = !d.visible;
                        if d.visible {
                            activate = Some(i);
                        }
                    }
                    // the editor is the sidebar heading: one place to type, wherever
                    // the name was double-clicked
                    if r.double_clicked() {
                        d.visible = true;
                        d.renaming = Some(d.title.clone());
                        activate = Some(i);
                        self.show_side = true;
                    }
                }
                if let Some(i) = activate {
                    self.active = i;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    self.export_menu(ui, ctx);
                    ui.checkbox(&mut self.scalebar, "scale bar");
                    if ui
                        .button(iconed(ico::ARROWS_OUT, GREEN, "Fit"))
                        .on_hover_text("Reset pan and zoom (F, or double-click a view)")
                        .clicked()
                    {
                        if let Some(d) = self.docs.get_mut(self.active) {
                            d.fit();
                        }
                    }
                    ui.checkbox(&mut self.sync, "sync views")
                        .on_hover_text("Pan and zoom images of the same size together");
                });
            });
        });
    }

    fn setup(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.add_space(4.0);
        ui.heading("oxizarr");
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
            if ui
                .button(iconed(ico::CLOUD_ARROW_DOWN, ACCENT, "Open remote"))
                .clicked()
                && !self.url.is_empty()
            {
                let s = local_or_http(&self.url);
                self.open(s, ctx);
            }
            open_local_button(ui, &self.picked.0, ctx);
        });

        ui.horizontal(|ui| {
            ui.label(RichText::new("MODE:").strong());
            // an overlay follows its host, so the switches act on the host
            let mut m = self.mode_target().map_or(self.mode, |i| self.docs[i].mode);
            let before = m;
            for (v, g, c, t) in [
                (Mode::Two, ico::SQUARES_FOUR, ACCENT, "2D"),
                (Mode::Ortho, ico::CROSSHAIR, GREEN, "Ortho"),
                (Mode::Three, ico::CUBE, VIOLET, "3D"),
            ] {
                ui.selectable_value(&mut m, v, iconed(g, on(before == v, c), t));
            }
            if m != before {
                self.set_mode(m); // also the default for the next image opened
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
                let r = ui
                    .selectable_label(i == self.active, short(&d.title, 20))
                    .on_hover_text(format!(
                        "{}\n(click for this image's controls, double-click to rename)",
                        d.title
                    ));
                if r.clicked() {
                    activate = Some(i);
                    d.visible = true;
                }
                if r.double_clicked() {
                    d.renaming = Some(d.title.clone());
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
                    if ui
                        .small_button(iconed(ico::X, RED, ""))
                        .on_hover_text("Close")
                        .clicked()
                    {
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

    /// Splits `rect` into one cell per visible image, on a grid as square as it gets.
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
            if self.docs.is_empty() {
                self.gallery(ui, rect);
            } else {
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "no image shown — open one from Image",
                    egui::FontId::proportional(15.0),
                    Color32::from_gray(120),
                );
            }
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
        let ch = rect.height() / rows as f32;

        let mut hit = None;
        let mut slot = 0u64;
        for (k, &di) in vis.iter().enumerate() {
            let (r, c) = (k / cols, k % cols);
            // a short last row spreads its cells over the whole width
            let w = rect.width() / (n - r * cols).min(cols) as f32;
            let cell = egui::Rect::from_min_max(
                egui::pos2(rect.left() + c as f32 * w, rect.top() + r as f32 * ch),
                egui::pos2(
                    rect.left() + (c + 1) as f32 * w,
                    rect.top() + (r + 1) as f32 * ch,
                ),
            )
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
    }

    /// The empty state: something to click. The app otherwise opens on a black canvas
    /// and a text field, which tells a first-time visitor nothing.
    fn gallery(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let w = 560.0f32.min(rect.width() - 32.0);
        let inner =
            egui::Rect::from_center_size(rect.center(), Vec2::new(w, 220.0f32.min(rect.height())));
        let mut demo = false;
        ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("Open a store").size(28.0));
                ui.label(
                    RichText::new("Press Ctrl+V with a store URL, or drop a folder here")
                        .size(18.0)
                        .color(Color32::from_gray(150)),
                );
                ui.add_space(24.0);
                demo = ui
                    .add(
                        egui::Button::new(
                            RichText::new(format!("{}  Demo", ico::ROCKET_LAUNCH))
                                .size(18.0)
                                .color(AMBER),
                        )
                        .min_size(Vec2::new(200.0, 38.0)),
                    )
                    .on_hover_text("Open the sample stores at once, tiled — give it a moment.")
                    .clicked();
            });
        });
        if demo {
            self.demo(&ui.ctx().clone());
        }
    }

    /// Every sample at once, one per pane, each in the mode that suits it — the
    /// fastest way to see what the viewer does.
    fn demo(&mut self, ctx: &egui::Context) {
        for (url, mode, cmap) in EXAMPLES {
            self.open(Store::Http(url.to_string()), ctx);
            let d = self.docs.last_mut().unwrap();
            d.mode = mode;
            d.cmap = cmap;
            // `on_image` forces 2D on a first load; this one was asked for
            d.fresh = false;
        }
    }

    /// Dropped folders and pasted URLs open straight away. On the web a dropped
    /// *folder* cannot be read (that needs a directory handle the browser only hands
    /// out through the picker), so there it is the picker or a URL.
    fn dropped(&mut self, ctx: &egui::Context) {
        let (files, pasted) = ctx.input(|i| {
            let pasted = i.events.iter().find_map(|e| match e {
                egui::Event::Paste(t) => Some(t.clone()),
                _ => None,
            });
            (i.raw.dropped_files.clone(), pasted)
        });
        for f in files {
            // native: a real path; web: just the file name, so only a URL counts
            let n = f.path().display().to_string();
            if cfg!(not(target_arch = "wasm32")) || n.starts_with("http")
            {
                self.url = n.clone();
                self.open(local_or_http(&n), ctx);
            }
        }
        // A paste anywhere but a text field opens the store it names, so the launch
        // screen needs no aiming. eframe only delivers the event while the canvas
        // itself has focus, which on the web means after one click on the page.
        if let Some(t) = pasted {
            let t = t.trim();
            // a local path is a store natively; the web clipboard only ever carries
            // text, and a folder there needs the picker
            let path = cfg!(not(target_arch = "wasm32")) && t.starts_with(['/', '.', '~']);
            // a copied table loads into the image on screen — the host, never a label
            // overlay, since that is where the annotations live. It reads into a vec of its
            // own first: a paste that turns out not to be one must not cost an undo.
            if let Some(d) = self
                .mode_target()
                .map(|i| &mut self.docs[i])
                .filter(|_| t.starts_with('[') && !ctx.egui_wants_keyboard_input())
            {
                let mut add = vec![];
                if let (Ok(j), Some(dims)) =
                    (serde_json::from_str::<serde_json::Value>(t), d.dims())
                {
                    if import(&mut add, &j, dims) > 0 {
                        d.undo_point();
                        d.anns.append(&mut add);
                        return;
                    }
                }
            }
            if (t.starts_with("http") || path) && !t.contains('\n') && !ctx.egui_wants_keyboard_input() {
                self.url = t.to_string();
                self.open(local_or_http(t), ctx);
            }
        }
    }

    /// The whole keyboard vocabulary. Guarded on `wants_keyboard_input`, or every one
    /// of these fires while the URL field has focus.
    fn keys(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        use egui::Key::*;
        let (dz, dt, space, mode, fit) = ctx.input(|i| {
            let p = |k| i.key_pressed(k) as i32;
            (
                p(ArrowUp) + p(Period) - p(ArrowDown) - p(Comma),
                p(ArrowRight) - p(ArrowLeft),
                i.key_pressed(Space),
                [Num1, Num2, Num3]
                    .iter()
                    .position(|&k| i.key_pressed(k))
                    .map(|j| [Mode::Two, Mode::Ortho, Mode::Three][j]),
                i.key_pressed(F),
            )
        });
        // Tab is egui's focus key: take the event away from it, or a second press
        // parks the focus in the URL field and the whole keyboard goes quiet
        let tab = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Tab));
        // `consume_shortcut` is the spelling that gets the Ctrl/Cmd mapping right —
        // reading `modifiers.command` by hand does not fire in the browser. COMMAND is
        // mac_cmd on a Mac and Ctrl everywhere else, so it is the only one needed.
        let undo = ctx.input_mut(|i| {
            i.consume_shortcut(&egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, Z))
        });
        if tab {
            self.show_side = !self.show_side;
        }
        if let Some(m) = mode {
            self.set_mode(m);
        }
        // Space is the pan override on the canvas while an annotation tool is live
        // (see `Doc::slice`), so it cannot also be playback then.
        let hand = self
            .mode_target()
            .is_some_and(|i| self.docs[i].tool.is_some());
        let Some(d) = self.docs.get_mut(self.active) else {
            return;
        };
        if dz != 0 {
            d.nudge_z(dz);
        }
        if dt != 0 {
            d.nudge_t(dt);
        }
        if space && !hand {
            d.playing = !d.playing;
        }
        if fit {
            d.fit();
        }
        // Annotations belong to the image on screen. An overlay's viewport never runs, so a
        // annotation owned by one could never be drawn or picked — route through the host.
        let Some(d) = self.mode_target().map(|i| &mut self.docs[i]) else {
            return;
        };
        let (cycle, esc, del, back, enter, shift) = ctx.input(|i| {
            (
                i.key_pressed(A),
                i.key_pressed(Escape),
                i.key_pressed(Delete),
                i.key_pressed(Backspace),
                i.key_pressed(Enter),
                i.modifiers.shift,
            )
        });
        if cycle {
            let i = TOOLS.iter().position(|t| t.0 == d.tool).unwrap_or(0);
            d.finish();
            d.tool = TOOLS[(i + 1) % TOOLS.len()].0;
        }
        // Enter ends what is being drawn; with nothing in flight it closes the
        // selected stroke instead, which is the only way in from the keyboard
        if enter {
            match (d.draw, d.sel) {
                (None, Some(i)) => d.close_ann(i),
                _ => d.finish(),
            }
        }
        if esc {
            // one step at a time: drop the half-drawn annotation, and only give up the tool
            // on a second press. Esc used to throw away both at once.
            match d.draw.take() {
                Some(i) => {
                    d.anns.remove(i);
                }
                None => d.tool = None,
            }
            d.sel = None;
        }
        // Shift takes one vertex off the shape under the cursor instead of the whole
        // thing — down to the fewest that shape can still be drawn with
        if (del || back) && shift {
            // `hover` is a frame old here — `keys` runs before the canvas rewrites it —
            // and an annotation may have gone since, so nothing is indexed blind
            if let Some((i, Some(k))) = d.hover {
                let least = |a: &Ann| if a.kind == Kind::Polygon { 3 } else { 2 };
                let ok = d.anns.get(i).is_some_and(|a| {
                    matches!(a.kind, Kind::Path | Kind::Pencil | Kind::Polygon)
                        && a.v.len() > least(a)
                        && k < a.v.len()
                });
                if ok {
                    d.undo_point();
                    d.anns[i].v.remove(k);
                }
            }
        }
        // Backspace walks a polygon back a vertex; with nothing in flight it deletes,
        // like Delete does
        else if back && d.draw.is_some() {
            if let Some(a) = d.draw.and_then(|i| d.anns.get_mut(i)) {
                if a.v.len() > 1 {
                    a.v.pop();
                }
            }
        } else if del || back {
            if let Some(i) = d.sel.take() {
                if i < d.anns.len() {
                    d.undo_point();
                    d.anns.remove(i);
                }
                d.draw = None;
            }
        }
        if undo {
            d.undo();
        }
    }

    /// Switches the view mode, on the active image — or on its host, since an overlay
    /// follows the image it is pinned to — and makes it the default for the next one.
    fn set_mode(&mut self, m: Mode) {
        self.mode = m;
        if let Some(i) = self.mode_target() {
            self.docs[i].mode = m;
            // a tool that cannot draw here would only advertise itself for nothing
            if m != Mode::Two {
                self.docs[i].finish();
                self.docs[i].tool = None;
            }
        }
    }

    /// Is the annotations pane actually on screen? `self.ann` is what the user asked
    /// for and survives a trip through Ortho; annotating is 2D only, so the pane is not
    /// shown outside it. **The pane closing is the signal** that the tools are gone —
    /// it used to stay open with everything in it greyed out and a line explaining
    /// itself, which is a worse way to say the same thing. Both halves are this one
    /// predicate, so the button, the pane and the mode can never disagree.
    /// With nothing open there is no mode to disagree with, and the pane says so
    /// itself — `is_none_or`, or the button would be dead on the empty gallery.
    fn ann_shown(&self) -> bool {
        self.ann
            && self
                .mode_target()
                .is_none_or(|i| self.docs[i].mode == Mode::Two)
    }

    /// The image a mode switch acts on: the active one, or its host if it is an overlay.
    fn mode_target(&self) -> Option<usize> {
        self.docs.get(self.active).and_then(|d| match d.overlay_on {
            None => Some(self.active),
            Some(h) => self.docs.iter().position(|x| x.id == h),
        })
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
}

// =========================================================================
// Export: the menu, and turning what is on screen into an `export::Job`.
// =========================================================================

/// The box a view shows at `level`, in ROI order (x, y, z): the panel's pan and zoom
/// when `crop` (what `visible_box` reads too, unpadded), the whole plane otherwise,
/// and one voxel deep at the crosshair along the axis it slices.
fn export_box(d: &Doc, img: &Image, axis: usize, level: usize, crop: bool) -> [[usize; 2]; 3] {
    let dims = img.dims(level);
    let mut b = dims.map(|n| [0, n]);
    let (h, v) = in_plane(axis);
    let p = d.placed[axis];
    if crop && p.live {
        for (a, o, s) in [(h, p.off[0], p.scale[0]), (v, p.off[1], p.scale[1])] {
            let r = 2 - a;
            let n = dims[r];
            let lo = ((o.max(0.0) * n as f32) as usize).min(n - 1);
            let hi = (((o + s).min(1.0) * n as f32).ceil() as usize).clamp(lo + 1, n);
            b[r] = [lo, hi];
        }
    }
    let r = 2 - axis;
    let i = ((d.cross[axis] * dims[r] as f32) as usize).min(dims[r] - 1);
    b[r] = [i, i + 1];
    b
}

/// An annotation as the exporter burns it in. Rectangles and ellipses become the
/// outlines `ann_draw` paints for them, spanning their vertices' box in the plane.
fn mark_of(a: &Ann) -> export::Mark {
    use export::Shape::{Closed, Open, Point};
    let (ha, va) = in_plane(a.axis);
    let span = |k: usize| {
        let it = a.v.iter().map(|v| v[k]);
        (it.clone().fold(f32::INFINITY, f32::min), it.fold(f32::NEG_INFINITY, f32::max))
    };
    let ((x0, x1), (y0, y1)) = (span(ha), span(va));
    let at = |h: f32, v: f32| {
        let mut p = a.v[0];
        p[ha] = h;
        p[va] = v;
        p
    };
    let (shape, v) = match a.kind {
        Kind::Point => (Point, a.v.clone()),
        Kind::Line => (Open, vec![a.v[0], a.v[a.v.len() - 1]]),
        Kind::Path | Kind::Pencil => (Open, a.v.clone()),
        Kind::Rect => (Closed, vec![at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1)]),
        Kind::Ellipse => {
            let (c, r) = (((x0 + x1) / 2.0, (y0 + y1) / 2.0), ((x1 - x0) / 2.0, (y1 - y0) / 2.0));
            let ring = (0..96).map(|k| {
                let th = k as f32 * std::f32::consts::TAU / 96.0;
                at(c.0 + r.0 * th.cos(), c.1 + r.1 * th.sin())
            });
            (Closed, ring.collect())
        }
        Kind::Polygon | Kind::Wand => (Closed, a.v.clone()),
    };
    let [r, g, b, al] = a.col.to_srgba_unmultiplied();
    export::Mark {
        v,
        axis: a.axis,
        t: a.t,
        shape,
        col: [r, g, b, al].map(|c| c as f32 / 255.0),
    }
}

/// Set while a 3D screenshot is pending, so the frame it captures has no hint text.
fn shooting() -> egui::Id {
    egui::Id::unique("oxizarr-shooting")
}

fn layer_of(d: &Doc) -> Option<export::Layer> {
    let img = d.img.clone()?;
    Some(export::Layer {
        store: d.store.clone(),
        chans: img
            .channels
            .iter()
            .map(|c| export::Chan {
                on: c.on,
                color: c.color,
                cmap: c.cmap,
                lo: c.lo,
                hi: c.hi,
            })
            .collect(),
        img,
        gamma: d.gamma,
        opacity: if d.overlay_on.is_some() {
            d.opacity
        } else {
            1.0
        },
    })
}

/// A title as a file name.
fn file_stem(s: &str) -> String {
    let t: String = s
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || "-_.".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    let t = t.trim_matches(['_', '.']).to_string();
    if t.is_empty() {
        "image".into()
    } else {
        t
    }
}

impl App {
    fn export_menu(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if let Some(r) = &self.export.run {
            if ui
                .button(iconed(ico::X, RED, "Cancel"))
                .on_hover_text("Stop after the plane being written")
                .clicked()
            {
                r.stop.store(true, Ordering::Relaxed);
            }
            let done = (r.done.load(Ordering::Relaxed) as usize).min(r.total);
            ui.add(
                egui::ProgressBar::new(
                    (done as f32 + r.progress.load(Ordering::Relaxed) as f32 / 100.0)
                        / r.total.max(1) as f32,
                )
                .desired_width(140.0)
                .text(format!("export {done}/{}", r.total)),
            );
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
            return;
        }
        let cfg = egui::containers::menu::MenuConfig::new()
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        egui::containers::menu::MenuButton::new(iconed(ico::EXPORT, ACCENT, "Export"))
            .config(cfg)
            .ui(ui, |ui| self.export_body(ui, ctx));
    }

    fn export_body(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.set_min_width(260.0);
        ui.set_max_width(300.0);
        let Some(i) = self.mode_target() else {
            ui.label("Open an image first.");
            return;
        };
        let d = &self.docs[i];
        let Some(img) = d.img.as_ref() else {
            ui.label("Still loading.");
            return;
        };
        let e = &mut self.export;
        let nt = img.len_of(0, "t");
        if e.doc != d.id || e.ch.len() != img.channels.len() {
            *e = ExportUi {
                ch: img.channels.iter().map(|c| c.on).collect(),
                z: [0, img.dims(0)[2]],
                t: [0, nt],
                doc: d.id,
                level: 0,
                ..std::mem::take(e)
            };
        }
        if d.mode == Mode::Three {
            ui.add(
                egui::Label::new("3D saves the volume view as a PNG, at screen resolution.")
                    .wrap(),
            );
            if ui
                .button(iconed(ico::CAMERA, ACCENT, "Save screenshot"))
                .clicked()
            {
                let (q, id) = (e.shots.clone(), d.id);
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(
                    egui::ScreenshotCallback::new(move |im| q.lock().unwrap().push((id, im))),
                ));
                e.shooting = true;
                ui.close();
            }
            return;
        }
        let ortho = d.mode == Mode::Ortho;
        ui.horizontal(|ui| {
            ui.selectable_value(&mut e.cube, false, "Slice")
                .on_hover_text(if ortho {
                    "XY, XZ and ZY at the crosshair"
                } else {
                    "The plane on screen"
                });
            ui.selectable_value(&mut e.cube, true, "Datacube")
                .on_hover_text("XY planes over a z and t range, streamed to the file");
        });
        ui.separator();
        ui.checkbox(&mut e.crop, "Crop to the view")
            .on_hover_text("What is on screen, rather than the whole plane");
        let lv = e.level.min(img.levels.len() - 1);
        egui::ComboBox::from_label("level")
            .selected_text({
                let d = img.dims(lv);
                format!("{lv} · {}×{}×{}", d[0], d[1], d[2])
            })
            .show_ui(ui, |ui| {
                for l in 0..img.levels.len() {
                    let d = img.dims(l);
                    if ui
                        .selectable_value(
                            &mut e.level,
                            l,
                            format!("{l} · {}×{}×{}", d[0], d[1], d[2]),
                        )
                        .clicked()
                    {
                        e.z = [0, d[2]];
                    }
                }
            });
        let nz = img.dims(e.level)[2];
        e.z = [e.z[0].min(nz - 1), e.z[1].clamp(e.z[0].min(nz - 1) + 1, nz)];
        ui.horizontal(|ui| {
            ui.selectable_value(&mut e.fmt, export::Format::Ome, "OME-TIFF");
            ui.selectable_value(&mut e.fmt, export::Format::ImageJ, "ImageJ TIFF")
                .on_hover_text("Opens as a hyperstack in Fiji; classic TIFF, so under 4 GB");
        });
        ui.checkbox(&mut e.raw, "Raw data, in the store's dtype");
        ui.checkbox(&mut e.rgb, "Rendered RGB");
        ui.add_enabled(
            e.rgb || (ortho && e.montage),
            egui::Checkbox::new(&mut e.scalebar, "Scale bar on the RGB"),
        );
        if !d.anns.is_empty() {
            ui.add_enabled(
                e.rgb || (ortho && e.montage),
                egui::Checkbox::new(&mut e.anns, "Annotations on the RGB"),
            )
            .on_hover_text("Each on its own plane and timepoint; labels are not drawn");
        }
        if ortho && !e.cube {
            ui.checkbox(&mut e.montage, "Montage of the three views");
            ui.horizontal(|ui| {
                ui.checkbox(&mut e.cross, "Crosshair");
                ui.add_enabled(
                    e.cross,
                    egui::DragValue::new(&mut e.thick)
                        .range(1..=64)
                        .suffix(" px"),
                );
            });
        }
        if e.cube {
            let range = |ui: &mut egui::Ui, name: &str, r: &mut [usize; 2], n: usize| {
                ui.horizontal(|ui| {
                    ui.label(name);
                    ui.add(egui::DragValue::new(&mut r[0]).range(0..=n - 1));
                    ui.label("to");
                    let mut last = r[1] - 1;
                    ui.add(egui::DragValue::new(&mut last).range(r[0]..=n - 1));
                    r[1] = last.max(r[0]) + 1;
                    ui.label(format!("of {n}"));
                });
            };
            range(ui, "z", &mut e.z, nz);
            range(ui, "t", &mut e.t, nt);
        }
        egui::CollapsingHeader::new(format!(
            "Raw channels ({} of {})",
            e.ch.iter().filter(|c| **c).count(),
            e.ch.len()
        ))
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .max_height(180.0)
                .show(ui, |ui| {
                    for (k, c) in img.channels.iter().enumerate() {
                        ui.checkbox(&mut e.ch[k], short(&c.label, 30));
                    }
                });
        });
        // what it will cost, so a level-0 whole-plane cube is not a surprise
        let axes: &[usize] = if ortho && !e.cube { &[0, 1, 2] } else { &[0] };
        let px = img.levels[e.level].array.dtype.size().min(4);
        let nc = e.ch.iter().filter(|c| **c).count();
        let deep = if e.cube {
            (e.z[1] - e.z[0]) * (e.t[1] - e.t[0])
        } else {
            1
        };
        let bytes: usize = axes
            .iter()
            .map(|&a| {
                let b = export_box(d, img, a, e.level, e.crop);
                let n = (b[0][1] - b[0][0]) * (b[1][1] - b[1][0]) * (b[2][1] - b[2][0]);
                n * (e.raw as usize * nc * px + e.rgb as usize * 3) * deep
            })
            .sum();
        ui.label(
            RichText::new(format!("≈ {:.1} MB", bytes as f64 / 1e6))
                .small()
                .color(Color32::from_gray(150)),
        );
        if cfg!(target_arch = "wasm32") && crate::store::can_stream() {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut e.folder, true, "Save to folder")
                    .on_hover_text("Streams into a folder picked once a session");
                ui.selectable_value(&mut e.folder, false, "Download")
                    .on_hover_text("Each file whole, through the browser's downloads");
            });
        } else if !crate::store::can_stream() {
            ui.add(
                egui::Label::new(
                    RichText::new(
                        "This browser downloads each file whole; Chrome/Edge stream to a folder.",
                    )
                    .small()
                    .color(AMBER),
                )
                .wrap(),
            );
        }
        let ok = e.raw && nc > 0 || e.rgb || (ortho && !e.cube && e.montage);
        if ui
            .add_enabled(ok, egui::Button::new(iconed(ico::EXPORT, GREEN, "Export")))
            .clicked()
        {
            self.start_export(i, ctx);
            ui.close();
        }
    }

    fn start_export(&mut self, i: usize, ctx: &egui::Context) {
        let d = &self.docs[i];
        let (Some(img), Some(layer)) = (d.img.as_ref(), layer_of(d)) else {
            return;
        };
        let e = &self.export;
        let ortho = d.mode == Mode::Ortho && !e.cube;
        let axes: &[usize] = if ortho { &[0, 1, 2] } else { &[0] };
        let overlays = self
            .docs
            .iter()
            .filter(|o| o.overlay_on == Some(d.id) && o.visible)
            .filter_map(layer_of)
            .collect();
        let job = export::Job {
            name: file_stem(&d.title),
            layer,
            overlays,
            level: e.level,
            raw_ch: (0..e.ch.len()).filter(|&c| e.ch[c]).collect(),
            planes: axes
                .iter()
                .map(|&a| (a, export_box(d, img, a, e.level, e.crop)))
                .collect(),
            cube: e.cube.then_some((e.z, e.t)),
            t: d.t,
            raw: e.raw,
            rgb: e.rgb,
            scalebar: e.scalebar,
            montage: ortho && e.montage,
            cross: (ortho && e.cross).then_some((e.thick, d.cross)),
            marks: match e.anns {
                true => d.anns.iter().map(mark_of).collect(),
                false => vec![],
            },
            fmt: e.fmt,
            cache: self.cache.clone(),
            progress: Arc::new(AtomicU32::new(0)),
            done: Arc::new(AtomicU32::new(0)),
            stop: Arc::new(AtomicBool::new(false)),
        };
        self.export.run = Some(Running {
            progress: job.progress.clone(),
            done: job.done.clone(),
            total: job.total(),
            stop: job.stop.clone(),
        });
        let (tx, ctx, id, folder) = (self.tx.clone(), ctx.clone(), d.id, self.export.folder);
        spawn(async move {
            // the folder to stream into, asked once a session; cancelled, it downloads
            crate::store::export_dir(folder).await;
            let r = export::run(job).await;
            let _ = tx.send(Msg::Exported(id, r));
            ctx.request_repaint();
        });
    }

    /// The reply to the 3D view's "Save screenshot": the volume panel cut out of the
    /// frame and written as RGB.
    fn screenshot(&mut self, ctx: &egui::Context) {
        let shots = std::mem::take(&mut *self.export.shots.lock().unwrap());
        if !shots.is_empty() {
            self.export.shooting = false;
        } else if self.export.shooting {
            ctx.request_repaint();
        }
        let ppp = ctx.pixels_per_point();
        for (id, im) in shots {
            let Some(d) = self.docs.iter().find(|d| d.id == id) else {
                continue;
            };
            let Some(p) = d.panels.last() else { continue };
            let [iw, ih] = im.resolution();
            let x0 = ((p.rect.min.x * ppp).round().max(0.0) as usize).min(iw);
            let y0 = ((p.rect.min.y * ppp).round().max(0.0) as usize).min(ih);
            let x1 = ((p.rect.max.x * ppp).round() as usize).clamp(x0, iw);
            let y1 = ((p.rect.max.y * ppp).round() as usize).clamp(y0, ih);
            let (w, h) = (x1 - x0, y1 - y0);
            if w == 0 || h == 0 {
                continue;
            }
            let mut px = Vec::with_capacity(w * h * 3);
            for y in y0..y1 {
                for c in &im.pixels()[y * iw + x0..y * iw + x1] {
                    px.extend([c.r(), c.g(), c.b()]);
                }
            }
            let name = format!("{}_t{}_3d", file_stem(&d.title), d.t);
            let (tx, ctx, folder) = (self.tx.clone(), ctx.clone(), self.export.folder);
            spawn(async move {
                crate::store::export_dir(folder).await;
                let r = export::shot(&name, w, h, &px).await;
                let _ = tx.send(Msg::Exported(id, r));
                ctx.request_repaint();
            });
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, root: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = &root.ctx().clone();
        self.poll(ctx);
        self.screenshot(ctx);
        self.keys(ctx);
        self.dropped(ctx);
        self.top_bar(root);
        // after the top bar, which is where a 3D shot is asked for, and before the
        // canvas, which is what `volume_view` reads it in
        ctx.data_mut(|d| d.insert_temp(shooting(), self.export.shooting));
        self.dev_panel(ctx);
        self.help_panel(ctx);

        // A phone is narrower than the sidebar's own minimum width, so it covers the
        // image and leaves nothing to pinch or pan. Close it once, on the first pass
        // that knows the screen size; the top bar's Image button brings it back.
        if ctx.cumulative_pass_nr() == 1 && ctx.content_rect().width() < 700.0 {
            self.show_side = false;
        }
        if self.show_side {
            egui::Panel::left("side")
                .default_size(330.0)
                .size_range(280.0..=560.0)
                .resizable(true)
                .show(root, |ui| {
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

        // a right panel has to be declared before the central one it shrinks
        self.ann_panel(root);

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::BLACK))
            .show(root, |ui| {
                let rect = ui.max_rect();
                self.tiles(ui, rect);
            });

        // Clicking an annotation outside 2D asks for the mode it can be edited in.
        // `tiles` has just made that image the active one, so `set_mode` lands on it.
        // A loop, not `any`: that short-circuits, and would leave a second doc's flag
        // set to fire a mode switch again next frame.
        let mut want = false;
        for d in &mut self.docs {
            want |= std::mem::take(&mut d.want_2d);
        }
        if want {
            self.set_mode(Mode::Two);
            // clicking an annotation is asking to work on it, so bring the tools out
            // too. Only on this path: in 2D the pane opening under the cursor would
            // shrink the central rect and slide the canvas mid-gesture, and here the
            // layout is changing anyway.
            self.ann = true;
        }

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
    let mut s = (*ctx.global_style()).clone();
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

    // One accent, applied everywhere a widget can be selected or grabbed: egui's
    // default blue is the reason an untouched egui app looks like every other one.
    let v = &mut s.visuals;
    v.selection.bg_fill = ACCENT;
    v.selection.stroke.color = Color32::from_gray(245);
    v.hyperlink_color = ACCENT;
    v.widgets.active.bg_fill = ACCENT;
    v.widgets.active.weak_bg_fill = ACCENT;
    v.widgets.active.fg_stroke.color = Color32::from_gray(250);
    v.widgets.hovered.bg_stroke.color = ACCENT;
    v.panel_fill = Color32::from_gray(28);
    v.window_fill = Color32::from_gray(32);
    let r = egui::CornerRadius::same(5);
    for w in [
        &mut v.widgets.noninteractive,
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.corner_radius = r;
    }
    ctx.set_global_style(s);
}

/// The one accent colour. Everything selectable agrees with it.
const ACCENT: Color32 = Color32::from_rgb(78, 154, 214);
const AMBER: Color32 = Color32::from_rgb(226, 170, 84);
const GREEN: Color32 = Color32::from_rgb(118, 196, 138);
const VIOLET: Color32 = Color32::from_rgb(174, 142, 226);
const RED: Color32 = Color32::from_rgb(222, 112, 112);

/// A selected label is filled with the accent; its glyph takes the text colour there.
#[rustfmt::skip]
fn on(selected: bool, c: Color32) -> Color32 { if selected { Color32::PLACEHOLDER } else { c } }

/// The stored channels a load packs: all of them when they fit the shader's slots,
/// so toggling one is free; otherwise the ones switched on.
fn chans_of(img: &Image) -> Chans {
    let n = img.channels.len();
    if n <= MAX_CHANNELS {
        return Chans::first(n.max(1));
    }
    let on = Chans::of((0..n).filter(|&i| img.channels[i].on));
    if on.len() == 0 {
        Chans::first(1)
    } else {
        on
    }
}

/// A filled icon in its own colour, then the label in the widget's. `PLACEHOLDER` is
/// egui's "use whatever colour this widget would have used", so the words still dim
/// when the button is disabled and lift when it is selected.
fn iconed(glyph: &str, c: Color32, text: &str) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let fmt = |size: f32, color| egui::TextFormat {
        font_id: egui::FontId::proportional(size),
        color,
        ..Default::default()
    };
    job.append(glyph, 0.0, fmt(16.0, c));
    if !text.is_empty() {
        job.append(text, 5.0, fmt(14.5, Color32::PLACEHOLDER));
    }
    job
}

/// The channel list: an eye, a colour dot, the colormap, and a contrast window with
/// the volume's own histogram behind it. Alt-click an eye to solo that channel.
///
/// Past `MAX_CHANNELS` only the channels switched on are loaded, so at most that
/// many can be on, and the rest list as a bare eye and name: hundreds of contrast
/// sliders for channels nobody is looking at is a list nobody can scan.
fn channels_ui(ui: &mut egui::Ui, chans: &mut [Channel], hist: &[Option<[u32; 64]>]) {
    let mut solo = None;
    let many = chans.len() > MAX_CHANNELS;
    let on = chans.iter().filter(|c| c.on).count();
    let full = on >= MAX_CHANNELS;
    if many {
        ui.label(
            RichText::new(format!(
                "{} channels · {on} on, at most {MAX_CHANNELS} at once",
                chans.len()
            ))
            .small(),
        );
    }
    ui.horizontal(|ui| {
        if ui
            .button(iconed(ico::EYE_SLASH, Color32::from_gray(160), "Hide all"))
            .clicked()
        {
            chans.iter_mut().for_each(|c| c.on = false);
        }
        if ui
            .button(iconed(ico::PALETTE, VIOLET, "Shuffle colours"))
            .on_hover_text("Give the visible channels the default colours, in a random order")
            .clicked()
        {
            shuffle_colours(chans, ui.input(|i| i.time).to_bits());
        }
    });
    for (i, c) in chans.iter_mut().enumerate() {
        let bins = hist.get(i).and_then(Option::as_ref);
        let locked = many && full && !c.on;
        ui.horizontal(|ui| {
            // the eye wears the channel's own colour, so the list reads at a glance
            let t = c.cmap.tint().unwrap_or(c.color);
            let lit = |v: f32| ((v * 0.65 + 0.35) * 255.0) as u8;
            let col = Color32::from_rgb(lit(t[0]), lit(t[1]), lit(t[2]));
            let eye = if c.on {
                iconed(ico::EYE, col, "")
            } else {
                iconed(ico::EYE_SLASH, Color32::from_gray(110), "")
            };
            let r = ui.selectable_label(c.on, eye).on_hover_text(if locked {
                format!("{MAX_CHANNELS} channels are on already: hide one first\n(alt-click to solo this one)")
            } else {
                "Show this channel\n(alt-click to solo it)".into()
            });
            if r.clicked() {
                if ui.input(|i| i.modifiers.alt) {
                    solo = Some(i);
                } else if !locked {
                    c.on = !c.on;
                }
            }
            let (dot, _) = ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
            ui.painter().circle_filled(dot.center(), 4.5, col);
            // fixed-width name slot so the colormap pickers line up into a column
            let name = RichText::new(&c.label).color(col).strong();
            let slot = (ui.available_width() - 150.0).max(60.0);
            ui.scope(|ui| {
                ui.set_min_width(slot);
                ui.set_max_width(slot);
                ui.add(egui::Label::new(name).truncate())
                    .on_hover_text(&c.label);
            });
            if many && !c.on {
                return;
            }
            egui::ComboBox::from_id_salt(("cmap", i))
                .width(78.0)
                .selected_text(c.cmap.name())
                .show_ui(ui, |ui| {
                    for (m, name, _) in ngff::CMAPS {
                        ui.selectable_value(&mut c.cmap, m, name);
                    }
                });
            if c.cmap == Cmap::Solid {
                ui.color_edit_button_rgb(&mut c.color);
            }
        });
        if many && !c.on {
            continue;
        }
        // a label id is not an intensity, so a contrast window means nothing for it
        if c.cmap != Cmap::Labels {
            ui.horizontal(|ui| {
                if ui
                    .small_button(iconed(ico::MAGIC_WAND, VIOLET, ""))
                    .on_hover_text("Auto contrast (0.1–99.9 percentile)")
                    .clicked()
                {
                    if let Some(b) = bins {
                        (c.lo, c.hi) = percentiles(b, c.dmin, c.dmax);
                    }
                }
                let (a, b) = (c.dmin, c.dmax.max(c.dmin + 1e-6));
                range_slider(ui, i, &mut c.lo, &mut c.hi, a, b, bins);
            });
        }
        ui.add_space(6.0);
    }
    // solo: this one only, unless it already was the only one — then all back on
    if let Some(i) = solo {
        let alone = chans.iter().enumerate().all(|(j, c)| c.on == (j == i));
        for (j, c) in chans.iter_mut().enumerate() {
            // all back on, as far as the shader has slots for
            c.on = (alone && j < MAX_CHANNELS) || j == i;
        }
    }
}

/// The default palette, shuffled, dealt out to the channels that are on — distinct
/// colours as far as the palette goes. Label channels keep their colormap; the rest
/// go to `Solid`, or the colour would not show.
fn shuffle_colours(chans: &mut [Channel], seed: u64) {
    let mut pal = ngff::FALLBACK;
    // xorshift off the clock: no `rand` dependency for one shuffle
    let mut x = seed | 1;
    for i in (1..pal.len()).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        pal.swap(i, (x % (i as u64 + 1)) as usize);
    }
    let on = chans.iter_mut().filter(|c| c.on && c.cmap != Cmap::Labels);
    for (k, c) in on.enumerate() {
        c.color = pal[k % pal.len()];
        c.cmap = Cmap::Solid;
    }
}

/// The 0.1 and 99.9 percentile of a 64-bin histogram, as values in `min..max`.
fn percentiles(bins: &[u32; 64], min: f32, max: f32) -> (f32, f32) {
    let total: u64 = bins.iter().map(|&n| n as u64).sum();
    if total == 0 {
        return (min, max);
    }
    let at = |frac: f64| {
        let target = (total as f64 * frac) as u64;
        let mut seen = 0u64;
        for (i, &n) in bins.iter().enumerate() {
            seen += n as u64;
            if seen >= target {
                return min + (i as f32 + 0.5) / 64.0 * (max - min);
            }
        }
        max
    };
    // a single-bin image gives lo == hi, and a zero-width window renders as nothing:
    // open it to the one bin it actually occupies
    let (lo, hi) = (at(0.001), at(0.999));
    (lo, hi.max(lo + (max - min) / 64.0))
}

/// Two-handle range slider: one track, one widget, `lo` and `hi` clamped in order.
fn range_slider(
    ui: &mut egui::Ui,
    id: usize,
    lo: &mut f32,
    hi: &mut f32,
    min: f32,
    max: f32,
    bins: Option<&[u32; 64]>,
) {
    let w = ui.available_width();
    // room for the histogram above the track and the readout below it
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 46.0), egui::Sense::click_and_drag());
    let mid = rect.top() + 29.0;
    let track = egui::Rect::from_min_max(
        egui::pos2(rect.left() + 7.0, mid - 3.0),
        egui::pos2(rect.right() - 7.0, mid + 3.0),
    );
    let span = (max - min).max(1e-9);
    let at = |v: f32| track.left() + (v - min) / span * track.width();
    let val = |x: f32| min + ((x - track.left()) / track.width()).clamp(0.0, 1.0) * span;

    let key = egui::Id::unique(("rs", id));
    if resp.drag_started() || resp.clicked() {
        if let Some(p) = resp.interact_pointer_pos() {
            let pick = ((p.x - at(*lo)).abs() > (p.x - at(*hi)).abs()) as u8;
            ui.data_mut(|d| d.insert_temp(key, pick));
        }
    }
    let held = resp.dragged() || resp.clicked();
    if let Some(x) = resp.interact_pointer_pos().filter(|_| held).map(|p| p.x) {
        if ui.data(|d| d.get_temp::<u8>(key)).unwrap_or(0) == 0 {
            *lo = val(x).min(*hi);
        } else {
            *hi = val(x).max(*lo);
        }
    }

    let p = ui.painter();
    let vis = ui.visuals();
    // the volume's histogram, behind the track: log counts, so a long tail still shows
    if let Some(b) = bins {
        let top = b.iter().copied().max().unwrap_or(0).max(1) as f32;
        let bw = track.width() / 64.0;
        for (i, &n) in b.iter().enumerate() {
            let h = (n as f32 + 1.0).ln() / (top + 1.0).ln() * 22.0;
            if h < 0.5 {
                continue;
            }
            p.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(track.left() + i as f32 * bw, mid - 3.0 - h),
                    egui::pos2(track.left() + (i + 1) as f32 * bw - 0.5, mid - 3.0),
                ),
                0.0,
                Color32::from_gray(85),
            );
        }
    }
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
        egui::FontId::monospace(11.5),
        Color32::from_gray(155),
    );
}

pub(crate) fn fmt(v: f64) -> String {
    if v != 0.0 && (v.abs() < 0.01 || v.abs() >= 1e5) {
        format!("{v:.2e}")
    } else if v.fract() == 0.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.2}")
    }
}

pub(crate) fn unit(u: &str) -> String {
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

pub(crate) fn rescale(v: f64, unit: &str) -> (f64, String) {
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
    let nice = crate::export::nice(raw);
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
fn open_local_button(ui: &mut egui::Ui, tx: &Sender<Store>, ctx: &egui::Context) {
    let enabled = crate::store::wasm_fs::supported();
    if ui
        .add_enabled(
            enabled,
            egui::Button::new(iconed(ico::FOLDER_OPEN, AMBER, "Open local folder…")),
        )
        .clicked()
    {
        let (tx, ctx) = (tx.clone(), ctx.clone());
        spawn(async move {
            if let Some(d) = crate::store::wasm_fs::pick().await {
                let _ = tx.send(Store::Fs(d));
                ctx.request_repaint();
            }
        });
    }
}
#[cfg(not(target_arch = "wasm32"))]
fn open_local_button(ui: &mut egui::Ui, _: &Sender<Store>, _: &egui::Context) {
    ui.label(RichText::new("(native: type a path above)").small());
}

#[cfg(test)]
mod tests {
    /// glam 0.34 dropped `Mat4::perspective_rh`; the 3D view uses the `directx` camera
    /// projection instead. Pin it to the old closed form: right-handed, Y-up, depth 0..1.
    #[test]
    fn the_3d_projection_is_glams_old_perspective_rh() {
        let (fov, aspect, n, f) = (0.9f32, 1.7f32, 0.01f32, 100.0f32);
        let m = glam::camera::rh::proj::directx::perspective(fov, aspect, n, f);
        let t = 1.0 / (fov / 2.0).tan();
        let want = [
            [t / aspect, 0.0, 0.0, 0.0],
            [0.0, t, 0.0, 0.0],
            [0.0, 0.0, f / (n - f), -1.0],
            [0.0, 0.0, n * f / (n - f), 0.0],
        ];
        for (c, w) in m.to_cols_array_2d().iter().zip(want) {
            for (a, b) in c.iter().zip(w) {
                assert!((a - b).abs() < 1e-5 * b.abs().max(1.0), "{c:?} vs {w:?}");
            }
        }
    }

    use super::*;

    #[test]
    fn shuffled_colours_go_only_to_visible_channels_and_stay_distinct() {
        let mut chans: Vec<Channel> = (0..8)
            .map(|i| Channel {
                label: String::new(),
                color: [0.5; 3],
                cmap: Cmap::Solid,
                dmin: 0.0,
                dmax: 1.0,
                lo: 0.0,
                hi: 1.0,
                on: i % 2 == 0,
            })
            .collect();
        shuffle_colours(&mut chans, 42);
        let lit: Vec<_> = chans.iter().filter(|c| c.on).map(|c| c.color).collect();
        assert!(lit.iter().all(|c| ngff::FALLBACK.contains(c)));
        for (i, a) in lit.iter().enumerate() {
            assert!(
                !lit[i + 1..].contains(a),
                "four channels, six colours: no repeats"
            );
        }
        assert!(chans.iter().filter(|c| !c.on).all(|c| c.color == [0.5; 3]));
    }

    /// Auto-contrast reads the 0.1/99.9 percentiles off the 64-bin histogram. The
    /// thing that breaks is the bin -> value mapping, so pin it: a spike at one bin
    /// must give back that bin's centre, and a tail must not drag the window open.
    #[test]
    fn percentiles_ignore_the_tail() {
        let mut b = [0u32; 64];
        b[10] = 10_000; // the signal
        b[63] = 1; // one stray voxel at full scale
        let (lo, hi) = percentiles(&b, 0.0, 64.0);
        assert!((lo - 10.5).abs() < 1e-3, "lo was {lo}");
        assert!((hi - 11.5).abs() < 1e-3, "hi was {hi}");

        // an empty histogram has nothing to say: keep the full range
        assert_eq!(percentiles(&[0; 64], 0.0, 1.0), (0.0, 1.0));

        // a flat histogram over a shifted range maps back onto that range
        let (lo, hi) = percentiles(&[100; 64], -10.0, 10.0);
        assert!(lo < -9.0 && hi > 9.0, "{lo}..{hi}");
    }

    fn ann(kind: Kind, v: Vec<[f32; 3]>, axis: usize) -> Ann {
        Ann::new(kind, v, axis, 0, 0)
    }

    /// The three things a wrong annotation fails silently at: showing an annotation on the
    /// wrong plane, picking the wrong thing under the cursor, and a fill that does not
    /// cover the shape it belongs to.
    #[test]
    fn annotations_land_where_they_were_drawn() {
        // --- 1. plane visibility, with the (x, y, z) vs (z, y, x) order trap in it.
        // 100 z planes, 10 x columns: half a voxel is 0.005 in z and 0.05 in x.
        let dims = [10, 40, 100]; // (x, y, z)
        let a = ann(Kind::Point, vec![[0.500, 0.5, 0.5]], 0);
        assert!(on_plane(&a, 0, 0, 0.502, dims), "same z plane");
        assert!(!on_plane(&a, 0, 0, 0.52, dims), "two z planes away");
        assert!(
            !on_plane(&a, 1, 0, 0.500, dims),
            "drawn on XY, asked about XZ"
        );
        assert!(!on_plane(&a, 0, 1, 0.500, dims), "another timepoint");

        // the distance underneath it is in level-0 planes, which is what decides how
        // far from the slice a ghost of an annotation is still drawn
        let d = |cross| plane_dist(&a, 0, 0, cross, dims);
        assert!(d(0.5).unwrap() < 0.01, "on the slice");
        assert!(
            (d(0.52).unwrap() - 2.0).abs() < 1e-3,
            "two planes: {:?}",
            d(0.52)
        );
        assert!(d(0.55).unwrap() > FADE, "five planes is past the fade");
        assert_eq!(plane_dist(&a, 0, 1, 0.5, dims), None, "another timepoint");
        // the x-normal view indexes the same coordinate against 10 columns, not 100:
        // read dims the wrong way round and this one disappears
        let b = ann(Kind::Point, vec![[0.5, 0.5, 0.500]], 2);
        assert!(on_plane(&b, 2, 0, 0.53, dims), "still the same x column");

        // --- 2. hit testing: the nearest vertex beats a nearer edge, and the inside
        // of a filled region beats neither.
        let pos = |x: f32, y: f32| egui::pos2(x, y);
        let sq = [
            pos(0.0, 0.0),
            pos(100.0, 0.0),
            pos(100.0, 100.0),
            pos(0.0, 100.0),
        ];
        assert!(
            body(Kind::Polygon, &sq, pos(50.0, 50.0)),
            "middle of the fill"
        );
        assert!(!body(Kind::Polygon, &sq, pos(150.0, 50.0)), "outside");
        assert!(body(Kind::Rect, &[sq[0], sq[2]], pos(3.0, 90.0)));
        assert!(
            !body(Kind::Ellipse, &[sq[0], sq[2]], pos(3.0, 3.0)),
            "corner is outside"
        );
        assert!(
            body(Kind::Line, &[sq[0], sq[2]], pos(51.0, 49.0)),
            "on the line"
        );

        let anns = vec![ann(
            Kind::Polygon,
            vec![
                [0.5, 0.0, 0.0],
                [0.5, 0.0, 1.0],
                [0.5, 1.0, 1.0],
                [0.5, 1.0, 0.0],
            ],
            0,
        )];
        // XY: x horizontal, y vertical, over a 100 px viewport
        let sp = |q: &[f32; 3]| pos(q[2] * 100.0, q[1] * 100.0);
        let on = |_: &Ann| true;
        assert_eq!(
            pick(&anns, pos(97.0, 97.0), &sp, &on),
            Some((0, Some(2))),
            "the near vertex"
        );
        assert_eq!(
            pick(&anns, pos(50.0, 50.0), &sp, &on),
            Some((0, None)),
            "the body"
        );
        assert_eq!(pick(&anns, pos(150.0, 50.0), &sp, &on), None);

        // --- 3. ear clipping covers a concave polygon exactly once: the triangles'
        // total area is the shoelace area, no more (overlap) and no less (a hole).
        let c = [
            pos(0.0, 0.0),
            pos(100.0, 0.0),
            pos(100.0, 100.0),
            pos(50.0, 40.0),
            pos(0.0, 100.0),
        ];
        let tris = ear_clip(&c);
        assert_eq!(tris.len(), c.len() - 2, "one triangle per ear");
        let total: f32 = tris
            .iter()
            .map(|&[i, j, k]| cross(c[i as usize], c[j as usize], c[k as usize]).abs() / 2.0)
            .sum();
        assert!(
            (total - area2(&c).abs() / 2.0).abs() < 1e-2,
            "{total} vs {}",
            area2(&c).abs() / 2.0
        );
    }

    /// The wand's outline has to be the region it filled — exactly, not nearly. The
    /// area is the pixel count, every filled pixel is inside the ring and every empty
    /// one is outside, and a diagonal touch is two regions, not one.
    #[test]
    fn wand_traces_the_region_it_filled() {
        // 6x6, a concave L with a hole-free notch and a pixel touching only at a corner
        let g = [
            "......", //
            ".###..", //
            ".#....", //
            ".###..", //
            "....#.", //
            "......", //
        ];
        let (w, h) = (6, 6);
        let hit: Vec<bool> = g
            .iter()
            .flat_map(|r| r.bytes().map(|b| b == b'#'))
            .collect();
        assert_eq!(hit.len(), w * h);

        let mut comp = vec![false; w * h];
        fill_from(&hit, w, h, 1 + w, &mut comp); // seed the L
        assert_eq!(comp.iter().filter(|&&b| b).count(), 7, "L is 7 pixels");
        assert!(!comp[4 + 4 * w], "a diagonal touch is not connected");

        let ring = trace(&comp, w, h, comp.iter().position(|&b| b).unwrap());
        assert!(
            (area2(&ring).abs() / 2.0 - 7.0).abs() < 1e-3,
            "the outline encloses exactly the pixels it filled, got {}",
            area2(&ring).abs() / 2.0
        );
        for j in 0..h {
            for i in 0..w {
                // pixel centres, which is where the ring's corners never land
                let c = egui::pos2(i as f32 + 0.5, j as f32 + 0.5);
                assert_eq!(
                    inside(c, &ring),
                    comp[j * w + i],
                    "pixel ({i}, {j}) on the wrong side of the outline"
                );
            }
        }

        // and a single pixel still closes into a square, not a degenerate line
        let mut one = vec![false; w * h];
        fill_from(&hit, w, h, 4 + 4 * w, &mut one);
        let ring = trace(&one, w, h, 4 + 4 * w);
        assert_eq!(ring.len(), 4);
        assert!((area2(&ring).abs() / 2.0 - 1.0).abs() < 1e-3);

        // ...and survives the thinning. Plain RDP keeps only its two ends, which on a
        // ring are neighbours, so a tolerance wider than the region wipes it out — and
        // an outline that comes back empty is a click the wand hands to the coarse
        // overview, which is what made a zoomed-in selection blocky.
        assert!(simplify(&ring, 2.0).len() < 3, "RDP alone loses the square");
        assert_eq!(thin(ring.clone(), 2.0), ring, "thinning keeps it");
        assert_eq!(blur_ring(&ring, 2.0), ring, "and has nothing to round off");
    }

    /// The wand's own smoothing. RDP only ever drops vertices, so a traced staircase
    /// thins into a coarser staircase; the Gaussian is what moves the corners.
    #[test]
    fn wand_smoothing_rounds_the_staircase_it_traced() {
        let (w, h) = (24, 24);
        let outline = |f: &dyn Fn(i64, i64) -> bool| {
            let hit: Vec<bool> = (0..w * h)
                .map(|i| f((i % w) as i64, (i / w) as i64))
                .collect();
            let s = hit.iter().position(|&b| b).unwrap();
            let mut comp = vec![false; w * h];
            fill_from(&hit, w, h, s, &mut comp);
            trace(&comp, w, h, comp.iter().position(|&b| b).unwrap())
        };
        let len = |p: &[egui::Pos2]| -> f32 {
            (0..p.len())
                .map(|i| (p[(i + 1) % p.len()] - p[i]).length())
                .sum()
        };

        // a disc, which is what a cell looks like: its outline is a staircase all the
        // way round, where one along a diagonal is a staircase RDP alone can flatten
        let ring = outline(&|x, y| (x - 12).pow(2) + (y - 12).pow(2) <= 64);
        assert_eq!(blur_ring(&ring, 0.0), ring, "the slider's 0 is a no-op");
        let soft = blur_ring(&ring, 2.0);
        // a traced disc is 4*2R of axis-aligned steps against pi*2R for the circle it
        // approximates, so perimeter is what "blocky" means here and it has to come down
        assert!(
            len(&soft) < 0.85 * len(&ring),
            "the staircase is still there: {} -> {}",
            len(&ring),
            len(&soft)
        );
        // rounded off, not wandered away from
        assert!(
            soft.iter()
                .all(|q| ring.iter().any(|r| (*q - *r).length() < 4.0)),
            "the smoothed ring left the region it traced"
        );

        // the worst case for shrinkage: a five-pixel-wide band, where a plain Gaussian
        // took 12% of the area the size column reports
        let band = outline(&|x, y| (x - y).abs() <= 2 && (4..20).contains(&x));
        let (a0, a1) = (area2(&band).abs(), area2(&blur_ring(&band, 2.0)).abs());
        assert!(
            (a1 - a0).abs() / a0 < 1e-3,
            "the area is restored, not eaten: {} -> {}",
            a0 / 2.0,
            a1 / 2.0
        );
    }

    /// A region that touches itself only diagonally is walked through the same corner
    /// twice. Left as one point it pinches the ring, `ear_clip` finds no ear anywhere
    /// and gives up, and the outline paints perfectly over a fill of giant triangles.
    /// So the ring has to come back with no repeated vertex, and it has to triangulate
    /// completely.
    #[test]
    fn a_diagonal_pinch_still_triangulates() {
        // a C bent round until its two ends meet at one corner, diagonally
        let g = [
            "......", //
            "##....", //
            "#.#...", //
            "###...", //
            "......", //
            "......", //
        ];
        let (w, h) = (6, 6);
        let hit: Vec<bool> = g
            .iter()
            .flat_map(|r| r.bytes().map(|b| b == b'#'))
            .collect();
        let s = hit.iter().position(|&b| b).unwrap();
        let mut comp = vec![false; w * h];
        fill_from(&hit, w, h, s, &mut comp);
        assert_eq!(comp.iter().filter(|&&b| b).count(), 7, "one component");

        let ring = trace(&comp, w, h, s);
        for i in 0..ring.len() {
            for j in i + 1..ring.len() {
                assert!(
                    (ring[i] - ring[j]).length() > 1e-4,
                    "vertices {i} and {j} are the same point: the ring is pinched"
                );
            }
        }
        // ear clipping covers a polygon of n vertices in exactly n-2 triangles, and
        // their areas have to add back up to the ring's
        let tris = ear_clip(&ring);
        assert_eq!(tris.len(), ring.len() - 2, "ear clipping gave up early");
        let covered: f32 = tris
            .iter()
            .map(|&[a, b, c]| {
                let (a, b, c) = (ring[a as usize], ring[b as usize], ring[c as usize]);
                cross(a, b, c).abs() / 2.0
            })
            .sum();
        assert!(
            (covered - area2(&ring).abs() / 2.0).abs() < 1e-3,
            "triangles cover {covered}, ring is {}",
            area2(&ring).abs() / 2.0
        );
    }

    /// `ear_clip` is handed outlines nobody checked — a stroke closed across itself, a
    /// pasted table, a traced region. Whatever it gets, it has to consume the whole
    /// polygon: stopping early leaves a perfect outline over a fill of giant triangles,
    /// which reads as a rendering bug and is not one.
    #[test]
    fn ear_clipping_finishes_whatever_it_is_given() {
        let sq = |v: &[(f32, f32)]| -> Vec<egui::Pos2> {
            v.iter().map(|&(x, y)| egui::pos2(x, y)).collect()
        };
        let covered = |p: &[egui::Pos2]| -> f32 {
            ear_clip(p)
                .iter()
                .map(|&[a, b, c]| cross(p[a as usize], p[b as usize], p[c as usize]).abs() / 2.0)
                .sum()
        };

        // a repeated vertex is a corner with no ear, and one is enough to stall the lot
        let dup = sq(&[(0., 0.), (2., 0.), (2., 0.), (2., 2.), (0., 2.)]);
        assert_eq!(ear_clip(&dup).len(), 2, "the duplicate has to be dropped");
        assert!((covered(&dup) - 4.0).abs() < 1e-3);

        // an outline that crosses itself has no correct filling — but it gets a
        // complete one, both lobes, rather than one lobe and a hole
        let bow = sq(&[(0., 0.), (3., 2.), (3., 0.), (0., 2.)]);
        assert_eq!(ear_clip(&bow).len(), 2, "both lobes, not one");
        assert!(covered(&bow) > 1.0);

        // and the degenerate cases return rather than spin
        assert!(ear_clip(&sq(&[(0., 0.), (1., 1.)])).is_empty());
        assert!(ear_clip(&sq(&[(0., 0.), (0., 0.), (0., 0.), (0., 0.)])).is_empty());
        let line = sq(&[(0., 0.), (1., 0.), (2., 0.), (3., 0.)]);
        assert_eq!(ear_clip(&line).len(), 2, "collinear still terminates");
    }

    /// A pencil stroke is hundreds of samples of a shaky hand. Thinning must not move
    /// the ends or cross the tolerance it was given, and rounding must not either.
    #[test]
    fn smoothing_keeps_the_stroke_it_was_given() {
        let pos = |x: f32, y: f32| egui::pos2(x, y);
        // a straight run with jitter well under the tolerance collapses to its ends
        let jitter: Vec<egui::Pos2> = (0..=20)
            .map(|i| pos(i as f32 * 5.0, if i % 2 == 0 { 0.4 } else { -0.4 }))
            .collect();
        assert_eq!(simplify(&jitter, 1.0), vec![pos(0.0, 0.4), pos(100.0, 0.4)]);
        // a real corner survives it
        let corner = [pos(0.0, 0.0), pos(50.0, 40.0), pos(100.0, 0.0)];
        assert_eq!(simplify(&corner, 1.0).len(), 3);
        // nothing strays further than the tolerance from the line it replaced
        let kept = simplify(&jitter, 1.0);
        for p in &jitter {
            let d = kept
                .windows(2)
                .map(|w| seg_dist(*p, w[0], w[1]))
                .fold(f32::INFINITY, f32::min);
            assert!(d <= 1.0, "{p:?} strayed {d}");
        }

        // Chaikin rounds the corner off but keeps both ends exactly
        let round = chaikin(&corner);
        assert_eq!((round[0], round[round.len() - 1]), (corner[0], corner[2]));
        let angle = |p: &[egui::Pos2]| {
            p.windows(3)
                .map(|w| {
                    let (a, b) = ((w[1] - w[0]).normalized(), (w[2] - w[1]).normalized());
                    (a.x * b.x + a.y * b.y).clamp(-1.0, 1.0).acos()
                })
                .fold(0.0_f32, f32::max)
        };
        assert!(angle(&round) < angle(&corner), "the corner is still sharp");
    }

    /// Sorting the table must not renumber the annotations: the export's `id` is a position
    /// in `anns`, so a sort that touched that list would change what paste gives back.
    #[test]
    fn sorting_the_table_does_not_renumber_the_marks() {
        let dims = [100, 100, 100];
        let (e, vox) = ([10.0, 10.0, 10.0], [0.1, 0.1, 0.1]);
        let mut anns = vec![
            ann(Kind::Rect, vec![[0.5, 0.1, 0.1], [0.5, 0.9, 0.9]], 0), // big
            ann(Kind::Point, vec![[0.2, 0.5, 0.5]], 0),
            ann(Kind::Rect, vec![[0.8, 0.4, 0.4], [0.8, 0.5, 0.5]], 0), // small
        ];
        anns[1].t = 3;
        let before = export(&anns, dims, vox, "µm");

        assert_eq!(
            sort_order(&anns, (0, true), e, dims),
            vec![0, 1, 2],
            "as drawn"
        );
        // by size: the point has none, then the small rectangle, then the big one
        assert_eq!(sort_order(&anns, (3, true), e, dims), vec![1, 2, 0]);
        assert_eq!(sort_order(&anns, (3, false), e, dims), vec![0, 2, 1]);
        // by plane: 0.2, 0.5 and 0.8 of 100
        assert_eq!(sort_order(&anns, (5, true), e, dims), vec![1, 0, 2]);
        assert_eq!(sort_order(&anns, (4, true), e, dims), vec![0, 2, 1], "by t");

        assert_eq!(
            before,
            export(&anns, dims, vox, "µm"),
            "sorting moved an annotation"
        );
    }

    /// A copied document read back is the same annotations, in the same planes.
    #[test]
    fn annotations_round_trip_through_json() {
        let dims = [100, 100, 100]; // (x, y, z)
        let mut src = vec![
            ann(Kind::Point, vec![[0.25, 0.5, 0.75]], 0),
            ann(Kind::Rect, vec![[0.5, 0.1, 0.2], [0.5, 0.3, 0.4]], 0),
        ];
        src[1].text = "cell".into();
        // 0.5 µm voxels in z, 0.36 in y and x — the anisotropy a micron column is for
        let vox = [0.5, 0.36, 0.36];
        let j: serde_json::Value = serde_json::from_str(&export(&src, dims, vox, "µm")).unwrap();
        // one row per vertex: the point, then the rectangle's two corners
        assert_eq!(j.as_array().unwrap().len(), 3);
        assert_eq!(j[0]["shape_type"], "point");
        assert_eq!(j[1]["shape_type"], "rectangle");
        assert_eq!(j[2]["id"], 1);
        assert_eq!(j[2]["vertex"], 1);
        // level-0 pixel index, with the plane axis snapped to its slice
        assert_eq!(
            [&j[0]["t"], &j[0]["z"], &j[0]["y"], &j[0]["x"]],
            [
                &serde_json::json!(0),
                &serde_json::json!(25.0),
                &serde_json::json!(49.5),
                &serde_json::json!(74.5)
            ]
        );
        // and the same point in microns, per dimension
        assert_eq!(j[0]["z_um"], serde_json::json!(25.0 * 0.5));
        assert!(
            (j[0]["y_um"].as_f64().unwrap() - 49.5 * 0.36).abs() < 1e-5,
            "{}",
            j[0]["y_um"]
        );
        // a nanometre store is converted, and one with no physical unit says so
        let nm: serde_json::Value =
            serde_json::from_str(&export(&src, dims, [1000.0, 1.0, 1.0], "nm")).unwrap();
        assert_eq!(nm[0]["z_um"], serde_json::json!(25.0));
        let px: serde_json::Value = serde_json::from_str(&export(&src, dims, vox, "px")).unwrap();
        assert!(px[0]["z_um"].is_null(), "no unit, no micron");

        // the size rides along on every row of its annotation. The rectangle spans 0.2 of
        // 100 voxels in each of y and x — 20 by 20 voxels, at 0.36 µm each.
        assert!(
            j[0]["size"].is_null(),
            "a point is neither a length nor an area"
        );
        let area = 20.0 * 0.36f64 * 20.0 * 0.36;
        for r in [&j[1], &j[2]] {
            assert!(
                (r["size"].as_f64().unwrap() - area).abs() < 1e-3,
                "{}",
                r["size"]
            );
            assert_eq!(r["size_unit"], "µm²");
        }
        // an area is two factors of the conversion, not one
        assert!(
            (nm[1]["size"].as_f64().unwrap() - 20.0 * 20.0 * 1e-6).abs() < 1e-9,
            "{}",
            nm[1]["size"]
        );
        // and with no unit it is still a real number, counted in pixels
        assert_eq!(px[1]["size_unit"], "px²");

        let mut back = vec![];
        assert_eq!(import(&mut back, &j, dims), 2);
        assert_eq!(
            back[1].v.len(),
            2,
            "the rows sharing an id are one annotation"
        );
        // an annotation that comes back off its own plane is an annotation that never draws
        for (a, b) in src.iter().zip(&back) {
            assert!(
                on_plane(b, a.axis, a.t, a.v[0][a.axis], dims),
                "{:?} left its plane: {} -> {}",
                a.kind,
                a.v[0][a.axis],
                b.v[0][a.axis],
            );
        }
        assert_eq!(back[1].text, "cell");
        // the stored channels are premultiplied, so a colour that survives the trip
        // is a colour both halves of it agreed on
        assert_eq!(back[1].col.to_hex(), src[1].col.to_hex());
        assert_eq!(back[1].col.a(), src[1].col.a());
        for (a, b) in src.iter().zip(&back) {
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.axis, b.axis);
            for (p, q) in a.v.iter().zip(&b.v) {
                assert!(
                    p.iter().zip(q).all(|(x, y)| (x - y).abs() < 0.01),
                    "{p:?} {q:?}"
                );
            }
        }
    }
}
