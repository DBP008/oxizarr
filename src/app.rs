use crate::ngff::{self, Channel, Image, Volume};
use crate::render::{Draw, Resources, Uni};
use crate::store::{spawn, Store};
use eframe::egui_wgpu;
use egui::{Color32, RichText, Vec2};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

#[derive(PartialEq, Clone, Copy)]
pub enum Mode {
    Two,
    Ortho,
    Three,
}

enum Msg {
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    Store(Store),
    Image(Box<Result<Image, String>>),
    Volume(Box<Result<Volume, String>>),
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

pub struct App {
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    progress: Arc<AtomicU32>,
    store: Option<Store>,
    img: Option<Image>,
    vol: Option<Arc<Volume>>,
    gen: u64,
    busy: bool,
    status: String,
    url: String,
    level: usize,
    t: usize,
    playing: bool,
    mode: Mode,
    /// Crosshair position, normalised, in z / y / x order.
    cross: [f32; 3],
    views: [View; 3],
    cam: (f32, f32, f32), // yaw, pitch, distance
    gamma: f32,
    steps: i32,
    backend: String,
    max_3d: usize,
    /// Quantisation range locked in by the first volume of the current image.
    norm: Option<Vec<(f32, f32)>>,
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
        let (tx, rx) = channel();
        #[allow(unused_mut)]
        let mut app = App {
            tx,
            rx,
            progress: Arc::new(AtomicU32::new(0)),
            store: None,
            img: None,
            vol: None,
            gen: 0,
            busy: false,
            status: "Open a dataset to start.".into(),
            url: "https://uk1s3.embassy.ebi.ac.uk/idr/zarr/v0.4/idr0062A/6001240.zarr".into(),
            level: 0,
            t: 0,
            playing: false,
            mode: Mode::Two,
            cross: [0.5, 0.5, 0.5],
            views: [View::default(); 3],
            cam: (0.7, 0.4, 2.5),
            gamma: 1.0,
            steps: 192,
            backend,
            max_3d,
            norm: None,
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

    /// Finest level that fits the GPU's 3D texture limit and a ~32 M voxel budget.
    fn best_level(&self, img: &Image) -> usize {
        (0..img.levels.len())
            .find(|&i| {
                let (x, y, z, c) = (
                    img.len_of(i, "x"),
                    img.len_of(i, "y"),
                    img.len_of(i, "z"),
                    img.len_of(i, "c"),
                );
                x <= self.max_3d
                    && y <= self.max_3d
                    && z * c <= self.max_3d
                    && x * y * z * c <= 32 << 20
            })
            .unwrap_or(img.levels.len() - 1)
    }

    fn open(&mut self, store: Store, ctx: &egui::Context) {
        self.status = format!("Reading {}…", store.name());
        self.store = Some(store.clone());
        self.img = None;
        self.vol = None;
        self.norm = None;
        self.busy = true;
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        spawn(async move {
            let r = ngff::load_image(&store).await;
            let _ = tx.send(Msg::Image(Box::new(r)));
            ctx.request_repaint();
        });
    }

    fn load_volume(&mut self, ctx: &egui::Context) {
        let (Some(store), Some(img)) = (self.store.clone(), self.img.clone()) else {
            return;
        };
        self.busy = true;
        self.progress.store(0, Ordering::Relaxed);
        let (tx, ctx, p) = (self.tx.clone(), ctx.clone(), self.progress.clone());
        let (level, t) = (self.level, self.t);
        let norm = self.norm.clone();
        spawn(async move {
            let r = ngff::load_volume(&store, &img, level, t, norm.as_deref(), &p).await;
            let _ = tx.send(Msg::Volume(Box::new(r)));
            ctx.request_repaint();
        });
    }

    fn poll(&mut self, ctx: &egui::Context) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Store(s) => self.open(s, ctx),
                Msg::Image(r) => match *r {
                    Ok(img) => {
                        self.status = format!(
                            "{} · {} level(s) · axes {} · voxel {:.3}×{:.3}×{:.3} {}",
                            if img.name.is_empty() {
                                "image"
                            } else {
                                &img.name
                            },
                            img.levels.len(),
                            img.axes.join(""),
                            img.voxel(0)[2],
                            img.voxel(0)[1],
                            img.voxel(0)[0],
                            img.unit(),
                        );
                        self.level = self.best_level(&img);
                        self.t = 0;
                        self.mode = if img.len_of(self.level, "z") > 1 {
                            Mode::Ortho
                        } else {
                            Mode::Two
                        };
                        self.img = Some(img);
                        self.load_volume(ctx);
                    }
                    Err(e) => {
                        self.busy = false;
                        self.status = format!("Error: {e}");
                    }
                },
                Msg::Volume(r) => {
                    self.busy = false;
                    match *r {
                        Ok(v)
                            if v.dims.iter().any(|d| *d > self.max_3d)
                                || v.dims[2] * v.nc > self.max_3d =>
                        {
                            self.status = format!(
                                "Level {} is {}×{}×{} with {} channels — over this GPU's 3D texture limit of {}. Pick a coarser level.",
                                self.level, v.dims[0], v.dims[1], v.dims[2], v.nc, self.max_3d
                            );
                        }
                        Ok(v) => {
                            let first = self.norm.is_none();
                            self.norm = Some(v.range.clone());
                            if let (true, Some(img)) = (first, self.img.as_mut()) {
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
                            self.gen += 1;
                            self.vol = Some(Arc::new(v));
                        }
                        Err(e) => self.status = format!("Error: {e}"),
                    }
                }
            }
        }
    }

    /// Physical extent (x, y, z) of the current volume, in scale units.
    fn extent(&self) -> [f32; 3] {
        let (Some(img), Some(v)) = (&self.img, &self.vol) else {
            return [1.0; 3];
        };
        let s = img.voxel(self.level); // z, y, x
        [
            v.dims[0] as f32 * s[2],
            v.dims[1] as f32 * s[1],
            v.dims[2] as f32 * s[0],
        ]
    }

    fn base_uni(&self) -> Uni {
        let mut u = Uni {
            dims: [1.0, 1.0, 1.0, self.gamma],
            ..Default::default()
        };
        if let Some(v) = &self.vol {
            u.dims = [
                v.dims[0] as f32,
                v.dims[1] as f32,
                v.dims[2] as f32,
                self.gamma,
            ];
            u.p0[2] = v.nc as f32;
        }
        u.p0[3] = self.steps as f32;
        if let (Some(img), Some(v)) = (&self.img, &self.vol) {
            for (i, c) in img.channels.iter().enumerate().take(v.nc) {
                let (lo, hi) = v.range[i];
                let n = |x: f32| ((x - lo) / (hi - lo).max(1e-9)).clamp(0.0, 1.0);
                u.color[i] = [c.color[0], c.color[1], c.color[2], c.on as u8 as f32];
                u.win[i] = [n(c.lo), n(c.hi), 0.0, 0.0];
            }
        }
        u
    }

    /// One slice viewport. `axis`: 0 = z-normal (xy), 1 = y-normal (xz), 2 = x-normal (yz).
    fn slice(&mut self, ui: &mut egui::Ui, axis: usize, size: Vec2) {
        let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
        if self.vol.is_none() || rect.width() < 1.0 || rect.height() < 1.0 {
            return;
        }
        let e = self.extent();
        let (w, h) = match axis {
            0 => (e[0], e[1]),
            1 => (e[0], e[2]),
            _ => (e[1], e[2]),
        };
        let (rw, rh) = (rect.width(), rect.height());
        let v = &mut self.views[axis];
        if resp.hovered() {
            let sc = ui.input(|i| i.smooth_scroll_delta.y);
            if sc != 0.0 {
                v.zoom = (v.zoom * (sc * 0.002).exp()).clamp(0.1, 200.0);
            }
        }
        // units-per-pixel that fits the plane, then the zoom on top
        let upp = (w / rw).max(h / rh) / v.zoom;
        if resp.dragged() {
            let d = resp.drag_delta();
            v.c[0] -= d.x * upp / w.max(1e-6);
            v.c[1] -= d.y * upp / h.max(1e-6);
        }
        let scale = [rw * upp / w.max(1e-6), rh * upp / h.max(1e-6)];
        let off = [v.c[0] - scale[0] / 2.0, v.c[1] - scale[1] / 2.0];

        if resp.clicked() {
            if let Some(p) = resp.interact_pointer_pos() {
                let q = [
                    off[0] + (p.x - rect.left()) / rw * scale[0],
                    off[1] + (p.y - rect.top()) / rh * scale[1],
                ];
                // map the in-plane click back onto the two crosshair axes (z, y, x)
                let (a, b) = match axis {
                    0 => (2, 1),
                    1 => (2, 0),
                    _ => (1, 0),
                };
                self.cross[a] = q[0].clamp(0.0, 1.0);
                self.cross[b] = q[1].clamp(0.0, 1.0);
            }
        }

        let mut u = self.base_uni();
        u.p0[0] = axis as f32;
        u.p0[1] = self.cross[axis];
        u.p1 = [off[0], off[1], scale[0], scale[1]];
        let slot = axis as u64;
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            Draw {
                slot,
                uni: u,
                volume: self.vol.clone().map(|v| (self.gen, v)),
            },
        ));
        // crosshair for the two in-plane axes
        let (ha, va) = match axis {
            0 => (2, 1),
            1 => (2, 0),
            _ => (1, 0),
        };
        let stroke = egui::Stroke::new(1.0_f32, Color32::from_gray(120));
        let x = rect.left() + (self.cross[ha] - off[0]) / scale[0] * rw;
        let y = rect.top() + (self.cross[va] - off[1]) / scale[1] * rh;
        if rect.x_range().contains(x) {
            ui.painter().vline(x, rect.y_range(), stroke);
        }
        if rect.y_range().contains(y) {
            ui.painter().hline(rect.x_range(), y, stroke);
        }
        let label = ["XY", "XZ", "YZ"][axis];
        ui.painter().text(
            rect.left_top() + Vec2::new(6.0, 4.0),
            egui::Align2::LEFT_TOP,
            format!("{label}  ×{:.1}", self.views[axis].zoom),
            egui::FontId::monospace(11.0),
            Color32::from_gray(180),
        );
    }

    fn volume_view(&mut self, ui: &mut egui::Ui, size: Vec2) {
        let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::drag());
        if self.vol.is_none() || rect.width() < 1.0 {
            return;
        }
        if resp.dragged() {
            let d = resp.drag_delta();
            self.cam.0 -= d.x * 0.01;
            self.cam.1 = (self.cam.1 + d.y * 0.01).clamp(-1.5, 1.5);
        }
        if resp.hovered() {
            let sc = ui.input(|i| i.smooth_scroll_delta.y);
            self.cam.2 = (self.cam.2 * (-sc * 0.002).exp()).clamp(0.6, 20.0);
        }
        let e = self.extent();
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

        let mut u = self.base_uni();
        u.cam = [eye.x, eye.y, eye.z, 1.0];
        u.inv_vp = inv.to_cols_array_2d();
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            Draw {
                slot: 3,
                uni: u,
                volume: self.vol.clone().map(|v| (self.gen, v)),
            },
        ));
        ui.painter().text(
            rect.left_top() + Vec2::new(6.0, 4.0),
            egui::Align2::LEFT_TOP,
            "3D MIP — drag to orbit, scroll to zoom",
            egui::FontId::monospace(11.0),
            Color32::from_gray(180),
        );
    }

    fn side_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("OME-NGFF viewer");
        ui.label(
            RichText::new(&self.backend)
                .small()
                .color(Color32::from_gray(150)),
        );
        compat_note(ui);
        ui.separator();

        ui.label("Remote store (http/s3 https URL)");
        ui.add(egui::TextEdit::singleline(&mut self.url).desired_width(f32::INFINITY));
        ui.horizontal(|ui| {
            if ui.button("Open remote").clicked() && !self.url.is_empty() {
                let s = local_or_http(&self.url);
                self.open(s, ctx);
            }
            open_local_button(ui, &self.tx, ctx);
        });
        ui.separator();
        ui.label(RichText::new(&self.status).small());
        if self.busy {
            let p = self.progress.load(Ordering::Relaxed) as f32 / 100.0;
            ui.add(
                egui::ProgressBar::new(p)
                    .desired_height(6.0)
                    .show_percentage(),
            );
        }

        let Some(img) = self.img.clone() else { return };
        ui.separator();

        let mut reload = false;
        if img.levels.len() > 1 {
            ui.horizontal(|ui| {
                ui.label("Level");
                let old = self.level;
                egui::ComboBox::from_id_salt("lvl")
                    .selected_text(format!(
                        "{} ({}px)",
                        self.level,
                        img.len_of(self.level, "x")
                    ))
                    .show_ui(ui, |ui| {
                        for i in 0..img.levels.len() {
                            ui.selectable_value(
                                &mut self.level,
                                i,
                                format!("{i} — {}×{}", img.len_of(i, "x"), img.len_of(i, "y")),
                            );
                        }
                    });
                reload |= old != self.level;
            });
        }

        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.mode, Mode::Two, "2D");
            ui.selectable_value(&mut self.mode, Mode::Ortho, "Ortho");
            ui.selectable_value(&mut self.mode, Mode::Three, "3D");
        });

        let nz = img.len_of(self.level, "z");
        if nz > 1 {
            let mut z = (self.cross[0] * nz as f32)
                .floor()
                .clamp(0.0, nz as f32 - 1.0);
            if ui
                .add(
                    egui::Slider::new(&mut z, 0.0..=(nz - 1) as f32)
                        .text("z")
                        .step_by(1.0),
                )
                .changed()
            {
                self.cross[0] = (z + 0.5) / nz as f32;
            }
        }

        let nt = img.len_of(self.level, "t");
        if nt > 1 {
            ui.horizontal(|ui| {
                let mut t = self.t;
                if ui
                    .add(egui::Slider::new(&mut t, 0..=nt - 1).text("t"))
                    .changed()
                {
                    self.t = t;
                    reload = true;
                }
                if ui.selectable_label(self.playing, "▶").clicked() {
                    self.playing = !self.playing;
                }
            });
            if self.playing && !self.busy {
                self.t = (self.t + 1) % nt;
                reload = true;
                ctx.request_repaint();
            }
        }

        ui.separator();
        ui.horizontal(|ui| {
            ui.label("Gamma");
            ui.add(egui::Slider::new(&mut self.gamma, 0.2..=3.0).logarithmic(true));
        });
        if self.mode == Mode::Three {
            ui.horizontal(|ui| {
                ui.label("Steps");
                ui.add(egui::Slider::new(&mut self.steps, 32..=512));
            });
        }

        ui.separator();
        ui.label(RichText::new("Channels").strong());
        let nc = self.vol.as_ref().map_or(img.channels.len(), |v| v.nc);
        egui::ScrollArea::vertical().show(ui, |ui| {
            let Some(im) = &mut self.img else { return };
            for c in im.channels.iter_mut().take(nc) {
                channel_ui(ui, c);
            }
        });

        if reload {
            self.load_volume(ctx);
        }
    }
}

fn channel_ui(ui: &mut egui::Ui, c: &mut Channel) {
    ui.horizontal(|ui| {
        ui.checkbox(&mut c.on, "");
        ui.color_edit_button_rgb(&mut c.color);
        ui.label(RichText::new(&c.label).small());
    });
    let (a, b) = (c.dmin, c.dmax.max(c.dmin + 1e-6));
    ui.add(
        egui::Slider::new(&mut c.lo, a..=b)
            .text("lo")
            .custom_formatter(|v, _| fmt(v)),
    );
    ui.add(
        egui::Slider::new(&mut c.hi, a..=b)
            .text("hi")
            .custom_formatter(|v, _| fmt(v)),
    );
    if c.hi < c.lo {
        c.hi = c.lo;
    }
    ui.add_space(4.0);
}

fn fmt(v: f64) -> String {
    if v != 0.0 && (v.abs() < 0.01 || v.abs() >= 1e5) {
        format!("{v:.2e}")
    } else {
        format!("{v:.3}")
    }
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
                let _ = tx.send(Msg::Store(Store::Fs(d)));
                ctx.request_repaint();
            }
        });
    }
}
#[cfg(not(target_arch = "wasm32"))]
fn open_local_button(ui: &mut egui::Ui, _: &Sender<Msg>, _: &egui::Context) {
    ui.label(RichText::new("(native: type a path above)").small());
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _f: &mut eframe::Frame) {
        self.poll(ctx);
        egui::SidePanel::left("side")
            .default_width(280.0)
            .show(ctx, |ui| self.side_panel(ui, ctx));
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::BLACK))
            .show(ctx, |ui| {
                let s = ui.available_size();
                if self.vol.is_none() {
                    ui.centered_and_justified(|ui| ui.label("no image loaded"));
                    return;
                }
                match self.mode {
                    Mode::Two => self.slice(ui, 0, s),
                    Mode::Three => self.volume_view(ui, s),
                    Mode::Ortho => {
                        ui.spacing_mut().item_spacing = Vec2::splat(2.0);
                        let h = (s - Vec2::splat(2.0)) / 2.0;
                        ui.horizontal(|ui| {
                            self.slice(ui, 0, h);
                            self.slice(ui, 2, h);
                        });
                        ui.horizontal(|ui| {
                            self.slice(ui, 1, h);
                            self.volume_view(ui, h);
                        });
                    }
                }
            });
    }
}
