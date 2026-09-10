//! egui paint callback that draws the volume with a single wgsl pipeline.
use crate::ngff::{Volume, MAX_CHANNELS};
use eframe::egui_wgpu::{self, wgpu};
use std::sync::Arc;

/// One uniform block per viewport, addressed with a dynamic offset: four viewports
/// (three slices and the volume) for each of up to `TILES` images on screen.
pub const VIEWS: u64 = 4;
pub const TILES: u64 = 16;
const SLOTS: u64 = VIEWS * TILES;
const STRIDE: u64 = 1024;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uni {
    pub inv_vp: [[f32; 4]; 4],
    pub cam: [f32; 4],
    pub p0: [f32; 4],
    pub p1: [f32; 4],
    pub base: [f32; 4],
    pub det: [f32; 4],
    pub dmin: [f32; 4],
    pub dmax: [f32; 4],
    /// Base box lower/upper corner, in 0..1 of the image. The base is the whole
    /// image in 3D and Ortho, but only the z slab in view in 2D.
    pub bmin: [f32; 4],
    pub bmax: [f32; 4],
    /// x: overlay opacity, y: 1 when this pass is drawn over another image.
    pub misc: [f32; 4],
    pub color: [[f32; 4]; MAX_CHANNELS],
    pub win: [[f32; 4]; MAX_CHANNELS],
}

impl Default for Uni {
    fn default() -> Self {
        Self {
            inv_vp: glam::Mat4::IDENTITY.to_cols_array_2d(),
            cam: [0.0; 4],
            p0: [0.0, 0.5, 1.0, 128.0],
            p1: [0.0, 0.0, 1.0, 1.0],
            base: [1.0, 1.0, 1.0, 1.0],
            det: [1.0, 1.0, 1.0, 0.0],
            dmin: [0.0; 4],
            dmax: [0.0; 4],
            bmin: [0.0; 4],
            bmax: [1.0, 1.0, 1.0, 0.0],
            misc: [1.0, 0.0, 0.0, 0.0],
            color: [[1.0; 4]; MAX_CHANNELS],
            win: [[0.0, 1.0, 0.0, 0.0]; MAX_CHANNELS],
        }
    }
}

/// A view onto one uploaded volume, plus the generation that produced it.
/// The view keeps the texture alive, so it is all we need to hold.
struct Slot {
    view: wgpu::TextureView,
    gen: u64,
}

/// The two volumes bound while drawing one image, and the bind group that names them.
#[derive(Default)]
struct Bound {
    base: Option<Slot>,
    detail: Option<Slot>,
    bind: Option<wgpu::BindGroup>,
}

pub struct Resources {
    pipeline: wgpu::RenderPipeline,
    /// Same pipeline with alpha blending, for drawing one image over another.
    blend: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uni: wgpu::Buffer,
    /// Textures per open image, keyed by document id.
    docs: std::collections::HashMap<u64, Bound>,
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, v: &Volume, gen: u64) -> Slot {
    let size = wgpu::Extent3d {
        width: v.roi.size[0] as u32,
        height: v.roi.size[1] as u32,
        depth_or_array_layers: (v.roi.size[2] * v.nc) as u32,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("volume"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        tex.as_image_copy(),
        &v.data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.width),
            rows_per_image: Some(size.height),
        },
        size,
    );
    Slot {
        view: tex.create_view(&Default::default()),
        gen,
    }
}

impl Resources {
    pub fn new(device: &wgpu::Device, target: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<Uni>() as u64),
                    },
                    count: None,
                },
                tex_entry(1),
                tex_entry(2),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let make = |label, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        let pipeline = make("volume", None);
        let blend = make("volume overlay", Some(wgpu::BlendState::ALPHA_BLENDING));
        let uni = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uni"),
            size: STRIDE * SLOTS,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Resources {
            pipeline,
            blend,
            layout,
            uni,
            docs: Default::default(),
        }
    }

    /// Forgets the textures of images that are no longer open.
    pub fn retain(&mut self, alive: &[u64]) {
        self.docs.retain(|id, _| alive.contains(id));
    }

    fn rebind(&mut self, id: u64, device: &wgpu::Device) {
        let layout = &self.layout;
        let uni = &self.uni;
        let Some(d) = self.docs.get_mut(&id) else {
            return;
        };
        let (Some(base), Some(detail)) = (&d.base, &d.detail) else {
            return;
        };
        d.bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: uni,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<Uni>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&base.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&detail.view),
                },
            ],
        }));
    }
}

pub struct Draw {
    /// Which image this viewport belongs to, and which uniform slot it uses.
    pub doc: u64,
    pub slot: u64,
    /// Blend over what is already there instead of replacing it.
    pub over: bool,
    pub uni: Uni,
    /// `(generation, volume)` for the whole-image and the detail texture. The
    /// generation tells the renderer when a re-upload is needed.
    pub base: Option<(u64, Arc<Volume>)>,
    pub detail: Option<(u64, Arc<Volume>)>,
}

impl egui_wgpu::CallbackTrait for Draw {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        _enc: &mut wgpu::CommandEncoder,
        res: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(r) = res.get_mut::<Resources>() else {
            return vec![];
        };
        let mut dirty = false;
        let d = r.docs.entry(self.doc).or_default();
        for (want, is_base) in [(&self.base, true), (&self.detail, false)] {
            let Some((gen, v)) = want else { continue };
            let slot = if is_base { &d.base } else { &d.detail };
            if slot.as_ref().is_some_and(|s| s.gen == *gen) {
                continue;
            }
            let s = upload(device, queue, v, *gen);
            if is_base {
                d.base = Some(s);
            } else {
                d.detail = Some(s);
            }
            dirty = true;
        }
        // the detail binding must always exist; point it at the base until one loads
        if d.detail.is_none() && d.base.is_some() {
            if let Some((gen, v)) = &self.base {
                d.detail = Some(upload(device, queue, v, u64::MAX - *gen));
                dirty = true;
            }
        }
        if dirty || d.bind.is_none() {
            r.rebind(self.doc, device);
        }
        queue.write_buffer(&r.uni, self.slot * STRIDE, bytemuck::bytes_of(&self.uni));
        vec![]
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        rp: &mut wgpu::RenderPass<'static>,
        res: &egui_wgpu::CallbackResources,
    ) {
        let Some(r) = res.get::<Resources>() else {
            return;
        };
        let Some(bind) = r.docs.get(&self.doc).and_then(|d| d.bind.as_ref()) else {
            return;
        };
        rp.set_pipeline(if self.over { &r.blend } else { &r.pipeline });
        rp.set_bind_group(0, bind, &[(self.slot * STRIDE) as u32]);
        rp.draw(0..3, 0..1);
    }
}
