//! egui paint callback that draws the volume with a single wgsl pipeline.
use crate::ngff::{Volume, MAX_CHANNELS};
use eframe::egui_wgpu::{self, wgpu};
use std::sync::Arc;

/// One uniform block per viewport, addressed with a dynamic offset.
const SLOTS: u64 = 4;
const STRIDE: u64 = 1024;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uni {
    pub inv_vp: [[f32; 4]; 4],
    pub cam: [f32; 4],
    pub p0: [f32; 4],
    pub p1: [f32; 4],
    pub dims: [f32; 4],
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
            dims: [1.0, 1.0, 1.0, 1.0],
            color: [[1.0; 4]; MAX_CHANNELS],
            win: [[0.0, 1.0, 0.0, 0.0]; MAX_CHANNELS],
        }
    }
}

pub struct Resources {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uni: wgpu::Buffer,
    tex: Option<(wgpu::Texture, wgpu::BindGroup)>,
    gen: u64,
}

impl Resources {
    pub fn new(device: &wgpu::Device, target: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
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
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("volume"),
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
                targets: &[Some(target.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let uni = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uni"),
            size: STRIDE * SLOTS,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Resources {
            pipeline,
            layout,
            uni,
            tex: None,
            gen: 0,
        }
    }

    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, v: &Volume) {
        let size = wgpu::Extent3d {
            width: v.dims[0] as u32,
            height: v.dims[1] as u32,
            depth_or_array_layers: (v.dims[2] * v.nc) as u32,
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
        let view = tex.create_view(&Default::default());
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.uni,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<Uni>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        self.tex = Some((tex, bind));
    }
}

pub struct Draw {
    pub slot: u64,
    pub uni: Uni,
    /// Set only when the volume changed; `gen` identifies it.
    pub volume: Option<(u64, Arc<Volume>)>,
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
        if let Some((gen, v)) = &self.volume {
            if r.gen != *gen || r.tex.is_none() {
                r.gen = *gen;
                r.upload(device, queue, v);
            }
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
        let Some((_, bind)) = &r.tex else { return };
        rp.set_pipeline(&r.pipeline);
        rp.set_bind_group(0, bind, &[(self.slot * STRIDE) as u32]);
        rp.draw(0..3, 0..1);
    }
}
