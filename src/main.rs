mod app;
mod codec;
mod ngff;
mod render;
mod store;
mod zarr;

/// eframe defaults to WebGL2 baseline limits, which cap 3D textures at 256 voxels.
/// Ask for whatever the adapter actually supports instead.
fn wgpu_options() -> eframe::egui_wgpu::WgpuConfiguration {
    use eframe::egui_wgpu::{wgpu, WgpuSetup, WgpuSetupCreateNew};
    let setup = WgpuSetupCreateNew {
        device_descriptor: std::sync::Arc::new(|a: &wgpu::Adapter| wgpu::DeviceDescriptor {
            label: Some("ome-ngff-viewer"),
            required_features: wgpu::Features::empty(),
            required_limits: a.limits(),
            ..Default::default()
        }),
        ..Default::default()
    };
    eframe::egui_wgpu::WgpuConfiguration {
        wgpu_setup: WgpuSetup::CreateNew(setup),
        ..Default::default()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result<()> {
    env_logger::init();
    eframe::run_native(
        "OME-NGFF viewer",
        eframe::NativeOptions {
            renderer: eframe::Renderer::Wgpu,
            wgpu_options: wgpu_options(),
            ..Default::default()
        },
        Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::wasm_bindgen::JsCast as _;
    console_error_panic_hook::set_once();
    wasm_bindgen_futures::spawn_local(async {
        let canvas = web_sys::window()
            .unwrap()
            .document()
            .unwrap()
            .get_element_by_id("canvas")
            .unwrap()
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .unwrap();
        eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions {
                    wgpu_options: wgpu_options(),
                    ..Default::default()
                },
                Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
            )
            .await
            .expect("failed to start eframe");
    });
}
