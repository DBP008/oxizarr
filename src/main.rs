mod app;
mod codec;
mod export;
mod ngff;
mod render;
mod store;
mod tiff;
mod zarr;

/// eframe defaults to WebGL2 baseline limits, which cap 3D textures at 256 voxels.
/// Ask for whatever the adapter actually supports instead.
fn wgpu_options() -> eframe::egui_wgpu::WgpuConfiguration {
    use eframe::egui_wgpu::{wgpu, WgpuSetup, WgpuSetupCreateNew};
    let setup = WgpuSetupCreateNew {
        device_descriptor: std::sync::Arc::new(|a: &wgpu::Adapter| wgpu::DeviceDescriptor {
            label: Some("oxizarr"),
            required_features: wgpu::Features::empty(),
            required_limits: a.limits(),
            ..Default::default()
        }),
        ..WgpuSetupCreateNew::without_display_handle()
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
        "oxizarr",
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
        let doc = web_sys::window().unwrap().document().unwrap();
        let canvas = doc
            .get_element_by_id("canvas")
            .unwrap()
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .unwrap();
        let boot = doc.get_element_by_id("boot");
        let started = eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions {
                    wgpu_options: wgpu_options(),
                    ..Default::default()
                },
                Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
            )
            .await;
        // The splash comes down when there is something behind it, not on a timer.
        // A failed start is the one case where it has to stay: the canvas is blank
        // and the panic hook only reaches the console.
        match (started, boot) {
            (Ok(_), Some(b)) => b.remove(),
            (Err(e), Some(b)) => b.set_text_content(Some(&format!("failed to start: {e:?}"))),
            // no splash to write into: the console hook is all that is left
            (Err(e), None) => panic!("failed to start eframe: {e:?}"),
            (Ok(_), None) => {}
        }
    });
}
