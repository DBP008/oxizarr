//! Byte source: HTTP(S) for remote stores, File System Access API in the browser,
//! plain files natively. One async `get`, three backends.
use std::future::Future;

#[cfg(not(target_arch = "wasm32"))]
pub fn spawn<F: Future<Output = ()> + Send + 'static>(f: F) {
    std::thread::spawn(move || pollster::block_on(f));
}
#[cfg(target_arch = "wasm32")]
pub fn spawn<F: Future<Output = ()> + 'static>(f: F) {
    wasm_bindgen_futures::spawn_local(f);
}

#[derive(Clone)]
pub enum Store {
    Http(String),
    #[cfg(not(target_arch = "wasm32"))]
    Dir(std::path::PathBuf),
    #[cfg(target_arch = "wasm32")]
    Fs(wasm_fs::Dir),
}

impl Store {
    pub fn name(&self) -> String {
        match self {
            Store::Http(u) => u.clone(),
            #[cfg(not(target_arch = "wasm32"))]
            Store::Dir(p) => p.display().to_string(),
            #[cfg(target_arch = "wasm32")]
            Store::Fs(d) => d.name(),
        }
    }

    pub async fn get(&self, key: &str) -> Option<Vec<u8>> {
        match self {
            Store::Http(base) => {
                let url = format!("{}/{}", base.trim_end_matches('/'), key);
                let r = ehttp::fetch_async(ehttp::Request::get(&url)).await.ok()?;
                r.ok.then_some(r.bytes)
            }
            #[cfg(not(target_arch = "wasm32"))]
            Store::Dir(p) => std::fs::read(p.join(key)).ok(),
            #[cfg(target_arch = "wasm32")]
            Store::Fs(d) => d.get(key).await,
        }
    }
}

/// File System Access API. The bindings are behind `--cfg=web_sys_unstable_apis`,
/// set for wasm32 in `.cargo/config.toml`.
#[cfg(target_arch = "wasm32")]
pub mod wasm_fs {
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;
    use web_sys::{FileSystemDirectoryHandle as DirHandle, FileSystemFileHandle as FileHandle};

    #[derive(Clone)]
    pub struct Dir(DirHandle);

    pub fn supported() -> bool {
        web_sys::window()
            .and_then(|w| js_sys::Reflect::get(&w, &"showDirectoryPicker".into()).ok())
            .is_some_and(|v| v.is_function())
    }

    /// Prompts the user for a directory. `None` if they cancel or the API is missing.
    pub async fn pick() -> Option<Dir> {
        let p = web_sys::window()?.show_directory_picker().ok()?;
        JsFuture::from(p).await.ok()?.dyn_into().ok().map(Dir)
    }

    impl Dir {
        pub fn name(&self) -> String {
            self.0.name()
        }

        pub async fn get(&self, key: &str) -> Option<Vec<u8>> {
            let parts: Vec<&str> = key.split('/').filter(|s| !s.is_empty()).collect();
            let (last, dirs) = parts.split_last()?;
            let mut h = self.0.clone();
            for d in dirs {
                h = JsFuture::from(h.get_directory_handle(d))
                    .await
                    .ok()?
                    .dyn_into()
                    .ok()?;
            }
            let fh: FileHandle = JsFuture::from(h.get_file_handle(last))
                .await
                .ok()?
                .dyn_into()
                .ok()?;
            let file: web_sys::File = JsFuture::from(fh.get_file()).await.ok()?.dyn_into().ok()?;
            let buf = JsFuture::from(file.array_buffer()).await.ok()?;
            Some(js_sys::Uint8Array::new(&buf).to_vec())
        }
    }
}

/// Hand control back to the browser if we have been decoding for a while.
///
/// `spawn` on wasm is `spawn_local`: a ROI load runs on the *same* thread that
/// paints, so a few hundred chunks of decode freeze pan and zoom solid. Natively
/// the load is on its own thread and this is a no-op.
#[cfg(target_arch = "wasm32")]
pub async fn breathe() {
    use std::cell::Cell;
    thread_local!(static LAST: Cell<f64> = const { Cell::new(f64::NEG_INFINITY) });
    if now_ms() - LAST.with(|l| l.get()) < 8.0 {
        return;
    }
    let p = js_sys::Promise::new(&mut |res, _| {
        if let Some(w) = web_sys::window() {
            let _ = w.set_timeout_with_callback_and_timeout_and_arguments_0(&res, 0);
        }
    });
    let _ = wasm_bindgen_futures::JsFuture::from(p).await;
    LAST.with(|l| l.set(now_ms()));
}

#[cfg(not(target_arch = "wasm32"))]
pub async fn breathe() {}

/// A monotonic-enough millisecond clock, for timing the loader on both targets.
#[cfg(target_arch = "wasm32")]
pub fn now_ms() -> f64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map_or(0.0, |p| p.now())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn now_ms() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64() * 1e3)
}
