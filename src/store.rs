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

/// File System Access API through raw JS reflection: web-sys' bindings for it are
/// still behind `web_sys_unstable_apis`, and this is smaller than the build flag.
#[cfg(target_arch = "wasm32")]
pub mod wasm_fs {
    use wasm_bindgen::{JsCast, JsValue};
    use wasm_bindgen_futures::JsFuture;

    #[derive(Clone)]
    pub struct Dir(JsValue);

    async fn call(obj: &JsValue, method: &str, arg: Option<&JsValue>) -> Result<JsValue, JsValue> {
        let f: js_sys::Function = js_sys::Reflect::get(obj, &method.into())?.dyn_into()?;
        let p = match arg {
            Some(a) => f.call1(obj, a)?,
            None => f.call0(obj)?,
        };
        JsFuture::from(js_sys::Promise::from(p)).await
    }

    pub fn supported() -> bool {
        web_sys::window()
            .and_then(|w| js_sys::Reflect::get(&w, &"showDirectoryPicker".into()).ok())
            .is_some_and(|v| v.is_function())
    }

    /// Prompts the user for a directory. `None` if they cancel or the API is missing.
    pub async fn pick() -> Option<Dir> {
        let w = web_sys::window()?;
        call(&w, "showDirectoryPicker", None).await.ok().map(Dir)
    }

    impl Dir {
        pub fn name(&self) -> String {
            js_sys::Reflect::get(&self.0, &"name".into())
                .ok()
                .and_then(|v| v.as_string())
                .unwrap_or_default()
        }

        pub async fn get(&self, key: &str) -> Option<Vec<u8>> {
            let mut h = self.0.clone();
            let parts: Vec<&str> = key.split('/').filter(|s| !s.is_empty()).collect();
            let (last, dirs) = parts.split_last()?;
            for d in dirs {
                h = call(&h, "getDirectoryHandle", Some(&(*d).into()))
                    .await
                    .ok()?;
            }
            let fh = call(&h, "getFileHandle", Some(&(*last).into()))
                .await
                .ok()?;
            let file = call(&fh, "getFile", None).await.ok()?;
            let buf = call(&file, "arrayBuffer", None).await.ok()?;
            Some(js_sys::Uint8Array::new(&buf).to_vec())
        }
    }
}
