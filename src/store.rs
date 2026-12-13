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

fn url(base: &str, key: &str) -> String {
    format!("{}/{}", base.trim_end_matches('/'), key)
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

    /// Reads part of an object; `off` counts from the end when negative.
    ///
    /// `None` if the range could not be served — a store that ignores `Range`, a
    /// missing object — and the caller falls back to reading the whole thing.
    pub async fn get_range(&self, key: &str, off: i64, len: usize) -> Option<Vec<u8>> {
        match self {
            Store::Http(base) => {
                let mut req = ehttp::Request::get(url(base, key));
                req.headers.insert(
                    "Range",
                    if off < 0 {
                        format!("bytes=-{}", -off)
                    } else {
                        format!("bytes={off}-{}", off as usize + len - 1)
                    },
                );
                let r = ehttp::fetch_async(req).await.ok()?;
                // 200 means the server ignored the header and sent the whole object
                (r.status == 206 && r.bytes.len() == len).then_some(r.bytes)
            }
            #[cfg(not(target_arch = "wasm32"))]
            Store::Dir(p) => {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = std::fs::File::open(p.join(key)).ok()?;
                f.seek(if off < 0 {
                    SeekFrom::End(off)
                } else {
                    SeekFrom::Start(off as u64)
                })
                .ok()?;
                let mut buf = vec![0u8; len];
                f.read_exact(&mut buf).ok()?;
                Some(buf)
            }
            #[cfg(target_arch = "wasm32")]
            Store::Fs(d) => d.get_range(key, off, len).await,
        }
    }

    pub async fn get(&self, key: &str) -> Option<Vec<u8>> {
        match self {
            Store::Http(base) => {
                let r = ehttp::fetch_async(ehttp::Request::get(url(base, key)))
                    .await
                    .ok()?;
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
            let file = self.file(key).await?;
            let buf = JsFuture::from(file.array_buffer()).await.ok()?;
            Some(js_sys::Uint8Array::new(&buf).to_vec())
        }

        /// `off` counts from the end when negative, as in `Store::get_range`.
        pub async fn get_range(&self, key: &str, off: i64, len: usize) -> Option<Vec<u8>> {
            let file = self.file(key).await?;
            let start = if off < 0 {
                file.size() + off as f64
            } else {
                off as f64
            };
            let blob = file
                .slice_with_f64_and_f64(start, start + len as f64)
                .ok()?;
            let buf = JsFuture::from(blob.array_buffer()).await.ok()?;
            let v = js_sys::Uint8Array::new(&buf).to_vec();
            (v.len() == len).then_some(v)
        }

        async fn file(&self, key: &str) -> Option<web_sys::File> {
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
            JsFuture::from(fh.get_file()).await.ok()?.dyn_into().ok()
        }
    }
}

/// Where an export goes, written front to back a piece at a time.
///
/// Natively a file in the working directory. In the browser (Chrome/Edge), a file in
/// a folder the user picks once per session (`export_dir`), written as it streams —
/// one picker for however many files an export makes, where a save dialog per file
/// would ask seven times for an Ortho export, and lose the click after the first.
/// Without that API, bytes held in memory and handed out as a download.
pub enum Sink {
    #[cfg(not(target_arch = "wasm32"))]
    File(std::io::BufWriter<std::fs::File>, String),
    #[cfg(target_arch = "wasm32")]
    Stream(web_sys::FileSystemWritableFileStream, String),
    #[cfg(target_arch = "wasm32")]
    Mem(Vec<u8>, String),
}

#[cfg(target_arch = "wasm32")]
thread_local!(static EXPORT_DIR: std::cell::RefCell<Option<web_sys::FileSystemDirectoryHandle>> =
    const { std::cell::RefCell::new(None) });
#[cfg(target_arch = "wasm32")]
thread_local!(static TO_DIR: std::cell::Cell<bool> = const { std::cell::Cell::new(true) });

/// Can an export stream to disk? Natively always; in the browser only with the File
/// System Access API.
pub fn can_stream() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        wasm_fs::supported()
    }
    #[cfg(not(target_arch = "wasm32"))]
    true
}

/// Asks for the folder exports stream into, the first time only. `false` if the
/// user cancelled it, or `folder` is off — then this export downloads instead.
/// A no-op natively.
pub async fn export_dir(folder: bool) -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        use wasm_bindgen::JsCast;
        TO_DIR.set(folder);
        if !folder || !can_stream() {
            return false;
        }
        if EXPORT_DIR.with(|d| d.borrow().is_some()) {
            return true;
        }
        let Some(w) = web_sys::window() else {
            return false;
        };
        let o = web_sys::DirectoryPickerOptions::new();
        o.set_id("oxizarr-export");
        o.set_mode(web_sys::FileSystemPermissionMode::Readwrite);
        let Ok(p) = w.show_directory_picker_with_options(&o) else {
            return false;
        };
        let Ok(h) = wasm_bindgen_futures::JsFuture::from(p).await else {
            return false;
        };
        let Ok(h) = h.dyn_into::<web_sys::FileSystemDirectoryHandle>() else {
            return false;
        };
        EXPORT_DIR.with(|d| *d.borrow_mut() = Some(h));
        true
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = folder;
        true
    }
}

impl Sink {
    pub async fn open(name: &str) -> Result<Sink, String> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let f = std::fs::File::create(name).map_err(|e| format!("{name}: {e}"))?;
            let p =
                std::fs::canonicalize(name).map_or(name.to_string(), |p| p.display().to_string());
            Ok(Sink::File(std::io::BufWriter::with_capacity(8 << 20, f), p))
        }
        #[cfg(target_arch = "wasm32")]
        {
            use wasm_bindgen::JsCast;
            use wasm_bindgen_futures::JsFuture;
            let Some(dir) = EXPORT_DIR.with(|d| d.borrow().clone()).filter(|_| TO_DIR.get())
            else {
                return Ok(Sink::Mem(vec![], name.to_string()));
            };
            let o = web_sys::FileSystemGetFileOptions::new();
            o.set_create(true);
            let h = JsFuture::from(dir.get_file_handle_with_options(name, &o))
                .await
                .map_err(js_err)?;
            let h: web_sys::FileSystemFileHandle = h.dyn_into().map_err(js_err)?;
            let s = JsFuture::from(h.create_writable()).await.map_err(js_err)?;
            Ok(Sink::Stream(
                s.dyn_into().map_err(js_err)?,
                format!("{}/{name}", dir.name()),
            ))
        }
    }

    /// True when every byte written is held in memory until `finish`.
    pub fn in_memory(&self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            matches!(self, Sink::Mem(..))
        }
        #[cfg(not(target_arch = "wasm32"))]
        false
    }

    pub async fn write(&mut self, b: &[u8]) -> Result<(), String> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Sink::File(f, _) => std::io::Write::write_all(f, b).map_err(|e| e.to_string()),
            #[cfg(target_arch = "wasm32")]
            Sink::Stream(s, _) => {
                // a copy, not a view: the write is async, and a `memory.grow` meanwhile
                // would detach a view into wasm memory
                let a = js_sys::Uint8Array::from(b);
                let p = s.write_with_js_u8_array(&a).map_err(js_err)?;
                wasm_bindgen_futures::JsFuture::from(p)
                    .await
                    .map_err(js_err)?;
                Ok(())
            }
            #[cfg(target_arch = "wasm32")]
            Sink::Mem(v, _) => {
                v.extend_from_slice(b);
                Ok(())
            }
        }
    }

    /// Closes the file, or hands the bytes to the browser as a download. Returns
    /// where it went.
    pub async fn finish(self) -> Result<String, String> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Sink::File(mut f, p) => {
                std::io::Write::flush(&mut f).map_err(|e| e.to_string())?;
                Ok(p)
            }
            #[cfg(target_arch = "wasm32")]
            Sink::Stream(s, n) => {
                wasm_bindgen_futures::JsFuture::from(s.close())
                    .await
                    .map_err(js_err)?;
                Ok(n)
            }
            #[cfg(target_arch = "wasm32")]
            Sink::Mem(v, n) => {
                use wasm_bindgen::JsCast;
                let parts = js_sys::Array::of1(&js_sys::Uint8Array::from(&v[..]));
                drop(v);
                let o = web_sys::BlobPropertyBag::new();
                o.set_type(if n.ends_with(".png") {
                    "image/png"
                } else {
                    "image/tiff"
                });
                let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &o)
                    .map_err(js_err)?;
                let url = web_sys::Url::create_object_url_with_blob(&blob).map_err(js_err)?;
                let doc = web_sys::window()
                    .and_then(|w| w.document())
                    .ok_or("no document")?;
                let a: web_sys::HtmlAnchorElement = doc
                    .create_element("a")
                    .map_err(js_err)?
                    .dyn_into()
                    .map_err(js_err)?;
                a.set_href(&url);
                a.set_download(&n);
                a.click();
                // ponytail: revoked at once; Chrome and Firefox have the bytes by then.
                // Defer it with a timeout if a browser turns out to fetch lazily.
                let _ = web_sys::Url::revoke_object_url(&url);
                Ok(format!("{n} (download)"))
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn js_err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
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
