# ome-ngff-viewer

A multi-channel OME-NGFF / OME-Zarr viewer written in Rust, running entirely in the
browser as WebAssembly. WebGPU when the browser has it, WebGL2 otherwise — same code
either way. It also builds as a normal desktop app.

![screenshot](docs/screenshot.png)

## What it does

* **2D**, **orthoslice** (XY / XZ / YZ + 3D) and **full 3D** (maximum-intensity ray-march) modes
* Multi-channel additive shading, per-channel colour, contrast window and gamma, all on the GPU
* Time-lapse playback with a stable brightness across frames
* **Local folders** through the File System Access API (Chrome/Edge), **remote stores** over HTTP(S)
* Zarr v2 (`.zarray`/`.zattrs`) and v3 (`zarr.json`); blosc (zstd/lz4/zlib), gzip, zstd, zlib, raw
* OME-NGFF `multiscales` (with resolution levels and physical voxel size) and `omero` channel metadata
* Reports the graphics backend and browser capabilities in the sidebar

## Run it

```sh
cargo install trunk                 # once
trunk serve --release               # http://localhost:8080
```

Desktop build (handy for debugging; pass a filesystem path in the URL box):

```sh
cargo run --release
```

Open a dataset by pasting a URL into the sidebar, or deep-link to one:

```
http://localhost:8080/#https://uk1s3.embassy.ebi.ac.uk/idr/zarr/v0.4/idr0062A/6001240.zarr
```

## Layout

| file | what |
| --- | --- |
| `src/codec.rs` | blosc / zstd / gzip / zlib decoders and the blosc (bit)shuffle filters |
| `src/zarr.rs` | Zarr v2 + v3 array metadata, chunk keys, chunk → `f32` |
| `src/ngff.rs` | `multiscales` / `omero` parsing and the loader that builds one volume |
| `src/store.rs` | HTTP, File System Access API, and native-filesystem byte sources |
| `src/render.rs` + `src/shader.wgsl` | one wgpu pipeline: slice view and ray-march |
| `src/app.rs` | egui UI and viewer state |

`cargo test` checks the blosc/bitshuffle decoder and the loader against a real dataset
(paths in the tests point at the sibling `ome-ngff-holoviews` checkout).

## Known limits

The viewer loads one whole resolution level for the selected timepoint into a single 3D
texture, and picks the finest level that fits the GPU's 3D texture limit and a 32 M voxel
budget. There is no tiled streaming, so very large datasets are viewed at a coarser level.
Sharding and Zarr v2 filters are not implemented; 3D is MIP only.
