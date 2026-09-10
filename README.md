# ome-ngff-viewer

A multi-channel OME-NGFF / OME-Zarr viewer written in Rust, running entirely in the
browser as WebAssembly. WebGPU when the browser has it, WebGL2 otherwise — same code
either way. It also builds as a normal desktop app.

![screenshot](docs/screenshot.png)

## What it does

* **Several images at once**: a top bar lists everything you have open, each with a
  show/hide toggle. Visible images tile the window — one fills it, two split it along
  whichever axis leaves the panes squarest, and the dividers drag. Click a pane and the
  sidebar switches to that image's controls. Images of the same size pan and zoom
  together unless you turn *sync views* off.
* **Labels**: an image's `labels` group is opened alongside it and pinned on top, each
  id in its own colour with an opacity slider. Any two images of the same size can be
  overlaid this way, not just segmentations — pick the host from the Images list.
* **2D**, **orthoslice** (XY / XZ / YZ, draggable crosshair) and **full 3D** (maximum-intensity ray-march) modes
* **Streaming multiscale**: the coarsest level is loaded as an always-present overview, and the
  region you are looking at is refetched at the finest level that fits, swapping in as you pan and
  zoom. Chunks are cached, fetched 16 at a time, and requests are debounced.
* Multi-channel shading on the GPU: per-channel colour, a scientific colormap
  (gray, viridis, plasma, inferno, magma) or a label palette, a two-handle contrast
  range, and gamma
* Time-lapse playback with a stable brightness across frames
* Scale bar in physical units, and a one-click PNG screenshot
* **Local folders** through the File System Access API (Chrome/Edge), **remote stores** over HTTP(S)
* Plain images, **HCS plates** (well picker) and **bioformats2raw** series containers
* Zarr v2 (`.zarray`/`.zattrs`) and v3 (`zarr.json`), including the **sharding** codec;
  blosc (zstd/lz4/zlib, byte- and bit-shuffle), gzip, zstd, zlib, raw
* OME-NGFF metadata via [`ome_zarr_metadata`](https://crates.io/crates/ome_zarr_metadata):
  `multiscales`, axes and coordinate transforms, `labels`, plates and wells,
  `bioformats2raw` series. Pre-0.4 files, which predate the typed schema, fall back to a
  minimal reader; `omero` is read loosely on purpose, since writers treat it loosely.
* Reports the graphics backend and browser capabilities in the sidebar

## Layout of the app

The top bar toggles the sidebar and each image's pane, and holds the scale-bar switch and
the screenshot button. The sidebar has the setup form (store URL, mode) and the list of
open images at the top, and below it the controls for whichever image is active: its
resolution, z and t, gamma, and per-channel colour and contrast. Every image keeps its own
mode, camera, crosshair, timepoint and channel settings.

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
| `src/ngff.rs` | OME metadata (via `ome_zarr_metadata`) and the ROI loader |
| `src/store.rs` | HTTP, File System Access API, and native-filesystem byte sources |
| `src/render.rs` + `src/shader.wgsl` | one wgpu pipeline: slice view and ray-march |
| `src/app.rs` | egui UI and viewer state |

`cargo test` checks the blosc/bitshuffle decoder and the loader against a real dataset
(paths in the tests point at the sibling `ome-ngff-holoviews` checkout).

## How streaming works

Two 3D textures are bound at once. `base` holds the whole image at its coarsest level, so
something is always on screen. `detail` holds the box the viewports currently cover, at the
finest level that stays under the GPU's 3D texture limit and a 48 M voxel budget; the shader
samples `detail` wherever it reaches and falls back to `base` elsewhere, so there is never a
hole. In 2D mode the detail box is a single slab of z, which is what lets it reach full
resolution on large images; in orthoslice mode it spans all three axes, so the level it can
afford improves as you zoom in.

All nine v0.5 datasets in the [IDR OME-NGFF sample catalog](https://idr.github.io/ome-ngff-samples/)
open and render, plain images and plates alike.

## Known limits

Zarr v2 filters are not implemented, 3D is MIP only, and the coarsest pyramid level has to
fit in a 3D texture (true for anything with a normal pyramid).
