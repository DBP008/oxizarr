# 🔬 oxizarr

A multi-channel viewer for OME-NGFF / OME-Zarr images that runs entirely in your
browser. Nothing is uploaded and no server is involved: the page fetches the chunks it
needs directly from wherever the data lives, and draws them on the GPU.

**[Try it →](https://dbp008.github.io/oxizarr/)** — no install, no upload.

![screenshot](assets/screenshot.png)

## 🚀 Getting started

The [live demo](https://dbp008.github.io/oxizarr/) is the whole viewer; to build it
yourself:

```sh
cargo install trunk        # once
trunk serve --release --open     # then open http://localhost:8080
```

`Trunk.toml` builds with the C `libzstd` (~10x the pure-Rust decoder), so this needs
`clang` and `lld` installed. Without them, delete the `features` line in `Trunk.toml`.

Paste a store URL into the sidebar and press **Open remote**, or press **Open local
folder…** to pick a directory on your own machine (Chrome and Edge only — the sidebar
tells you whether your browser supports it).

You can also link straight to a dataset:

```
http://localhost:8080/#https://uk1s3.embassy.ebi.ac.uk/idr/zarr/v0.4/idr0062A/6001240.zarr
```

There is a desktop build too — `cargo run --release` — where the URL box also accepts a
plain filesystem path.

## 📦 What it can open

| | |
| --- | --- |
| **Spec versions** | OME-NGFF 0.1 through 0.5 (pre-0.4 files are read loosely and labelled as such) |
| **Zarr** | v2 (`.zarray` / `.zattrs`) and v3 (`zarr.json`), including sharded arrays |
| **Compression** | blosc (zstd, lz4, zlib, with byte or bit shuffle), zstd, gzip, zlib, uncompressed |
| **Data types** | 8/16/32/64-bit integers, float32, float64 |
| **Layouts** | single images, HCS plates (with a well picker), bioformats2raw series containers |
| **Extras** | `labels` segmentation masks, `omero` channel names, colours and contrast windows, physical voxel sizes |

Every v0.5 dataset in the [IDR OME-NGFF sample catalog](https://idr.github.io/ome-ngff-samples/)
opens and renders.

## 🧭 Getting around

### 🔝 The top bar

`Image` shows and hides the sidebar. Next to it is one button per open image — click one
to show or hide that image's pane. On the right: **sync views**, **scale bar** and
**Export**.

### 🪟 Panes

Whatever is visible fills the window. One image takes all of it; two split it down the
middle — side by side in a wide window, stacked in a tall one; more go into a grid, laid
out as square as the window allows. Click a pane to make it active, and the sidebar
switches to that image's controls.

### 👁 Viewing modes

Pick per image with **MODE** in the sidebar.

* **2D** — one plane. Use the `z` slider to move through a stack.
* **Ortho** — XY, XZ and YZ through a shared crosshair.
* **3D** — a volume you can orbit. **render** picks how a ray turns into a pixel:
  *max intensity* (the default), *mean*, *composite*, which accumulates colour and
  opacity front to back (**density** sets how fast a ray is absorbed), or *isosurface*,
  which stops at the first voxel over **level** and lights it. Both knobs read the
  channel contrast ranges, so those are what a surface is drawn against.

| | 2D / Ortho | 3D |
| --- | --- | --- |
| scroll | zoom at the pointer | move closer or further away |
| left-drag | pan | orbit |
| click | move the crosshair (Ortho) | — |
| drag on a crosshair line | move the crosshair | — |

In Ortho the three panels share one zoom, so they stay in step.

### 🎨 Channels

Each channel has an on/off box, a name in its own colour, a colormap, and a two-handle
contrast range. Choose **solid** for a single colour (the swatch next to it sets which)
or one of **gray, viridis, plasma, inferno, magma**. On its own a colormap is drawn as
it really is; layered over other channels it fades to black at the low end so it does not
wash them out. **gamma** applies to the whole image.

### 🏷 Labels and overlays

If an image has a `labels` group, each mask opens with it and is drawn on top, every id
in its own colour. Select the label in the sidebar to set its **opacity** or hide it.

The same works for any two images of the same size: pick the host from the dropdown in
the **Images** list and one is drawn over the other, sharing its pan, zoom and slice.

### 🖼 Several images at once

Images of the same size pan and zoom together, so you can compare them side by side.
Turn that off with **sync views** in the top bar. Everything else — mode, timepoint,
channel colours, contrast — stays per image.

### ⏱ Time lapse

Images with a time axis get a `t` slider and a ▶ button. Brightness is locked to the
first frame's range, so the sequence does not flicker as you play it.

### 💾 Export

**Export** (top right) saves what you are looking at, re-read at a pyramid level
you choose — level 0, full resolution, by default — not at screen resolution:

* the **raw data** in the store's own pixel type (uint8/16, int16, uint/int32, float32;
  anything else as float32), and
* the **rendered RGB**, as PNG for figures: your contrast, gamma, colormaps and label overlays, optionally
  with a scale bar.

**Slice** writes the plane on screen. In Ortho that is XY, XZ and ZY as separate files,
plus a montage of the three with an optional crosshair. **Datacube** writes XY planes (one PNG each for the RGB) over
a z and t range you pick. **Crop to the view** limits either to what is on screen, and the
**Raw channels** list chooses which channels go into the raw file.

Raw files are **OME-TIFF** (physical pixel sizes, channel names and colours, and the viewing
settings in the metadata) or **ImageJ TIFF** (opens as a hyperstack in Fiji, under 4 GB).
Natively they go to the working directory. In Chrome/Edge you pick a folder once and every
export streams into it plane by plane, so a datacube is never held in memory. Other
browsers download each file, up to ~1.5 GB. In 3D, Export saves a screenshot of the
volume view instead.

## 🐘 Large images

You never wait for a whole dataset. The coarsest pyramid level loads first so there is
always something on screen, and the region you are looking at is fetched at the finest
resolution that fits, swapping in as you pan and zoom. The line under **gamma** tells you
which level and which region are currently loaded.

In 2D that region is a single plane, so it reaches full resolution even on very large
images. Orthoslice needs all three axes at once, so it settles on a coarser level until
you zoom in.

## ⚠️ Limits

* Zarr v2 *filters* (as opposed to compressors) are not implemented.
* 3D composite has no lighting; isosurface is nearest-sampled, so a noisy image
  speckles until `level` or the channel's low end comes up.
* The coarsest pyramid level has to fit in one GPU 3D texture, which is true of anything
  with a normal pyramid but not of a huge single-level image.
* WebGPU is used when the browser has it, WebGL2 otherwise; the sidebar reports which.
