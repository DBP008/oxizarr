# CLAUDE.md — technical notes

Working notes for this repo: how it fits together, the things that were hard to get
right, and how to check you have not broken them. `README.md` is the user-facing doc.

## Shape of the thing

A browser OME-NGFF viewer: Rust → WebAssembly, egui for the UI, one wgpu pipeline for
the pixels. It also builds native, which is the fastest way to debug the data path.

| file | responsibility |
| --- | --- |
| `src/main.rs` | eframe boot (native + wasm) and the wgpu device request |
| `src/store.rs` | byte sources: HTTP, File System Access API, native fs. One async `get` |
| `.cargo/config.toml` | `--cfg=web_sys_unstable_apis` for the File System Access bindings |
| `web/index.html` | the page trunk builds (`Trunk.toml` points at it) and the `#boot` splash |
| `src/codec.rs` | blosc / zstd / gzip / zlib and the blosc shuffle filters |
| `src/zarr.rs` | Zarr v2 + v3 array metadata, chunk keys, sharding, chunk → `f32` |
| `src/ngff.rs` | OME metadata, the document model, and the ROI loader |
| `src/render.rs` | wgpu resources, uniforms, and the egui paint callback |
| `src/shader.wgsl` | slice + ray-march + colormaps, one shader for every mode |
| `src/app.rs` | egui: top bar, sidebar, dev panel, tiling, per-image state |
| `src/export.rs` | TIFF export of raw data, PNG (`png` crate) of the rendered RGB: CPU shading of the raw values, scale bar, montage, the job loop |
| `src/tiff.rs` | a front-to-back TIFF/BigTIFF writer, and the OME-XML / ImageJ descriptions |

Everything is pure Rust on purpose — see [Why no zarrs](#why-not-zarrs).

## Rendering

**One pipeline, two of everything.** Two 3D textures are bound at once per image:
`base` (the coarsest level — the whole image in Ortho and 3D, only the z slab in view
in 2D) and `det` (the region in view, finest level that fits). Both are boxes in image
space: `u.bmin`/`u.bmax` and `u.dmin`/`u.dmax` say where they sit, and `fetch()` maps a
point through whichever it uses. The fragment shader prefers `det` where it reaches and
falls back to `base`, so pan and zoom never leave a hole. A second pipeline with `ALPHA_BLENDING` draws overlays;
`Draw.over` picks between them.

**Texture layout.** `R8Unorm` 3D, channels interleaved along z: `layer = z * nc + c`.
Sampling is `textureLoad` (nearest), which is what microscopy wants and avoids channels
bleeding into each other across the packed z axis.

**Uniform slots.** One `Uni` block per viewport, addressed with a dynamic offset.
`slot = doc.slot_base + view`, where `slot_base` is assigned while tiling and `view` is
0..3 (three slices + the volume). `VIEWS * TILES = 64` slots of `STRIDE = 1024` bytes.

**Modes** live in `u.cam.w`: 0 = axis-aligned slice, 1 = ray-march. `u.misc` carries
overlay opacity and an overlay flag; `shade()` returns colour plus coverage so the
overlay pass has something to blend with.

**Ray techniques** live in `u.misc.z` (`RAYS` in `app.rs` is the same order): 0 max,
1 mean, 2 front-to-back composite, 3 isosurface. Max and mean only reduce per-channel intensities
and shade once at the end, so they share a loop; composite has to `shade()` every
sample, and blends it with `1 - exp(-cov * density * dt)` — Beer-Lambert over the step,
so raising `steps` refines the image instead of changing how dense it looks.
`u.misc.w` is that density, the only knob composite needs and the one it cannot do
without: what reads as fog on one store is invisible on the next. Isosurface takes the
first sample whose coverage clears a threshold and lights it with a headlight off the
central-difference gradient of `field()` — the same coverage, so the surface lands
exactly where the pixel would have started to show. It reuses `u.misc.w` for that
threshold, since the two are never live at once.

**Colormaps** are polynomial fits (Matt Zucker's coefficients) evaluated in the shader —
no LUT texture. Id 6 is `labels`: the stored byte *is* the id, 0 is transparent, and the
hue is `fract(id * 0.618…)` so neighbouring ids never get neighbouring colours. Layered
colormaps are multiplied by intensity so their floor colour does not wash out other
channels; a colormap alone is shown as it really is.

### GPU limits

eframe defaults to WebGL2 baseline limits, which cap 3D textures at **256** voxels.
`main.rs` requests `adapter.limits()` instead. `App::max_3d` carries the real limit and
`Doc::fits` refuses anything larger, plus a 48 M voxel budget.

## Streaming

`Doc::desired()` decides what to load:

1. `visible_box()` — the normalised interval each axis needs, unioned over the live
   viewports, padded 10%. In 2D that is one z plane; in Ortho it spans all three axes
   (which is why Ortho settles on a coarser level than 2D); in 3D it is everything.
   **Two axis orders meet here**: `views`, `cross` and `in_plane` are indexed
   `(z, y, x)`; `Roi`, `dims` and `visible_box`'s result are `(x, y, z)`. The
   conversion is `2 - i`. Getting it wrong leaves an axis untouched, so it defaults
   to the full extent and every load takes the whole plane along it.
2. Level — the coarsest level whose voxel size is still ≤ the screen's units-per-pixel,
   so roughly one texel per pixel.
3. `Doc::zstep` — how coarsely to sample z. See
   [The pyramid forgets z](#the-pyramid-forgets-z).
4. Snap the box to `Array::grain()` — the **inner** chunk on a sharded array, the
   chunk otherwise. Snapping to the
   shard rounds every view up to 2048 voxels an axis on the IDR v0.5 stores,
   which is the whole plane, and costs several pyramid levels of detail.
   The snap is **given up before the level is**: the tail first, then the origin,
   and only then coarsen. A bioformats2raw store with 512³ chunks has a snapped
   box of 134 M voxels at every fine level — nearly 3× the budget — so snapping
   alone put levels 0..2 permanently out of reach. Each candidate spans the same
   chunks or fewer, so giving up the alignment costs cache reuse, never a fetch.

The **Dev** panel (top bar, last of the four; off by default) is the window onto all of
this: `Doc::busy` gives it the progress bar for whichever load is in flight, and
`Doc::dev_lines` the last load's timing, the ROI on the GPU against the one
`desired()` wants, the level's shape with its chunk and shard, `visible_box`, and the cache's fill against
its budget (`Cache::dev_line`).
A wrong ROI is obvious there and nowhere else. The sidebar keeps only the status line.

Opening an image reads one metadata document per pyramid level; they go out together
(`futures_util::join_all` in `load_image`), because six levels read serially is six
round trips of latency before the first voxel can be asked for. On `idr0066` that is
620 ms → 280 ms.

### The pyramid forgets z

A level does not have to downsample z, and often does not: `idr0066` is 1937 planes at
*every* level, so at level 4 a z voxel is 5 µm against 105 µm in plane — twenty times
finer than anything on screen can show. The budget in `Doc::fits` went on that axis, and
the only way to get under it was to coarsen x and y, which are the ones you are looking
at. Ortho on that store was 128×128×1937: a blocky XY slice paid for z detail nobody
could see.

`Roi::zstep` samples z every *n*-th plane, `n` chosen by `Doc::zstep` as the level's own
in-plane voxel size over its z spacing — the box becomes roughly isotropic, which is
what one texel per pixel means when the pixel is square. `origin`/`size` still describe
the same physical box, so `bmin`/`bmax` are unchanged and the renderer needs to know
nothing; only `Roi::nz()`, the texture's depth, shrinks.

The cost is that a slice view shows the nearest *sampled* plane, up to half a step away
— half an in-plane voxel, by construction. **2D is exempt** (`Doc::zstep` returns 1
there): its whole point is the exact plane, and its box is one chunk deep anyway. Ortho
and 3D take the trade.

Almost all of the saving is in never fetching or decoding the skipped planes, not in the
smaller texture. `Want { lo, hi, step }` carries this into `zarr.rs`, and everything
downstream is one question — `Want::hits(base, len)`, does any sampled index land in
this chunk? — asked of `chunk_ids` and `wanted_inner` in turn (a whole shard goes through
`wanted_inner` too). `Acc::place`
steps its odometer by `step` and divides to get the destination plane;
`Array::local_want` has to re-derive the first sampled index in each chunk rather than
subtract the chunk origin from `lo`, or the phase drifts one chunk to the next.

On `idr0066`, clicking Ortho (headless chromium, WebGL2):

| | before | after |
| --- | --- | --- |
| what it loads | L4 `128×128×1937` | **L3 `256×256×1937`, z/10 = 194** |
| decode | ~2800 ms | **310 ms** |
| whole load | ~6000 ms | 4044 ms |

Four times the in-plane resolution *and* faster. It is fetch-bound now (3525 ms of the
4044): 194 shards, each an index read then a span read. Raising the in-flight window
from 32 to 64 changed nothing (3489 ms) — that is per-request latency to the store, not
concurrency. Reading whole objects instead, to save the index round trip, is worse
(4756 ms), so `worth_ranging` is calling it right.

### The overview is a box, not the whole level

The same fact that drives the section above — a level need not downsample z, and
`idr0066` does not — makes its *coarsest* level 194 stored objects and ~250 MB of
inflation: five seconds before anything appears, for a 2D view that shows one plane of
it. `Doc::base_roi()` therefore loads only the z slab in view when the mode is 2D, one
`grain()` chunk deep, and the whole level in Ortho and 3D, which genuinely need every
plane — strided, there, by the same `Doc::zstep` rule. Scrubbing z inside a chunk costs
nothing; crossing one costs a chunk.

Opening `idr0066` this way paints the plane in well under 3 s where it used to show
nothing at 3 s. The cost is that `Doc::norm` — the locked quantisation range — is now
discovered from the first slab rather than the whole coarse volume.

Once the view settles, `Doc::prefetch` warms the chunk cache for where it is likely to
go next: one `grain()` step along each of x, y and z, and t±1 (forward first — that is
playback's direction). `ngff::prefetch` fetches compressed **bytes only** and never
decodes, because decompression is ~85% of a load and runs on the paint thread in the
browser; what it removes is the round trip. Neighbours overlap the current ROI, so only
their new edge costs anything, and an `AtomicBool` calls the whole thing off the moment
a real load starts (`Doc::request` sets it).

A step is `min(grain, size)`: since `desired()` can now hand back a box *smaller* than
a grain, a whole-grain step would leave a gap and warm a chunk column that does not
touch the one on screen. And a grain over 4 M voxels warms **nothing** — a 512³ uint16
grain is ~98 MB on the wire, so six neighbours would fetch 590 MB to speculate with,
into a 512 MB cache it would evict entirely. IDR's inner chunks are a few hundred KB
and are unaffected.

`Doc::stream()` debounces 0.25 s after the target stops changing, so a drag does not
chase itself. It owns *every* base reload too (`Doc::base_due`, 0.2 s): a new z slab, a
new timepoint, or a mode change all show up as `base_roi()` disagreeing with the ROI on
the GPU. Playback is exempt: it advances one frame per completed load, so it
self-throttles. `load_roi` keeps 32 fetches in flight and consumes them one at a time
(`futures_util::StreamExt::buffered`) — a z-stack is hundreds of chunks and one round
trip each is unusable remotely. Buffered rather than batched because a `join_all` of 16
left the network idle while the batch decoded and the CPU idle while the next one
fetched; overlapped, the load costs the slower of the two. `t_fetch` in the timing line
is therefore only the wait decoding did not already cover. (The `.map(…).buffered(…)`
spelling hits rustc's "implementation of `FnOnce` is not general enough"; building the
futures in a plain iterator first, through the named `fetch_one`, does not.)

`spawn` on wasm is `spawn_local` — a load decodes on the thread that paints. `load_roi`
calls `store::breathe()` after each chunk, which yields to the browser once every 8 ms,
so pan and zoom stay live while a ROI streams. Native `spawn` is a thread; it is a no-op
there.

### Partial shard reads

A shard is one stored object, so reading a plane out of it used to mean downloading
the whole thing. That is what made 5D browsing slow, and it is transport, not CPU:

| store | shard | inner chunk | one displayed plane cost |
| --- | --- | --- | --- |
| `idr0051/…preview` | `[1,1,201,333,333]`, 13 MB | `[1,1,1,333,333]` | the whole 13 MB, per timepoint |
| `idr0066/ExpA_VIP_ASLM_on` | `[10,2048,2048]`, 44 MB | `[1,256,256]` | the whole 44 MB, per 10 z |

`Store::get_range` reads a byte span instead (`Range:` on HTTP, `seek` natively,
`Blob.slice` through the File System Access API; `off < 0` is a suffix range, which is
how the index at the end of a shard is read without knowing the object's size).
`fetch_chunk` in `ngff.rs` then, for a sharded array:

1. reads the shard index — a few KB — and caches it;
2. asks `Array::wanted_inner` which inner chunks the ROI touches, with their offsets;
3. groups those into as few reads as possible (inner chunks are written in order, so a
   plane is a run of adjacent spans; gaps under 64 KB are bridged rather than split
   into another round trip), fetches the groups, and caches each inner chunk;
4. hands them to `Array::decode_parts`, which fills the rest with the fill value.

It **falls back to the whole object** whenever ranges do not pay or do not work: the
shard is already cached, `Array::worth_ranging` says no, the store ignores `Range`
(HTTP 200 instead of 206), or any span read fails. `worth_ranging` compares *voxels*
wanted against voxels in bounds, and leaves anything under 1 MB alone — counting inner
chunk slots misleads badly, since `idr0066` declares a `[10,2048,2048]` chunk at every
level, so at 64×64 it has 640 slots holding 10 real inner chunks and an index bigger
than its data. Reading that level whole is 1437 ms against 2644 ms for index-then-parts. A store without range
support behaves exactly as before, one request per shard.

Measured: a 512×512 tile of a level-0 plane on `idr0066` is 223 ms against a 44 MB
shard object; `ngff::timepoint_picks_its_own_plane` (three plane loads on `idr0051`)
went 5.28 s → 0.80 s. `loader_stopwatch` prints a `plane` line for this case.

**Cache** has two halves, both LRU: every hit bumps a tick, and going over budget
evicts oldest-first down to 75% of it (evicting only to the line evicts again on the
next insert). Prefetching is what made this necessary — dropping everything would have
let a speculative neighbour take the chunks on screen with it. Compressed bytes, keyed `"{store}#{path}"` — the
store prefix matters, several images share one cache and chunk paths collide — plus
`#i` for a shard's index and `#{n}` for its nth inner chunk.
And finished volumes, keyed `"{store}#{level path}#{roi:?}"`. The budgets are
fixed at the upper limits, `CHUNK_BUDGET` 512 MB and `VOL_BUDGET` 384 MB, on every
target. Mind the browser's real ceiling, which is not the machine — wasm32 caps a tab at a 4 GB
address space however much RAM there is, `memory.grow` never returns any, and one open
image already wants ~250 MB resident with a ~200 MB `Acc::F32` spike on its first load.
The chunk half
saves only the network, and decompression is ~85% of a load — so scrubbing `t` back to
a visited timepoint, or panning back, still paid the full zstd bill. The volume half
answers those outright, for one memcpy. A hit is only used when `fixed` matches the
cached volume's `range`, since that is what the bytes were quantised against.

**Quantisation.** Voxels become `u8` against a per-channel range. That range is locked
per *stored* channel the first time a load measures signal in it (`Doc::norm`, `None`
until then) so a timelapse does not auto-level and flicker. `load_roi`'s `fixed` is per
slot: all known packs straight to `u8`, any unknown takes the `f32` path and keeps the
known slots on their locked range. Label images skip rescaling entirely: `v as i64 as u8`
keeps ids as ids.

**Channels past the shader's 16 slots.** An imaging-MS store has one channel per m/z —
852 on the one that found this. Every channel is listed; `Roi::ch` (`Chans`) says which
stored channels fill the texture's slots. With 16 or fewer that is all of them, as
before, so toggling an eye is free; past 16 it is the ones switched on
(`app::chans_of`), toggling reloads, and the eye refuses a 17th. `ngff::jobs` asks
`chunk_ids` per channel, not over the channel range — channels 3 and 800 must not read
the 796 chunk columns between them — and places each chunk once per slot it fills, at
channel offset `ch - k`. Uniforms map slots back through the *base* volume's `ch`, so
`Doc::stream` holds a detail load until the base has caught up with the channel set.
`fits` counts loaded slots, never `img.channels.len()`.

A volume with **no signal** has no range to lock. `load_roi` gives such a channel the
placeholder `(0, 1)`, and locking that blows every later timepoint out to full
intensity — `idr0044A/4007801` is blank until t≈100, so it opened flat saturated
yellow. `Doc::on_base` only locks a range it actually measured. That store also says
where to look: `omero.rdefs` (`Image::start_t` / `start_z`) is honoured when opening.

Because the range is locked, every load *after* the first already knows it, and
`load_roi` packs straight to `u8` (`Acc::U8`). Only the first load needs `Acc::F32` and
the two extra passes that discover the range. On the streaming path that is a quarter
of the memory and two fewer passes over the whole volume.

### Where a load's time goes

Measure, do not guess: `load_roi` returns the timing line beside the volume
(it describes the load, not the voxels, so it is not in `Volume` and not cached),
`Doc` shows it under the status line, and

```sh
cargo test --release loader_stopwatch -- --ignored --nocapture
```

times a real IDR store cold, warm (u8 path) and zoomed. On `idr0062A/6001240_labels`
(271×275×236, 2 channels, sharded zstd) a warm full-level-0 load is **~1.96 s, of which
~1.6 s is zstd**. Everything else — chunk assembly, the scatter into the volume,
quantisation — is under 200 ms put together. **Decompression is the loader.**

Four things follow, and they are why the per-voxel work was worth removing first:

* **Nothing walks voxels any more.** `Array::place` (plain chunks and inner chunks
  alike) and `Acc::place` both copy *runs* of the fastest axis. Each used to run a rank-length loop per voxel —
  `Acc::place`'s even matched axis names as strings in there.
* **`Array::decode` takes the ROI** and skips inner chunks the caller never asked for.
  A shard is 512² of 256² inner chunks; a zoomed view touching one corner used to
  inflate all four. That alone is why the zoom case below is 5.8× faster.
* **One `ruzstd::FrameDecoder` per thread**, reused (`codec::zstd_into`). It allocates
  its window buffers once instead of per block. Worth ~6%, not more — ruzstd simply
  runs at ~145 MB/s. (`--features libzstd` compiles this path out entirely; see
  [libzstd, behind a feature](#libzstd-behind-a-feature).)
* **`unshuffle`'s win is the typesize-2 pair**, not the gather. One
  `chunks_exact_mut(2)` over the two halves vectorises and runs **~24× the generic
  loop**, which is stuck on a strided read per byte — and typesize 2 is what the IDR
  stores ship, so it is the arm that runs. Only typesize > 1 arrays reach any of this,
  which is why no existing test covered it; `codec::unshuffle_inverts_the_shuffle`
  does now.

  This bullet used to claim the *generic* arm was the point — that gathering
  vectorises where scattering (the obvious transcription of blosc's forward pass)
  does not, for 2× or 4× depending on which copy you read. **That does not
  reproduce.** Re-measured on rustc 1.97.1, best of 30 over 8/32/64/256 KB blocks at
  typesize 2, 4 and 8, the scatter is **~1.4× faster** than the generic gather at
  every size. Neither form vectorises; the gather is kept because it is what the
  roundtrip test covers and it is off the hot path. Standalone benchmark, not the
  in-situ `blosc()` path, so the original number may have been a different machine or
  compiler — but nothing here reproduces it today.

Measured against the commit before this work, same `opt-level`, same machine:

| | before | after |
| --- | --- | --- |
| cold full level 0 | 4010 ms | 2690 ms |
| warm full level 0 | 3316 ms | 1957 ms |
| warm zoomed ROI | 2726 ms | **471 ms** |

### libzstd, behind a feature

`--features libzstd` swaps `ruzstd` for the C library **in `codec::blosc` only**.
`codec::zstd` — the standalone `zstd` codec, which is what every unsharded v3 store
without blosc decodes through — is still `ruzstd` either way, so the default web build
carries *both* decoders and only the blosc path gets the 10×. Gating `codec::zstd` on
the feature too, and making `ruzstd` an optional dependency, is a four-line change
nobody has made yet. `Trunk.toml` turns the feature on for every `trunk` build, so the
web build needs `clang` + `lld`; delete that `features` line for the pure-Rust one. On
one `idr0066` level-4 shard (10 inner chunks, blosc+zstd, typesize 2), best of five:

| | ruzstd | libzstd |
| --- | --- | --- |
| decode per shard | 14.5 ms | **1.5 ms** |
| output throughput | 90 MB/s | 885 MB/s |

End to end on that level (128×128×1937, 194 shards — what Ortho asks for): cold
6010 ms → **1776 ms**, warm 2514 ms → **533 ms**. It is not the default because it
needs a C toolchain: native wants `cc`, and wasm32 wants `clang` + `lld` (the exact
failure in [Why no zarrs](#why-not-zarrs) is nothing but a missing `clang`). Nothing
else in the build changes, so it is a one-flag experiment on any machine that has one.

In the browser, on the same store: clicking **Ortho** settles inside 5 s with
`libzstd` and between 5 and 10 s without, and the settled canvas is pixel-identical.
Measured by loading both builds in headless chromium, clicking Ortho, and diffing the
canvas against a 60 s reference — which is the only honest way to time the wasm
decoder, since native `ruzstd` and native `libzstd` are not the ratio the tab sees.

Note that v0.4 and v0.1 stores behave completely differently: unsharded, thousands of
small chunks, and **fetch-dominated** (a v0.4 load measured 12.3 s, of which 11.8 s was
network). Nothing CPU-side helps those.

## The document model

`Doc` is one open image: its store, pyramid, streaming state, mode, camera, crosshair,
timepoint, channels, and its slot in the renderer (`Resources.docs`, keyed by doc id,
purged in `update` when an image closes).

* **Overlays** — `Doc::overlay_on` points at a host. `viewport()` records a `Panel` per
  slice viewport (rect + the slice plane); `draw_over()` replays those with the
  overlay's own textures. The 3D view records one too, carrying its camera, so an overlay ray-marches its own volume on top (no depth test: labels always sit in front). The host's `placed`/`cross`/`mode` are copied into the overlay first, so
  it streams the same region from its own pyramid.
* **Tiling** — visible non-overlay docs fill the central panel. Column count minimises
  cell aspect distortion; cells are uniform, and a short last row spreads over the
  full width.
* **Sync** — `sync_views` copies pan, zoom, crosshair and camera from the active doc to
  every other one with the same level-0 dims, every frame.

## Annotations

Points and shapes drawn on the slice views, with napari's tool vocabulary. Nothing is
written to the store — `Store` is read-only, and there is no settled OME-NGFF geometry
layout to conform to — so annotations round-trip through the clipboard as JSON.

One `Ann` covers every tool, and the rest of the state is four fields on `Doc`: `anns`,
`tool` (`None` is select), `sel`, and `draw`, the annotation being built a vertex at a time.
Vertices are normalised and in **view order (z, y, x)**, the same order as `Doc::cross`.
Both halves live in `Doc::slice`, which already has the plane mapping: `ann_input`
before the pan/crosshair block, `ann_draw` after the paint callback. Annotating is 2D only
— Ortho would draw on three planes at once through one crosshair, and the volume view
has no plane at all.

**Clicking one outside 2D is the exception**, and it is how you get back: it selects the
annotation, jumps the crosshair and `t` to it as the menu's "Go to" does, and asks for
2D. A *click*, never a drag — a drag out there is still Ortho's to pan and to move the
crosshair with — and what is pickable is what is *drawn*, so the `FADE` ghosts on nearby
planes count too; clicking something you can see and having nothing happen is the worse
answer, and the jump lands you on its plane anyway. It opens the pane too: clicking an
annotation is asking to work on it. That is the one place the pane opens itself, and it
is safe here because the layout is changing anyway — in 2D a pane appearing under the
cursor would shrink the central rect and slide the canvas out from under a gesture.

Only `App` can do any of that (it owns the mode default for the next image, an overlay
follows its host, and the pane is its own), so `Doc::want_2d` is a flag `App::update`
drains right after `tiles`, which has just made that image active so `set_mode` lands on
the right one. Drain it with a loop, not `any` — `any` short-circuits and would leave a
second doc's flag set to fire again next frame.

**Close** (right-click, or `Enter` on a selected one) turns a path or a pencil stroke
into a polygon, and **Open** turns it back: drawing, hit testing, the size column and
the export all key off `Ann::kind` alone, so the flip is the whole change.
`Shift`+`Del`/`Backspace` drops one vertex of a path, stroke or polygon — the one
`Doc::hover` is on, which `keys` reads a frame old and so indexes through `get`.

`Doc::smooth`, the pencil's tolerance, is in the **image's own units**, not screen
pixels: a stroke drawn zoomed in should not come back smoother than the same stroke
drawn zoomed out. `ann_input` converts it through the viewport's zoom at
`drag_stopped`, and `on_image` seeds it at two voxels, since a nanometre store and a
micrometre one share no sensible default.

### The magic wand

`Kind::Wand` is a **tool, never an annotation**: it commits `Kind::Polygon`, so nothing
downstream — the hit test, the table, `size_of`, the export, napari — learns a new
shape. `Kind::Wand.name()` is `"polygon"` and it sits *after* `Kind::Polygon` in
`TOOLS`, so `from_name` still resolves an imported `"polygon"` to the real one. The
arms that answer for `Wand` in `body`, `size_of` and `ann_draw` are unreachable and
exist only to keep the matches exhaustive.

`Doc::wand` floods **a volume already in memory**, so a click costs no network. It
prefers `detail` wherever that reaches and falls back to `base`, which is what the
shader's `fetch()` does and for the same reason: `detail` is the finest level that fits
the region in view, so zooming in has to sharpen what the wand traces, while `base` is
the coarse overview — in 2D only the z slab in view. Read `base` alone and the wand
traces the overview however far you zoom, handing back an outline blockier than the
pixels on screen. `Doc::wand_in` is one volume's worth, which is why the volume is a
parameter and not a field read. `Doc::probe` reads the two in the same order, for the
same reason.

**Which one answers is decided by `Doc::holds`, not by an empty result.** Emptiness has
other causes — an outline thinned away to a line, a seed off the visible patch — and
reading it as "the seed was not in that box" quietly promoted the overview: the click
came back as a blocky region from the *coarsest* level, exactly the thing reading
`detail` was supposed to fix, and only while zoomed in, which is when the two differ.

The channel is the first with `on` set — alt-click on a channel's eye already solos
one, so that is how the wand is aimed, and there is no new state. A label image needs
no special case: its byte *is* the id, so tolerance 0 fills exactly one cell. Tolerance
is in quantised units and both volumes are quantised against the locked `Doc::norm`, so
the number means the same thing whichever one answers.

The press sets the seed (`Doc::anchor`, reused), and dragging away from it opens the
tolerance — ~200 px to the whole 0..255 range. Every frame of that drag calls
`Doc::apply_wand`, which truncates `anns` back to where the wand started and floods
again, so the preview and the committed result are one code path and a `Shift` held
mid-drag switches to global without releasing. `Drag::Wand(n)` carries that index and
is in `Drag::on_ann`, or `slice` takes the drag back for panning halfway through.

The fill is **clamped to the visible box** — a region you cannot see is not one you
meant to select, and it bounds the per-frame work to pixels on screen.

Seven pieces of geometry, none of them the obvious thing. The first two are the fill
and the trace; the rest are what it takes to turn a traced staircase into an outline
worth exporting:

* **`fill_from` is 4-connected, not 8.** With 8 the fill leaks through a diagonal
  touch, and the trace below assumes a component whose boundary is a single loop.
* **`trace` walks the cracks between pixels, not the pixels.** A centre trace doubles
  back over a one-pixel-wide arm; a crack walk closes cleanly and lands the outline on
  the pixel edge you can see rather than half a pixel inside it. It sets off from the
  component's first pixel in raster order — the pixel above that one is empty, which is
  what lets the walk start rightwards with the region on its right, the invariant every
  turn preserves. The outline is then thinned by `Doc::smooth`, the same tolerance the
  pencil uses, converted into grid units — otherwise a staircase exports a row per pixel.
* **That conversion is a physical length over a physical length.** `Doc::smooth` is in
  the store's units, so it divides by the *level's voxel size* (times the z stride where
  the grid is strided), not by the level's downsample factor — which left µm pretending
  to be grid units, a voxel size out. A store whose voxel is bigger than 1 of its own
  units (a nanometre store: 360 nm voxels, tolerance 720) got an `eps` of 720 grid units
  and every ring collapsed, so every wand click fell through to the overview.
* **`thin` is RDP that never eats the whole ring.** Plain RDP keeps its two ends, which
  on a *ring* are neighbours, so a region smaller than the tolerance measures as flat
  and comes back as a two-point line. Zoomed in far enough the wand traces one voxel at
  a time and `smooth` is two voxels, so on a ring that is the common case, not the
  corner one. A one-voxel click is its voxel square — 0.13 µm² on `idr0062A/6001240`,
  where RDP alone trimmed a corner off and returned half of it.
* **A diagonal self-touch is walked through the same corner twice**, and left as one
  point it pinches the ring. A pinched ring has no ear *anywhere*, so `ear_clip` gives
  up on its first pass and the fill comes out as two giant triangles across the whole
  shape — while the outline paints perfectly, which is what makes it look like a
  rendering bug rather than a geometry one. `trace` nudges each visit a quarter pixel
  into the pixel it is hugging, which separates them and is invisible on screen.
  `app::a_diagonal_pinch_still_triangulates` is the guard.
* **`blur_ring` is the only thing that moves a vertex.** RDP drops points, it never
  relocates them, so thinning a staircase gives a coarser staircase and a traced cell
  stays blocky. `Doc::wand_smooth` — its own slider beside the wand, in the image's own
  units like `Doc::smooth`, two voxels by default — is the sigma of a Gaussian
  convolved round the ring before `thin` runs. It **resamples the ring at one grid unit
  first**, because `trace` emits a vertex per *corner*: the spacing runs from one unit
  along a staircase to the whole length of a straight edge, and convolving that
  directly weighs an edge's two endpoints as heavily as every step of the stairs, which
  drags the straight parts off their pixels and barely touches the blocky ones.
  Resampling is what makes the slider a length. Blur first, thin after, so `ear_clip`
  still gets a short ring.
* **A Gaussian shrinks what it smooths**, toward the centre of curvature — 12% of the
  area on a five-pixel-wide band at the default sigma, and that area is the number the
  size column and the exported µm² report. `blur_ring` scales the result about its
  centroid back to the traced area, which is exact on the quantity that is measured and
  approximate elsewhere (Taubin's λ|μ if the *shape* of a thin region ever matters).
  Rings under 8 samples are returned untouched — a one-voxel click is its square.

`ear_clip` now **always consumes the whole polygon**, which is the general form of that
bug: it is handed outlines nobody checked — a stroke closed across itself, a pasted
table, a traced region — and ear clipping is only defined on a *simple* one. Stopping
at the first corner it cannot clip is the worst answer available, because the outline
still paints and only the fill is wrong. So consecutive duplicate vertices are dropped
up front, and a polygon with no ear left falls back to any convex corner, then to
corner 0. Every arm removes one vertex, so it terminates in `n-2` triangles whatever it
is given. A self-intersecting outline has no correct filling; what it gets is a
complete one. The pinch nudge above is still the real fix — `dedup_by` only sees
*consecutive* duplicates, and a pinch's two visits are far apart in the ring.

A 942-vertex ring (a noisy blob 200 px across, the size the wand really traces) costs
24 µs to trace and 2.2 ms to `ear_clip`, which runs every frame the polygon is on
screen. That is the O(n²) ceiling already noted on `ear_clip`, and `Doc::smooth` is what
keeps `n` off it.

Deliberately not done: 3D wand (flood the volume, not the plane), a mask `Kind` that
keeps the pixels rather than an outline, holes.

Three traps, none of them local to the function that trips over them:

* **`plane_dist` and `2 - axis`.** `dims` is (x, y, z) and view order is its reverse,
  so the distance is `|v[0][axis] - cross| * dims[2 - axis]`, in level-0 planes. Get it
  wrong and either every annotation shows in every plane or none of them ever appear.
* **`Drag::on_ann`.** `slice` takes the drag back for panning unless the annotations layer
  claims it, so every drag variant the annotations own has to be in that one predicate. Miss
  one and the tool half-works: the stroke starts and the view pans.
* **`App::mode_target()`.** An overlay doc's `slice()` never runs — `App::tiles` filters
  `overlay_on.is_none()` — so an annotation owned by a label layer could never be drawn or
  picked. The keys, the pane and the paste branch all resolve through the host. Route
  one of them off `self.active` again and the tools go quiet the moment someone clicks
  the labels row.

**Round-trip, as a dataframe.** `export` writes **one row per vertex**, carrying both
the level-0 pixel index and the physical position of every dimension, so the clipboard
is a table rather than a document:

| id | shape_type | vertex | axis | label | color | t | z | y | x | z_um | y_um | x_um | size | size_unit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | rectangle | 0 | 0 | | #e1aa553c | 0 | 118 | 89.37 | 85.94 | 59.02 | 32.21 | 30.97 | 318.27 | µm² |
| 0 | rectangle | 1 | 0 | | #e1aa553c | 0 | 118 | 132.24 | 143.10 | 59.02 | 47.66 | 51.57 | 318.27 | µm² |
| 1 | point | 0 | 0 | | #77c4883c | 0 | 118 | 179.87 | 174.85 | 59.02 | 64.82 | 63.02 | | |

```python
df = pd.DataFrame(json.loads(text))
g = df[df.shape_type != "point"].groupby("id", sort=False)
viewer.add_shapes([d[list("tzyx")].values for _, d in g],
                  shape_type=[d.shape_type.iloc[0] for _, d in g])
viewer.add_points(df[df.shape_type == "point"][list("tzyx")].values)
```

Rows sharing an `id` are one annotation, in vertex order — that is all `import` needs. `color`
is `Color32::to_hex`, `#rrggbbaa`, and its alpha *is* the fill: one picker covers both
and an unfilled shape is just alpha 0. `size` is `size_of`, and an area takes the micron
conversion **twice**, so a nanometre store's µm² are not out by a factor of a thousand.
The micron columns are output only, and a store with no declared unit gets **nulls**
there rather than a made-up number.

napari puts pixel *centres* on integers, so a normalised coordinate loses a half on the
way out and gains it back on the way in. The **plane axis is snapped** to its slice and
the in-plane ones stay fractional: round the plane axis the naive way and an annotation can
come back half a voxel out, which is exactly the `on_plane` tolerance — it pastes
successfully and never draws.

**The pane** (`App::ann_panel`) is a `SidePanel::right`, not a window: a right panel
shrinks the central rect, so the canvas is never covered. Its table is a hand-rolled
`Grid`, because `egui_extras` is not a dependency here and `TableBuilder` would make it
one, and it **sorts an index vec, never `anns`** (`sort_order`) — the export's `id` is a
position in that list. `Doc::hover` is the two-way selection sync between the table and
the canvas; the pane paints *before* the canvas, so whoever writes it also calls
`request_repaint`, or the highlight only appears while the mouse is still moving.

**The pane is only on screen in 2D**, and that is the whole signal that the tools are
gone: it used to stay open in Ortho with a greyed-out palette and a line explaining
itself, which says the same thing worse. `App::ann_shown` is the one predicate behind
it — `self.ann` is what the user *asked for* and survives a trip through Ortho, so
coming back to 2D reopens a pane that was open, and the button, the pane and the mode
can never disagree. The button toggles what is on screen rather than that hidden
intent, and opening it from Ortho calls `set_mode(Mode::Two)`: asking for the pane is
asking for the mode that can use it. With nothing open there is no mode to disagree
with (`is_none_or`), or the button would be dead on the empty gallery. Annotations are
still *drawn* in Ortho and 3D — `ann_draw` runs regardless — they just cannot be edited
there.

Deliberately not done: rotation handles (a rotated rectangle is a 4-vertex polygon),
redo, drag-to-reorder rows, 3D shapes, layers, holes in polygons, per-annotation visibility,
a floating pane, writing to the store.

## Input and the front of it

**Keyboard** is one `App::keys` block, guarded by `ctx.wants_keyboard_input()` — without
that guard every binding fires while the URL field has focus. `Tab` is taken with
`consume_key` rather than read, because it is also egui's focus key: read it and the
second press parks the focus in the text field and the whole keyboard goes quiet.

| key | action |
| --- | --- |
| pinch (touch) | zoom, around the gesture |
| `Shift`+wheel | z ∓1 on the canvas (the OS may report it as horizontal scroll, so both axes are summed) |
| `Ctrl`/`Alt`+wheel | t ∓1 |
| `↑` `.` / `↓` `,` | z ∓1 |
| `→` `←` | t ∓1 |
| `Space` | playback — or, with an annotation tool live, hold it to pan |
| `1` `2` `3` | 2D / Ortho / 3D |
| `F`, double-click | fit (`Doc::fit`: views and camera back to default) |
| `Tab` | sidebar |
| `A` | next annotation tool (2D only); `Enter` closes a shape or the selected stroke, `Esc` cancels, `Del` deletes |
| `Backspace` | drop the last polygon vertex, or delete the selected annotation |
| `Shift`+`Del` / `Backspace` | drop the vertex under the cursor |
| `Ctrl`+`Z` | undo the last change to the annotations |
| `Shift` / `Alt` + drag | square a shape off / grow it from its centre |
| wand: drag / `Shift` | widen the tolerance / take every matching region in view |
| right-click | menu for the annotation under the cursor |

**Space is the pan override.** With a tool live every drag on the canvas is drawing,
so there is no way back to the view without putting the tool down — holding Space is
that way (`Doc::slice` skips `ann_input` while it is held, and the drag falls through
to the pan branch it always had). Held, not pressed, because it modifies the drag: a
drag already in flight keeps whatever it started as, and `keys` leaves playback alone
while a tool is live, or the pan would play the timelapse under it.

z and t both go through `Doc::nudge_z` / `nudge_t`, which move level-0 indices; the
reload is `stream`'s existing `base_due` debounce, so a scrub does not chase itself.

**The canvas carries its own state.** `Doc::busy()` paints a 3 px bar along the tile's
top edge — a load is seconds long and used to show a black tile unless the Dev panel
happened to be open. On hover, `Doc::probe` reads the physical position and the channel
values under the cursor out of `Doc::detail`, falling back to `Doc::base` — the same
order the shader and the wand use, or a zoomed-in cursor reports the overview's blockier
value — de-quantised back through `Volume::range` (a label keeps the id in the byte). It
returns position only when the cursor is outside *every* loaded box, which is the honest
answer.

**Histograms** are 64 bins per channel on `Volume`, taken from the *packed* bytes at the
end of the image's first load only (`Acc::F32`, `bin = b >> 2`) and kept on `Doc::bins`
beside `norm`; later loads never bin again. Quantisation is linear, so this is the histogram the
f32 values would give — and it exists on the `Acc::U8` path too, which never sees them.
One pass over the volume, ~20 ms against a ~2 s load. `range_slider` paints them behind
the track with a log height so a long tail still shows, and `percentiles` reads the
0.1/99.9 points off the same bins for auto-contrast. A single-bin image would give a
zero-width window, so the window is opened to at least one bin
(`app::percentiles_ignore_the_tail`).

**Icons** are `egui-phosphor` 0.11 (the release pinned to egui 0.33), Fill variant, one
`add_to_fonts` in `App::new`. `iconed()` builds a `LayoutJob` so the glyph keeps its own
colour and the words take `Color32::PLACEHOLDER` — egui's "whatever this widget would
have used" — which is what keeps a disabled button's text dim. **Cost: +479 KB of wasm**
(6.55 → 7.03 MB, +7.3%), an unsubsetted `Phosphor-Fill.ttf`. Subset it with `pyftsubset`
and inline the nine lines of `add_to_fonts` if that ever matters.

The bindings are also listed in **Help** (top bar, before Dev), a window like the Dev
one. `App::help_panel` holds its own copy of the table — if it and `App::keys` ever
disagree, `keys` is the one that is right.

**Starting up** is two waits, and they want different things. The first is the 7 MB
wasm, which egui cannot draw over because egui is what is being fetched — that is the
`#boot` splash in `web/index.html`, and `main.rs` takes it down *when `WebRunner::start`
resolves*, never on a timer: a timer either uncovers a black page on a slow fetch or
hides a painted canvas on a fast one. A failed start writes the error into the splash,
since the canvas is blank and the panic hook only reaches the console. The second wait
is the first load of a deep-linked store, which has a `Doc` but no `base` yet;
`viewport` puts an `egui::Spinner` above `Doc::status` there, because a line of grey
text on black reads as broken rather than busy. Not a modal: a load is already
non-blocking — you can open a second image, or pan the one beside it — and a modal
would say otherwise.

The empty state is `App::gallery`: large text and one **Demo** button, which opens
every store in `app::EXAMPLES` at once, each in its own mode and optional colormap
(`App::demo`, which has to clear `Doc::fresh` — `on_image` otherwise forces 2D on a
first load; `Doc::cmap` is applied to every channel there). A label image always opens as an overlay on its host (`App::open_label`), 3D included. Dropped folders
(native; the browser only hands out a directory handle through the picker) and pasted
URLs open through `App::dropped` — a paste anywhere but a text field, so the launch
screen needs no aiming. eframe only delivers `Event::Paste` while the canvas itself has
focus (`install_copy_cut_paste` returns early otherwise), which on the web means after
one click on the page. A pasted *path* opens natively; the web clipboard only ever
carries text, and a folder there still needs the picker.

Deliberately not done: colormap swatches in the combo box (the coefficients live
in `shader.wgsl` and, for export, in `export::colormap` — a swatch could reuse that
copy now, but it is a second consumer of a formula that already has two homes; the
`Cmap::tint` dot covers it),
icons on the Dev panel or in place of the mode words, shortcut rebinding, a command
palette, keyframe export, a layout manager.

One glyph trap, the same one as for emoji: `∓` is **not** in egui's
bundled monospace font and renders as ▯. Phosphor covers the icons, not the symbols —
spell out anything like that, or check it in headless chromium.

## Export

The **Export** menu (`App::export_menu`, right end of the top bar) builds an
`export::Job` from the doc on screen and runs it like a load, reporting back as
`Msg::Exported`. Four things are not obvious:

* **The RGB is shaded on the CPU, not read back from the GPU.** `export::shade` ports the
  slice path of `shade()` from `shader.wgsl`, colormap coefficients included, so that a
  level-0 plane far bigger than the screen or a 3D texture can be rendered. It works from
  `ngff::load_raw` (the f32 the loader assembles *before* quantisation, factored out of
  `load_roi` as `fill`), so it is finer than the GPU's u8 path. **Two copies of one
  formula**: change a colormap or the blend in the shader and `export.rs` has to follow.
  Label overlays are painted when one of their levels has the export level's grid
  (`twin`), and named as skipped otherwise.
* **`tiff.rs` exists so that nothing ever seeks.** Every page is the same size, so every
  IFD offset is known before the first byte is written. That is what lets a datacube
  stream plane by plane into a browser `FileSystemWritableFileStream`, which is async and
  so cannot sit behind the sync `Write + Seek` the `tiff` crate's encoder needs. That
  crate is a **dev-dependency**: the tests read the writer's output back through its
  decoder, an independent reader. It caught one bug already (a description short enough
  to fit the BigTIFF value field must be stored there, not pointed at). It rejects
  non-ASCII in an ASCII tag. tifffile and Bio-Formats accept the UTF-8 `µm` the OME-XML
  carries, so the tests use ASCII descriptions.
* **One folder, not a save dialog per file.** `store::export_dir` asks for a directory
  once a session (`showDirectoryPicker`, readwrite) and `Sink::open` creates files in
  it. An Ortho export makes seven files, and a save dialog per file would also lose the
  user gesture after the first. Without the API (`Sink::Mem`) each file is held whole
  and downloaded through a Blob, refused over `MEM_BUDGET`. Where the API exists the menu
  offers **Save to folder / Download** (`ExportUi::folder`), passed to `export_dir`
  and honoured by `Sink::open`; the picked folder is kept either way.
* **The 3D screenshot needs frames to keep coming.** eframe's web runner captures a frame
  or two after `ViewportCommand::Screenshot` and reads it back asynchronously, so
  `ExportUi::shooting` keeps requesting repaints until `Event::Screenshot` arrives. An
  idle canvas never delivers it. The shot includes the view's hint text, which egui
  paints on the canvas.

Browser check: serve a `trunk build` and drive it with playwright as in
[Browser checks](#browser-checks). Use
`window.showDirectoryPicker = async () => navigator.storage.getDirectory()` as an
init script to exercise the streaming path against the origin-private file system, or
delete `showDirectoryPicker` to get the download fallback.

## Codec landmines

All of these cost real debugging. Do not "simplify" them without reading this.

**Block offsets in a blosc chunk are not in increasing order.** You cannot take the next
offset as the current block's end. A real IDR chunk has offsets `[7435, 36, 4023, 12916,
2895]`. The stream count comes from blosc's own rule (`blosc_d` in c-blosc):

```
split   = (flags & 0x10) == 0            # bit 4 is "dont_split"
nsplits = split && typesize <= 16 && blocksize/typesize >= 128 && !leftover
          ? typesize : 1
```

then read exactly that many length-prefixed streams from the offset. A stream whose
length equals `neblock` is stored uncompressed.

**Compressor ids in the header are *format* codes, not compcodes:**
`0 blosclz, 1 lz4, 2 snappy, 3 zlib, 4 zstd`. Getting this wrong silently picks the
wrong decompressor.

**Byte shuffle is a no-op at typesize 1; bit shuffle is not.** c-blosc gates `doshuffle`
on `typesize > 1` but `dobitshuffle` only on `blocksize >= typesize`. Skipping bitshuffle
at typesize 1 turns a uint8 image into noise.

**Blosc skips bitshuffle entirely** unless the block holds a whole number of 8-element
groups (`blosc_internal_bitshuffle`). Applying it anyway corrupts the tail block.

**Bitshuffle is a plain full bit transpose**, LSB-first: `out_bit = B * n + i` for bit
`B` of element `i`. Derived empirically against the reference; the three-step
`trans_byte_elem → trans_bit_byte → trans_bitrow_eight` composition reduces to it.
`bitunshuffle` does it eight elements per `u64` (an 8x8 bit-matrix transpose): on a real
LSFM chunk (1 MB uint16, bitshuffle+zstd) the old per-bit loop was 8.7 ms of a 13.2 ms
decode, now 0.9 ms of 4.9 ms. `codec::chunk_stopwatch` (`BENCH_SHARD=<shard file>`)
times one chunk; `loader_stopwatch` takes a local path in `BENCH_STORE`.

**Chunk shapes can exceed the array.** Some IDR v0.5 arrays are 64×64 with a 2048×2048
chunk. `Array::clipped()` gives the in-bounds box and `decode` only materialises that —
otherwise one chunk allocates 167 MB and the tab dies.

**Sharding** (`sharding_indexed`): index of `(offset, len)` u64 pairs, at the end unless
`index_location` says start, plus 4 bytes when `index_codecs` include crc32c.
`offset == u64::MAX` means an empty inner chunk (use the fill value). `Array::place` walks
only the in-bounds part of each inner chunk — shards here are mostly padding.

## Metadata

`ome_zarr_metadata` reads multiscales, axes, coordinate transforms, labels,
`image-label`, plates, wells and the bioformats2raw layout. `parse_ome` normalises its
v0.4 and v0.5 types (distinct, identical field sets) into one `Ome` struct.

Two deliberate exceptions:

* **`omero` is removed from the attributes before the strict parse** and read loosely.
  The crate's `Color::from_str` demands exactly 6 characters, and `Window` demands all
  four of min/max/start/end — either failure would otherwise take the axes and scales
  down with it, since they are in the same document.
* **Pre-0.4 files** have no `axes` and a version the crate refuses. `legacy()` picks up
  levels, scales, labels and the `image-label` flag; the caller falls back to the
  canonical `tczyx` tail by rank. `Image::legacy` surfaces this in the UI rather than
  degrading silently.

Where a bioformats2raw container declares `series`, that list is used; otherwise paths
are probed until one 404s.

## Why not zarrs

`zarrs` is the real Zarr library, and its `blosc` feature pulls `blosc-src` → C
zstd/lz4/zlib/snappy. Reproduced here:

```
zarrs 0.23, default features       → error: failed to run custom build command for `zstd-sys`
                                     error occurred in cc-rs: failed to find tool "clang"
zarrs, no-default + ["blosc", …]   → same
zarrs, no-default + ["gzip", …]    → builds for wasm32 fine
```

The pure-Rust `blusc 0.0.6` (which zarrs also depends on) panics on real IDR data —
`internal/mod.rs:642` computes `bstarts[i + 1] - src_offset`, the exact unordered-offset
bug documented above, and underflows. Revisit if that is fixed upstream.

**That build error was only a missing `clang`.** With `clang` and `lld` installed,
`zstd-sys` compiles and links for `wasm32-unknown-unknown` and the resulting page runs:
`--features libzstd` was checked in headless chromium against `idr0066` and came out
pixel-identical to the pure-Rust build in both 2D and Ortho, for +3.4% wasm size
(6.57 → 6.79 MB, measured *before* the icon font landed — the current build is ~7 MB,
so the sizes here and under **Icons** are off different baselines and do not add).
So the argument against a C dependency is a *toolchain* one — anyone
building this needs clang, and CI would too — not a "wasm cannot do it" one. Treat the
`zarrs` verdict above the same way: untested since, and worth re-running.

## Testing

`cargo test` — no network, every fixture inline. CI runs it on every push
(`.github/workflows/test.yml`):

| test | pins |
| --- | --- |
| `codec::unshuffle_inverts_the_shuffle` | the byte shuffle at typesizes 2/3/4/8, ragged tail included |
| `codec::bitunshuffle_matches_the_bit_definition` | the 8x8-transpose `bitunshuffle` equals the one-bit-at-a-time definition at typesizes 1/2/3/4/8 |
| `zarr::blosc_zstd_bitshuffle_roundtrip` | zstd + bitshuffle against a 361-byte **c-blosc** encoding, inline in the test |
| `zarr::sharding_indexed` | a hand-built shard with an empty inner chunk, a partial read of one inner chunk against the whole-shard decode, and a strided want reaching only the inner chunks holding a sample |
| `ngff::chunk_ids_skips_the_chunks_a_step_jumps_over` | a `zstep` skips whole chunks, and its phase is the ROI's origin |
| `zarr::chunk_larger_than_array` | clipping when the chunk shape exceeds the array |
| `ngff::parses_v0_5` / `parses_pre_0_4` | both metadata paths |
| `ngff::bad_omero_does_not_poison_the_parse` | a malformed colour must not cost the axes |
| `ngff::loads_the_sample_dataset` | *(`#[ignore]`d, network)* end-to-end load of a public IDR store |
| `ngff::cached_volume_matches_the_load_it_replaces` | *(`#[ignore]`d, network)* a volume-cache hit equals the load it stands in for, and a different quantisation range does not hit |
| `ngff::eviction_keeps_what_was_used_last` | going over budget drops the least recently *used* entry, not the least recently inserted — a hit has to bump the tick |
| `app::shuffled_colours_go_only_to_visible_channels_and_stay_distinct` | **Shuffle colours** deals the default palette to the channels that are on, no repeats while it lasts, and leaves the hidden ones alone |
| `app::percentiles_ignore_the_tail` | the bin → value mapping for auto-contrast: a spike gives back its bin's centre, a tail does not drag the window open, and a single bin still opens to one bin's width |
| `ngff::a_made_up_level_samples_the_stored_one` | *(`#[ignore]`d, network)* a strided level equals the stored level sampled at the stride, on x, y and z |
| `ngff::a_picked_channel_fills_its_own_slot` | *(`#[ignore]`d, network)* a load of channel 1 alone equals channel 1 of a load of both |
| `ngff::roi_matches_the_full_read` | *(`#[ignore]`d, network)* a streamed tile equals the same window of a full read |
| `ngff::timepoint_picks_its_own_plane` | *(`#[ignore]`d, network)* `t` on a real tczyx store: two timepoints differ, and a tile matches the full read at that `t` |
| `app::smoothing_keeps_the_stroke_it_was_given` | RDP keeps the ends and never strays past its tolerance, Chaikin rounds the corner without moving the ends, and zero is a no-op |
| `app::sorting_the_table_does_not_renumber_the_marks` | the table sorts an index vec, so `export`'s ids survive a sort by size |
| `app::annotations_land_where_they_were_drawn` | plane visibility and the fade distance with the `2 - axis` trap in them, the hit test picking a vertex over an edge and a fill over neither, and ear clipping covering a concave polygon exactly once |
| `app::ear_clipping_finishes_whatever_it_is_given` | a duplicated vertex, a self-crossing bowtie, two points, four identical points and four collinear ones all terminate and consume the whole polygon |
| `app::wand_smoothing_rounds_the_staircase_it_traced` | a traced disc's perimeter comes down (a staircase is 4·2R against the circle's π·2R), the smoothed ring stays near the one it came from, sigma 0 is a no-op, and the area survives on a five-pixel band where a plain Gaussian ate 12% of it |
| `app::a_diagonal_pinch_still_triangulates` | a region touching itself diagonally comes back with no repeated vertex, so `ear_clip` covers it in `n-2` triangles instead of giving up and filling a wedge |
| `app::wand_traces_the_region_it_filled` | the traced outline encloses exactly the pixels the fill took — area, and every pixel centre on the right side of it — over a concave region, a single pixel, and a diagonal touch that must stay two regions — and that `thin` keeps the single pixel's square where plain RDP loses it |
| `app::annotations_round_trip_through_json` | an exported table reads back as the same annotations, in the same planes and colours, and its micron columns follow the voxel size — nulls when the store declares no unit |
| `tiff::pages_read_back` | classic and BigTIFF, u16 planes and an RGB page with odd sizes, read back through the `tiff` crate |
| `tiff::imagej_refuses_what_it_cannot_hold` | an ImageJ file past 4 GB is an error, an OME one turns BigTIFF |
| `export::cpu_shade_matches_the_window` | the window, gamma, gray/viridis ends and label transparency of the CPU shade |
| `export::scale_bar_lands_on_a_nice_length` | the round length, and the bar's pixels where it says |
| `ngff::raw_plane_matches_the_quantised_load` | *(`#[ignore]`d, network)* `load_raw` quantised against the measured range is `load_roi`, byte for byte |
| `export::exports_a_real_store` | *(`#[ignore]`d, network)* an Ortho slice export and an ImageJ cube, with page counts and sizes checked; `OXIZARR_EXPORT_DIR` keeps the files |
| `ngff::place_lands_every_voxel_where_the_full_array_has_it` | `Acc::place`'s row copies, over a full tczyx grid with a pinned axis and chunks clipping at every edge — at `zstep` 1, 2 and 3, so a step has to keep its phase across a chunk boundary |

`roi_matches_the_full_read` is the important one — it is what makes streaming safe, and
it covers both accumulators at once: the full read takes the `f32` path, the tile takes
the `u8` one, and their bytes must match. **It needs the network, so CI does not run
it.** Run the network tests by hand on both sides of anything that touches the loader:

```sh
cargo test --release -- --ignored --skip loader_stopwatch --skip timepoint_picks
```

`ngff::loader_stopwatch` is `#[ignore]`d because it hits the network. It is a stopwatch,
not an assertion — run it on both sides of a change.

**Nothing reads a dataset off this machine any more.** Three `ngff` tests used to hold
an absolute path into one home directory, so the suite passed there and panicked
everywhere else — including CI, which is why the workflow added in 038448b had never
actually been green. They now read a public IDR store over HTTP through
`ngff::tests::sample()` (`$OXIZARR_STORE` overrides it), `#[ignore]`d with the other
network tests. One z plane of level 2 is one shard per channel, so all three together
are about a second.

The codec test went the other way, because a decoder pin wants ground truth an
independent encoder produced, not a store that might change: its chunk is 361 bytes of
c-blosc output pasted into the test, with the `uv` one-liner that made it in the
doc comment. Regenerate it the same way if it ever needs to change.

### Browser checks

Rendering can only be verified in a browser. The harness used throughout:

```sh
trunk build --release --dist /tmp/pwdist --public-url /dist/
# serve a dir containing dist -> /tmp/pwdist, then drive chromium headless
uv run --with playwright python scripts/shot.py "http://localhost:8731/dist/#<store url>" out.png 30000
```

with `--enable-unsafe-swiftshader --use-angle=swiftshader`, which exercises the **WebGL2
fallback** path (headless chromium has no WebGPU). Sweeping the IDR v0.5 catalog plus a
v0.4 and a v0.1 dataset is how every format bug above was found. The catalog is at
<https://idr.github.io/ome-ngff-samples/>; the three usually worth a pass are

```
https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0062A/6001240_labels.zarr   # sharded, labels
https://livingobjects.ebi.ac.uk/idr/zarr/v0.4/idr0062A/6001247.zarr          # unsharded, labels
https://livingobjects.ebi.ac.uk/idr/zarr/v0.1/179706.zarr                    # pre-0.4, 329 t
```

`scripts/shot.py` echoes the console and exits non-zero if the page logged an error. A handful
of 404s is normal — that is how bioformats2raw series and label paths are probed.

For a rendering change, build the previous commit to a second `--dist` and diff the
canvas region of the two screenshots; the loader rewrite above was checked that way
against `idr0062A/6001240_labels` and came out pixel-identical.

**If `trunk serve` is running in another terminal it rebuilds `dist/` underneath you**,
which blanks test pages and causes intermittent `No such file or directory` build
failures. Build to a private `--dist` directory instead of fighting it.

## Ceilings

Most of these carry a `ponytail:` comment in the source where they sit, so `grep -rn
"ponytail:" src/` is the version that cannot go stale. This section adds the two design
limits that have no single line to hang a comment on, and the one refusal that is a
decision rather than a shortcut.

Each `ponytail:` in the source, in one line (`wand_in` carries two):

| where | ceiling |
| --- | --- |
| `ngff.rs` `Lru::insert` | eviction sorts every key on overflow instead of keeping an intrusive list |
| `ngff.rs` `fetch_chunk` | fixed 64 KB bridge between inner-chunk spans; tune it if the Dev panel shows request storms |
| `shader.wgsl` | the isosurface field is `textureLoad`, so the surface and its normals are nearest-sampled |
| `app.rs` `ear_clip` | O(n²), no hole support — a traced region runs to hundreds of vertices |
| `app.rs` `blur_ring` | one Gaussian pass plus an area-restoring scale, not Taubin's λ\|μ |
| `app.rs` `Doc::wand_in` | the flood is clamped to the visible box, and takes at most 64 regions a click |
| `app.rs` `FADE` | the ghost depth either side of the slice is fixed, not a setting |

And the two with no line of their own:

* *(no marker)* Zarr v2 filters and blosclz are not implemented; 3D composite has no
  lighting.
* *(no marker)* The coarsest pyramid level must fit in one 3D texture — or the
  viewport offers **Build a coarser level on the fly** (`Doc::build_pyramid`).
  `Image::extend_pyramid` appends made-up levels: the stored coarsest one again,
  with a `Level::stride` per axis and the scale multiplied to match, so everything
  that reads `dims`/`voxel`/`grain` sees an ordinary level. `want_of` turns the stride
  into `Want::step` on x, y and z, which is why `Acc::place` strides its fastest-axis
  run too. Keep `Level::path` the stored one: it is the chunk key. Nearest sampling,
  and the first load reads every chunk of the stored level — hence a button.

The big one, which is a deliberate refusal rather than a shortcut:

* **Decompression is single-threaded and is ~85% of a load.** `ruzstd` runs at about
  145 MB/s; libzstd does ~10× that, and is now one `--features libzstd` away, but it
  needs a C toolchain, which is the whole reason for
  [Why no zarrs](#why-not-zarrs) — measured numbers above. The work is embarrassingly parallel per
  chunk, so the real fix is threads — `wasm-bindgen-rayon` over the chunk loop. That
  costs a nightly toolchain (`-Z build-std`, `+atomics,+bulk-memory,+mutable-globals`)
  and COOP/COEP cross-origin isolation, and under `COEP: require-corp` every remote
  store must serve CORS or CORP headers or the fetch fails outright — in a viewer whose
  point is pasting arbitrary URLs, that is a functional regression traded for speed.
  Deliberately not taken. Revisit if a pure-Rust zstd gets fast, or if the deployment
  is ever a known-good origin.
