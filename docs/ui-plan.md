# UI / UX plan

Where the interface stood, what to change, in the order worth doing it.
**Items 1–15 are implemented**; what the code ended up doing, and why, is in
`CLAUDE.md` under "Input and the front of it". The "Not doing" list below still is not
done, deliberately. `CLAUDE.md` describes the machine; this describes the front of it.

Two things came out differently from the plan. The histogram is taken from the *packed*
bytes rather than the `Acc::F32` pass that discovers `Doc::norm`, because that pass only
runs on the first load — bins from it would be missing on every streamed one, and one
extra pass over `u8` costs ~20 ms. And `Tab` has to be taken with `consume_key`: it is
egui's focus key, so merely reading it lets the second press park the focus in the URL
field and silence every other binding.

## Where it stands

The renderer does the interesting work; the UI is a sidebar full of sliders. Concretely:

* **Zero keyboard handling.** `grep -rn "Key::" src/` returns nothing. Scroll is zoom,
  drag is pan or orbit, and that is the whole input vocabulary.
* **Everything lives in the sidebar.** Mode (`App::setup`), z, t, channels
  (`Doc::controls`). Scrubbing a z-stack means moving the mouse off the image, across
  the panel, onto a slider, fifty times a minute.
* **Clicking in 2D does nothing.** `Doc::slice` gates crosshair movement on
  `mode == Mode::Ortho`.
* **Load feedback is in the Dev panel**, which is off by default. A 4 s Ortho load shows
  a black tile and a small status line in a sidebar that may be closed. `Doc::busy()`
  already returns `(what, progress)` — it is simply not wired anywhere a user looks.
* **Cold start is a text field.** The app opens with one hardcoded IDR URL prefilled and
  a black canvas. Nothing renders until you already know a store URL.

## Keyboard

Worth it, for one reason: **z and t scrubbing**. Fiji, napari and neuroglancer all put
stack navigation on keys or the wheel because it is the action you repeat constantly.
Everything else can stay mouse-driven.

All bindings guarded by `!ctx.wants_keyboard_input()`, or the URL field stops working.
One `ctx.input` block at the top of `App::update`, acting on `self.docs[self.active]`.

| key | action | note |
| --- | --- | --- |
| `Shift`+wheel | z scrub on the canvas | **the one to ship first** |
| `Ctrl`/`Alt`+wheel | t scrub on the canvas | |
| `↑` `↓` / `,` `.` | z ∓1 | |
| `←` `→` | t ∓1 | |
| `Space` | toggle playback | already a button in `Doc::controls` |
| `1` `2` `3` | 2D / Ortho / 3D | mode is buried in the sidebar |
| `F`, or double-click | fit view (reset pan + zoom) | there is currently no way back |
| `Tab` | toggle sidebar | reclaim the screen |

`Shift`+wheel is a branch on `i.modifiers.shift` inside the wheel block `Doc::slice`
already owns, and reuses the existing `base_due` debounce. No new streaming logic.

Skipped: chorded shortcuts, a rebinding system. A `?` overlay listing the table above is
worth it only once the list stops changing.

## Icons: egui-phosphor

```toml
egui-phosphor = "0.11"   # 0.14 targets egui 0.36; 0.11 is the one pinned to egui 0.33
```

`egui_phosphor::add_to_fonts(&mut fonts, Variant::Regular)` in `App::new`, beside the
existing `style()` call, then `egui_phosphor::regular::EYE` as an ordinary `&str` in any
label. 1531 icons; every one named below was checked to exist in 0.11.

**Cost: `Phosphor.ttf` is 488 KB, embedded whole.** Against a 6.57 MB wasm bundle that is
~7% — twice what `--features libzstd` costs. The crate does no subsetting. If that matters,
subset the TTF to the dozen glyphs actually used (`pyftsubset`, a few KB) and vendor it;
`add_to_fonts` is nine lines and trivial to inline against a local font.

| where | icon |
| --- | --- |
| channel visibility (`channel_ui`, currently a bare checkbox) | `EYE` / `EYE_SLASH` |
| playback toggle (currently `▶` even while playing) | `PLAY` / `PAUSE` |
| close an image (currently `×`) | `X` |
| open remote / open local | `LINK` / `FOLDER_OPEN` |
| Setup / Dev in the top bar | `SLIDERS` / `BUG` |
| fit view | `ARROWS_OUT` |
| auto-contrast | `MAGIC_WAND` |
| 2D / Ortho / 3D | `SQUARES_FOUR` / `CROSSHAIR` / `CUBE`, **beside the words, not instead of them** |
| empty-state gallery heading | `MICROSCOPE` |

Emoji are fine too, with one caveat that will bite silently: egui's bundled emoji font is
**monochrome** and covers a subset. Anything outside it renders as ▯, and a native build
can cover a glyph the wasm build does not — so check any emoji in headless chromium
before shipping it. Phosphor glyphs have no such problem, which is the reason to prefer
them for anything load-bearing (a button you must be able to find) and to keep emoji for
decoration (the empty state, section headings, the About line).

## The plan

### Tier 1 — friction that exists today

1. **`Shift`+wheel = z, `Ctrl`/`Alt`+wheel = t** in `Doc::slice`.
2. **Keyboard table above** — one `ctx.input` block in `App::update`.
3. **Double-click / `F` to fit.** Reset `views[axis]` to default. No recovery exists today.
4. **Busy state on the canvas.** `Doc::busy()` already returns `(what, progress)`; paint
   it as a thin bar at the tile's top edge. Data is there, it is only wired to Dev.
5. **Cursor readout.** On hover in `Doc::slice`, show `x, y, z` in physical units (the
   `rescale`/`unit` machinery behind the scale bar already exists) plus the voxel value
   under the cursor, from `self.base`. Bottom-right of the tile, monospace, matching the
   existing `XY ×1.2` overlay. Table stakes for a scientific viewer.

### Tier 2 — makes it a viewer, not a demo

6. **Sample gallery on the empty state.** Replace the blank central panel with the three
   stores from `CLAUDE.md` (v0.5 sharded labels, v0.4, v0.1) as one-click buttons. The
   single biggest change to first impression: right now the front door is an empty text box.
7. **Drag and drop.** `ctx.input(|i| i.raw.dropped_files)` — handles a dropped folder and
   dropped URL text, ~10 lines, and removes the paste step entirely.
8. **Histogram behind the contrast slider.** `range_slider` is already a hand-painted
   widget; 64 bins behind the track is a few `rect_filled` calls. The bins come free from
   the pass that already discovers `Doc::norm` on the `Acc::F32` path — store `[u32; 64]`
   per channel on `Volume`. Both genuinely useful and the thing that makes the panel look
   serious.
9. **Auto-contrast** (`MAGIC_WAND`, 0.1/99.9 percentile from those bins) and **solo/mute**
   (alt-click a channel's eye soloes it). Two lines each once 8 exists.
10. **Click in 2D sets the crosshair.** Changes nothing in 2D, but switching to Ortho then
    lands where you were looking instead of at the volume centre.

### Tier 3 — cosmetics

Highest return per minute in the whole document, and independent of everything above:

11. **One accent colour** in `style()`. Text sizes and spacing are set there; `visuals` is
    left at egui default blue. Setting `selection.bg_fill` and `widgets.active` makes every
    selectable label, slider handle and combo agree. The difference between "an egui app"
    and "a designed thing".
12. **A colour dot per channel.** `Cmap::tint()` already returns exactly this and is only
    used to tint label text today. An 8 px `circle_filled` in front of the name makes the
    channel list scannable at a glance. Free — the data is already there.
13. **Monospace for numbers.** The `XY ×1.2` overlay is `FontId::monospace`; the
    range-slider readout is proportional, so its digits jitter as you drag. Match them.
14. Rounded corners and a slightly lifted panel fill — two fields in `visuals`.
15. Playback speed control. Playback is load-rate-limited today, so an fps knob could only
    ever slow it down. Low value until loads get faster.

### Not doing

* **Colormap swatches in the combo box.** The polynomial coefficients live only in
  `shader.wgsl`; a swatch needs them in Rust too — two copies of the same constants that
  will drift. The `Cmap::tint()` dot (12) gets 80% of it for nothing.
* Icons on the Dev panel — it is diagnostics, text is correct.
* Icons *instead of* the mode words. "2D / Ortho / 3D" are shorter and clearer than any
  pictogram for them.
* Shortcut rebinding, a command palette, keyframe export, a layout manager.
* ~~A help modal~~ — asked for after the fact, and built: the **Help** window in the
  top bar. The list had stopped changing by then, which was the condition.

## Order

Items 1–5 are one session and cover every complaint above. 11–13 are half an hour and
change the look more than anything else on the list — worth doing first if the goal is
that it *feels* different. 6–8 are what make it look like a tool worth opening.
