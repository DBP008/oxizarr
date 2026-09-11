// One shader for all modes: an axis-aligned slice, or a ray-march (max, mean or
// front-to-back composite).
// Two volumes are bound: `base` covers the whole image at a coarse level, `det`
// covers the region currently in view at a finer one. Sampling prefers `det`
// wherever it reaches, so panning and zooming never show a hole.
// Channels are interleaved along z in both: layer = z * nc + c.

struct Uni {
  inv_vp: mat4x4<f32>,
  cam:    vec4<f32>,  // xyz: eye in unit-cube space, w: 0 = slice, 1 = raycast
  p0:     vec4<f32>,  // x: slice axis (0=z 1=y 2=x), y: slice pos, z: nc, w: steps
  p1:     vec4<f32>,  // slice view transform: offset.xy, scale.xy
  base:   vec4<f32>,  // base dims xyz, gamma
  det:    vec4<f32>,  // detail dims xyz, 1 if a detail volume is bound
  dmin:   vec4<f32>,  // detail box lower corner, in 0..1 of the image
  dmax:   vec4<f32>,  // detail box upper corner
  bmin:   vec4<f32>,  // base box lower corner (the whole image, or the z slab in 2D)
  bmax:   vec4<f32>,  // base box upper corner
  misc:   vec4<f32>,  // x: overlay opacity, y: 1 when drawn as an overlay,
                      // z: ray technique (0 max, 1 mean, 2 composite,
                      // 3 isosurface), w: density or iso level
  color:  array<vec4<f32>, 16>,  // rgb + on
  win:    array<vec4<f32>, 16>,  // lo, hi (0..1 of stored range), colormap index, _
};
@group(0) @binding(0) var<uniform> u: Uni;
@group(0) @binding(1) var base_tex: texture_3d<f32>;
@group(0) @binding(2) var det_tex: texture_3d<f32>;

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
  // one oversized triangle covering the viewport
  let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0;
  var o: VOut;
  o.uv = uv;
  o.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  return o;
}

fn nc() -> i32 { return i32(u.p0.z); }

// p is in normalised image space (x,y,z in 0..1); returns raw 0..1 intensity.
fn fetch(p: vec3<f32>, c: i32) -> f32 {
  if (u.det.w > 0.5 && all(p >= u.dmin.xyz) && all(p < u.dmax.xyz)) {
    let q = (p - u.dmin.xyz) / max(u.dmax.xyz - u.dmin.xyz, vec3<f32>(1e-9));
    let v = vec3<i32>(clamp(q, vec3<f32>(0.0), vec3<f32>(0.999999)) * u.det.xyz);
    return textureLoad(det_tex, vec3<i32>(v.x, v.y, v.z * nc() + c), 0).r;
  }
  // the base is a box too: in 2D it is one z slab, so that opening an image does
  // not have to read every plane of a level that never downsamples z
  let b = (p - u.bmin.xyz) / max(u.bmax.xyz - u.bmin.xyz, vec3<f32>(1e-9));
  let v = vec3<i32>(clamp(b, vec3<f32>(0.0), vec3<f32>(0.999999)) * u.base.xyz);
  return textureLoad(base_tex, vec3<i32>(v.x, v.y, v.z * nc() + c), 0).r;
}

fn inside(p: vec3<f32>) -> bool {
  return all(p >= vec3<f32>(0.0)) && all(p <= vec3<f32>(1.0));
}

// Polynomial fits of the matplotlib colormaps (Matt Zucker's least-squares coefficients).
fn poly(t: f32, c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, c3: vec3<f32>,
        c4: vec3<f32>, c5: vec3<f32>, c6: vec3<f32>) -> vec3<f32> {
  return clamp(c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6))))),
               vec3<f32>(0.0), vec3<f32>(1.0));
}

fn hsv(h: f32, s: f32, v: f32) -> vec3<f32> {
  let k = fract(h + vec3<f32>(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0;
  return v * mix(vec3<f32>(1.0), clamp(abs(k - 3.0) - 1.0, vec3<f32>(0.0), vec3<f32>(1.0)), s);
}

// A distinct colour per label id, spread around the wheel by the golden ratio so
// neighbouring ids never land on neighbouring hues.
fn label_color(n: i32) -> vec3<f32> {
  return hsv(fract(f32(n) * 0.6180339887), 0.72, 1.0);
}

fn colormap(id: i32, t: f32, solid: vec3<f32>) -> vec3<f32> {
  switch (id) {
    case 1: { return vec3<f32>(t); }
    case 2: {
      return poly(t, vec3<f32>(0.2777, 0.0054, 0.3341), vec3<f32>(0.1051, 1.4046, 1.3846),
        vec3<f32>(-0.3309, 0.2148, 0.0951), vec3<f32>(-4.6342, -5.7991, -19.3324),
        vec3<f32>(6.2283, 14.1799, 56.6906), vec3<f32>(4.7764, -13.7451, -65.3530),
        vec3<f32>(-5.4355, 4.6459, 26.3124));
    }
    case 3: {
      return poly(t, vec3<f32>(0.0587, 0.0233, 0.5433), vec3<f32>(2.1765, 0.2384, 0.7540),
        vec3<f32>(-2.6895, -7.4559, 3.1108), vec3<f32>(6.1303, 42.3462, -28.5189),
        vec3<f32>(-11.1074, -82.6663, 60.1398), vec3<f32>(10.0231, 71.4136, -54.0722),
        vec3<f32>(-3.6587, -22.9315, 18.1919));
    }
    case 4: {
      return poly(t, vec3<f32>(0.0002, 0.0017, -0.0195), vec3<f32>(0.1065, 0.5640, 3.9327),
        vec3<f32>(11.6025, -3.9729, -15.9424), vec3<f32>(-41.7040, 17.4364, 44.3541),
        vec3<f32>(77.1629, -33.4024, -81.8073), vec3<f32>(-71.3194, 32.6261, 73.2095),
        vec3<f32>(25.1311, -12.2427, -23.0703));
    }
    case 5: {
      return poly(t, vec3<f32>(-0.0021, -0.0007, -0.0054), vec3<f32>(0.2517, 0.6775, 2.4940),
        vec3<f32>(8.3537, -3.5777, 0.3145), vec3<f32>(-27.6687, 14.2647, -13.6492),
        vec3<f32>(52.1761, -27.9436, 12.9442), vec3<f32>(-50.7685, 29.0466, 4.2342),
        vec3<f32>(18.6557, -11.4898, -5.6020));
    }
    default: { return solid * t; }
  }
}

// Returns the composited colour and how much of the pixel it covers, which is what
// an overlay blends with.
fn shade(inten: array<f32, 16>) -> vec4<f32> {
  var v = inten;
  var n_on = 0;
  for (var c = 0; c < nc(); c = c + 1) {
    if (u.color[c].w >= 0.5) { n_on = n_on + 1; }
  }
  var acc = vec3<f32>(0.0);
  var cov = 0.0;
  for (var c = 0; c < nc(); c = c + 1) {
    if (u.color[c].w < 0.5) { continue; }
    let w = u.win[c];
    let id = i32(w.z);
    if (id == 6) {
      // labels: the stored byte is the id itself, and 0 is background
      let n = i32(round(v[c] * 255.0));
      if (n == 0) { continue; }
      acc += label_color(n);
      cov = 1.0;
      continue;
    }
    let t = pow(clamp((v[c] - w.x) / max(w.y - w.x, 1e-6), 0.0, 1.0), u.base.w);
    var rgb = colormap(id, t, u.color[c].xyz);
    // overlaid colormaps have to fade to black or their floor colour washes out
    // the other channels; on its own a colormap is shown as it really is
    if (n_on > 1 && id > 1) { rgb = rgb * t; }
    acc += rgb;
    cov = max(cov, t);
  }
  return vec4<f32>(acc, cov);
}

// The coverage at a point: what the isosurface's threshold and its gradient both
// read, so the surface sits exactly where the pixel would have started to show.
fn field(p: vec3<f32>) -> f32 {
  var inten: array<f32, 16>;
  for (var c = 0; c < nc(); c = c + 1) { inten[c] = fetch(p, c); }
  return shade(inten).a;
}

// Opaque black for a normal pass, fully transparent for an overlay.
fn empty() -> vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 1.0 - u.misc.y);
}

fn out(s: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(s.rgb, mix(1.0, s.a * u.misc.x, u.misc.y));
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
  var inten: array<f32, 16>;
  if (u.cam.w < 0.5) {
    let q = u.p1.xy + in.uv * u.p1.zw;
    let s = u.p0.y;
    let a = i32(u.p0.x);
    var p: vec3<f32>;
    if (a == 0) { p = vec3<f32>(q.x, q.y, s); }
    else if (a == 1) { p = vec3<f32>(q.x, s, q.y); }
    else { p = vec3<f32>(s, q.y, q.x); }  // ZY: z horizontal, y vertical
    if (!inside(p)) { return empty(); }
    for (var c = 0; c < nc(); c = c + 1) { inten[c] = fetch(p, c); }
    return out(shade(inten));
  }

  // ray-march: unproject two clip-space points to get the eye ray
  let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
  let a4 = u.inv_vp * vec4<f32>(ndc, 0.0, 1.0);
  let b4 = u.inv_vp * vec4<f32>(ndc, 1.0, 1.0);
  let o = a4.xyz / a4.w;
  let d = normalize(b4.xyz / b4.w - o);
  let inv = 1.0 / select(d, vec3<f32>(1e-6), abs(d) < vec3<f32>(1e-6));
  let t1 = (vec3<f32>(0.0) - o) * inv;
  let t2 = (vec3<f32>(1.0) - o) * inv;
  let tn = max(max(min(t1.x, t2.x), min(t1.y, t2.y)), min(t1.z, t2.z));
  let tf = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));
  if (tf <= max(tn, 0.0)) { return empty(); }

  let steps = i32(u.p0.w);
  let t0 = max(tn, 0.0);
  let dt = (tf - t0) / f32(steps);
  let tech = i32(u.misc.z);

  // composite shades every sample and blends it front to back, so it has to leave
  // the loop the other two share: they only reduce intensities and shade once.
  if (tech == 2) {
    var acc = vec3<f32>(0.0);
    var trans = 1.0;
    for (var i = 0; i < steps; i = i + 1) {
      let p = o + d * (t0 + (f32(i) + 0.5) * dt);
      for (var c = 0; c < nc(); c = c + 1) { inten[c] = fetch(p, c); }
      let s = shade(inten);
      // Beer-Lambert over the step, so the look does not change with `steps`
      let a = 1.0 - exp(-s.a * u.misc.w * dt);
      acc += trans * a * s.rgb;
      trans *= 1.0 - a;
      if (trans < 0.003) { break; }
    }
    return out(vec4<f32>(acc, 1.0 - trans));
  }

  // isosurface: stop at the first sample over the threshold and light it with a
  // headlight off the coverage gradient. No refinement of the crossing point —
  // at 192 steps the step is under a voxel of the base volume anyway.
  // ponytail: the field is `textureLoad`, so both the surface and its normals are
  // nearest-neighbour and a noisy store comes out speckled — raise `level` or the
  // channel's low end to clean it up. The fix is trilinear sampling, which the
  // channel-interleaved z layout rules out without a texture per channel.
  if (tech == 3) {
    for (var i = 0; i < steps; i = i + 1) {
      let p = o + d * (t0 + (f32(i) + 0.5) * dt);
      for (var c = 0; c < nc(); c = c + 1) { inten[c] = fetch(p, c); }
      let s = shade(inten);
      if (s.a < u.misc.w) { continue; }
      let h = 1.0 / max(u.base.xyz, vec3<f32>(1.0));
      let g = vec3<f32>(
        field(p + vec3<f32>(h.x, 0.0, 0.0)) - field(p - vec3<f32>(h.x, 0.0, 0.0)),
        field(p + vec3<f32>(0.0, h.y, 0.0)) - field(p - vec3<f32>(0.0, h.y, 0.0)),
        field(p + vec3<f32>(0.0, 0.0, h.z)) - field(p - vec3<f32>(0.0, 0.0, h.z)));
      let n = normalize(select(g, vec3<f32>(0.0, 0.0, 1.0), length(g) < 1e-6));
      return out(vec4<f32>(s.rgb * (0.25 + 0.75 * abs(dot(n, d))), 1.0));
    }
    return empty();
  }

  for (var c = 0; c < nc(); c = c + 1) { inten[c] = 0.0; }
  for (var i = 0; i < steps; i = i + 1) {
    let p = o + d * (t0 + (f32(i) + 0.5) * dt);
    for (var c = 0; c < nc(); c = c + 1) {
      let v = fetch(p, c);
      inten[c] = select(max(inten[c], v), inten[c] + v, tech == 1);
    }
  }
  if (tech == 1) {
    for (var c = 0; c < nc(); c = c + 1) { inten[c] = inten[c] / f32(steps); }
  }
  return out(shade(inten));
}
