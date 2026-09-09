// One shader for all three modes: an axis-aligned slice, or a MIP ray-march.
// Channels live in the same 3D texture, interleaved along z: layer = z * nc + c.

struct Uni {
  inv_vp: mat4x4<f32>,
  cam:    vec4<f32>,  // xyz: eye in unit-cube space, w: 0 = slice, 1 = raycast
  p0:     vec4<f32>,  // x: slice axis (0=z 1=y 2=x), y: slice pos, z: nc, w: steps
  p1:     vec4<f32>,  // slice view transform: offset.xy, scale.xy
  dims:   vec4<f32>,  // nx, ny, nz, gamma
  color:  array<vec4<f32>, 16>,  // rgb + on
  win:    array<vec4<f32>, 16>,  // lo, hi (0..1 of stored range), unused, unused
};
@group(0) @binding(0) var<uniform> u: Uni;
@group(0) @binding(1) var vol: texture_3d<f32>;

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

// p is in normalised volume space (x,y,z in 0..1); returns raw 0..1 intensity.
fn fetch(p: vec3<f32>, c: i32) -> f32 {
  let v = vec3<i32>(clamp(p, vec3<f32>(0.0), vec3<f32>(0.999999)) * u.dims.xyz);
  return textureLoad(vol, vec3<i32>(v.x, v.y, v.z * nc() + c), 0).r;
}

fn inside(p: vec3<f32>) -> bool {
  return all(p >= vec3<f32>(0.0)) && all(p <= vec3<f32>(1.0));
}

fn shade(inten: array<f32, 16>) -> vec3<f32> {
  var acc = vec3<f32>(0.0);
  var v = inten;
  for (var c = 0; c < nc(); c = c + 1) {
    let w = u.win[c];
    if (u.color[c].w < 0.5) { continue; }
    let t = pow(clamp((v[c] - w.x) / max(w.y - w.x, 1e-6), 0.0, 1.0), u.dims.w);
    acc += u.color[c].xyz * t;
  }
  return acc;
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
    else { p = vec3<f32>(s, q.x, q.y); }
    if (!inside(p)) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    for (var c = 0; c < nc(); c = c + 1) { inten[c] = fetch(p, c); }
    return vec4<f32>(shade(inten), 1.0);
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
  if (tf <= max(tn, 0.0)) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }

  let steps = i32(u.p0.w);
  let dt = (tf - max(tn, 0.0)) / f32(steps);
  for (var c = 0; c < nc(); c = c + 1) { inten[c] = 0.0; }
  for (var i = 0; i < steps; i = i + 1) {
    let p = o + d * (max(tn, 0.0) + (f32(i) + 0.5) * dt);
    for (var c = 0; c < nc(); c = c + 1) { inten[c] = max(inten[c], fetch(p, c)); }
  }
  return vec4<f32>(shade(inten), 1.0);
}
