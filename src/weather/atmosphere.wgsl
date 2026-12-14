// Interpolate adjacent half-hour states along the local velocity. This is the
// GPU equivalent of Scenario::air. X wraps, Y clamps at the polar row.
struct Parameters { grid: vec4f };
@group(0) @binding(0) var<uniform> params: Parameters;
@group(0) @binding(1) var<storage, read> frames: array<vec4f>;
@group(0) @binding(2) var field: texture_storage_2d<rgba16float, write>;

fn sample_frame(p: vec2f, frame: i32) -> vec4f {
    let w = i32(params.grid.x);
    let h = w/2;
    let q = vec2f(p.x, clamp(p.y, 0.0, f32(h-1)));
    let xy = vec2i(floor(q));
    let f = fract(q);
    let a = (xy.x + w) % w;
    let b = (a+1) % w;
    let j = (xy.y + frame*h)*w;
    let k = (min(xy.y+1, h-1) + frame*h)*w;
    return mix(mix(frames[j+a], frames[j+b], f.x), mix(frames[k+a], frames[k+b], f.x), f.y);
}

@compute @workgroup_size(8,8)
fn interpolate(@builtin(global_invocation_id) id: vec3u) {
    let uv = (vec2f(id.xy)+0.5)/vec2f(textureDimensions(field));
    let p = uv * vec2f(params.grid.x, params.grid.x*0.5)-0.5;
    let t = params.grid.y;
    let wind = mix(sample_frame(p,0).xy, sample_frame(p,1).xy,t);
    let dx = max(0.35, sin(uv.y * 3.14159265));
    let d = vec2f(wind.x/dx,-wind.y)*params.grid.z;
    let moisture = mix(sample_frame(p-t*d,0).zw, sample_frame(p+(1.0-t)*d,1).zw,t);
    textureStore(field, vec2i(id.xy), vec4f(wind,moisture));
}
