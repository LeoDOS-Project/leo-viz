// Interpolate adjacent half-hour states along the local velocity. This is the
// GPU equivalent of Scenario::air. X wraps, Y clamps at the polar row.
struct Low { axis_scale: vec4f, spin: vec4f };
struct Parameters { grid: vec4f, display: vec4f, lows: array<Low,36> };
@group(0) @binding(0) var<uniform> params: Parameters;
@group(0) @binding(1) var<storage, read> frames: array<vec4f>;
@group(0) @binding(2) var field: texture_storage_2d_array<rgba16float, write>;

fn sample_frame(p: vec2f, frame: i32, layer: i32) -> vec4f {
    let w = i32(params.grid.x);
    let h = w/2;
    let q = vec2f(p.x, clamp(p.y, 0.0, f32(h-1)));
    let xy = vec2i(floor(q));
    let f = fract(q);
    let a = (xy.x + w) % w;
    let b = (a+1) % w;
    let j = (xy.y + frame*h)*w;
    let k = (min(xy.y+1, h-1) + frame*h)*w;
    return mix(mix(frames[5*(j+a)+layer], frames[5*(j+b)+layer], f.x), mix(frames[5*(k+a)+layer], frames[5*(k+b)+layer], f.x), f.y);
}

// Same nonnegative cubic B-spline as atmosphere::sample_water.
fn weights(t: f32) -> vec4f {
    let u = 1.0-t;
    return vec4f(u*u*u, 4.0-6.0*t*t+3.0*t*t*t, 4.0-6.0*u*u+3.0*u*u*u, t*t*t)/6.0;
}

fn sample_water(p: vec2f, frame: i32) -> vec4f {
    let w = i32(params.grid.x);
    let h = w/2;
    let start = vec2i(floor(p))-1;
    let wx = weights(fract(p.x));
    let wy = weights(fract(p.y));
    var result = vec4f(0.0);
    for (var j = 0; j < 4; j++) {
        let row = (clamp(start.y+j, 0, h-1) + frame*h)*w;
        for (var i = 0; i < 4; i++) {
            let col = (start.x+i+w) % w;
            result += (wx[i]*wy[j])*frames[5*(row+col)+3];
        }
    }
    return result;
}

// Differential rotation of broad formations, mirrored in Scenario::circulation.
fn circulation(uv: vec2f) -> vec4f {
    let lon = (uv.x-0.5)*6.283185307;
    let lat = (0.5-uv.y)*3.141592654;
    let p = vec3f(cos(lat)*cos(lon),sin(lat),cos(lat)*sin(lon));
    var displacement = vec3f(0.0);
    var influence = 0.0;
    for (var i = 0; i < i32(params.grid.w); i++) {
        let low = params.lows[i];
        let axis = low.axis_scale.xyz;
        let cos_distance = dot(axis,p);
        let d2 = max(0.0,1.0-cos_distance)*low.axis_scale.w;
        if d2 > 9.0 { continue; }
        let angle = low.spin.x*max(exp(-0.53*d2)-0.0085,0.0);
        displacement += (axis*cos_distance-p)*(1.0-cos(angle))+cross(axis,p)*sin(angle);
        influence = max(influence,min(abs(angle)*0.72,1.0));
    }
    return vec4f(displacement,influence);
}

@compute @workgroup_size(8,8)
fn interpolate(@builtin(global_invocation_id) id: vec3u) {
    let uv = (vec2f(id.xy)+0.5)/vec2f(textureDimensions(field));
    let p = uv * vec2f(params.grid.x, params.grid.x*0.5)-0.5;
    let t = params.grid.y;
    let wind = mix(sample_frame(p,0,0).xy, sample_frame(p,1,0).xy,t);
    let dx = max(0.35, sin(uv.y * 3.14159265));
    let d = vec2f(wind.x/dx,-wind.y)*params.grid.z;
    let moisture = mix(sample_frame(p-t*d,0,0).zw, sample_frame(p+(1.0-t)*d,1,0).zw,t);
    let layers = mix(sample_frame(p-t*d,0,1), sample_frame(p+(1.0-t)*d,1,1),t);
    textureStore(field, vec2i(id.xy), 0, vec4f(wind,moisture));
    textureStore(field, vec2i(id.xy), 1, layers);
    textureStore(field, vec2i(id.xy), 2, circulation(uv));
    let layer = i32(params.display.x);
    var diagnostics: vec4f;
    if layer == 3 {
        diagnostics = mix(sample_water(p-t*d,0), sample_water(p+(1.0-t)*d,1),t);
    } else {
        diagnostics = mix(sample_frame(p-t*d,0,layer), sample_frame(p+(1.0-t)*d,1,layer),t);
        if layer == 4 {
            // Only cloud moves with the wind. Terrain stays Earth-fixed.
            diagnostics.w = sample_frame(p,0,layer).w;
        }
    }
    textureStore(field, vec2i(id.xy), 3, diagnostics);
}
