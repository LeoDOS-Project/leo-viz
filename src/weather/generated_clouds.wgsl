struct GeneratedClouds {
    detail: vec4f,
};

fn generated_hash(cell: vec3i) -> u32 {
    let c = bitcast<vec3u>(cell);
    var value = (c.x * 0x9e3779b9u) ^ (c.y * 0x85ebca6bu) ^ (c.z * 0xc2b2ae35u);
    value = (value ^ (value >> 16u)) * 0x7feb352du;
    value = (value ^ (value >> 15u)) * 0x846ca68bu;
    return value ^ (value >> 16u);
}

fn cloud_gradient(cell: vec3i, delta: vec3f) -> f32 {
    let rim = max(0.6 - dot(delta, delta), 0.0);
    let hash = generated_hash(cell);
    let axis = (hash >> 2u) % 3u;
    let pair = select(select(delta.xy, delta.yz, axis == 1u), delta.zx, axis == 2u);
    let a = select(pair.x, -pair.x, (hash & 1u) != 0u);
    let b = select(pair.y, -pair.y, (hash & 2u) != 0u);
    let rim2 = rim * rim;
    return rim2 * rim2 * (a + b);
}

// Simplex gradient noise adds billows without tracing contours of square cells.
fn cloud_billows(p: vec3f) -> f32 {
    let cell = floor(p + dot(p, vec3f(1.0 / 3.0)));
    let a = p - cell + dot(cell, vec3f(1.0 / 6.0));
    let order = vec3u(
        select(0u, 1u, a.x >= a.y),
        select(0u, 1u, a.y >= a.z),
        select(0u, 1u, a.z > a.x));
    let rank = order + vec3u(1u) - order.zxy;
    let first = select(vec3f(0.0), vec3f(1.0), rank == vec3u(2u));
    let second = select(vec3f(0.0), vec3f(1.0), rank >= vec3u(1u));
    let base = vec3i(cell);
    return 32.0 * (
        cloud_gradient(base, a)
        + cloud_gradient(base + vec3i(first), a - first + vec3f(1.0 / 6.0))
        + cloud_gradient(base + vec3i(second), a - second + vec3f(1.0 / 3.0))
        + cloud_gradient(base + vec3i(1), a - vec3f(0.5)));
}

fn transported(a: vec3f, b: vec3f, blend: f32, scale: f32) -> f32 {
    let d = u.generated_clouds.detail;
    let norm = inverseSqrt(blend*blend+(1.0-blend)*(1.0-blend));
    return mix(cloud_billows(a*scale+d.y),cloud_billows(b*scale+d.z),blend)*norm;
}

fn distorted(q: vec3f, seed: f32) -> vec3f {
    let bend = cloud_billows(q*4.2+seed)*0.064+cloud_billows(q*15.0+seed)*0.009;
    return vec3f(q.x,(q.y+bend)*(1.4+1.6*abs(q.y)),q.z);
}

@diagnostic(off, derivative_uniformity)
fn generated_optical_depth(lat_lon: vec2f) -> f32 {
    let uv = vec2f(0.5+lat_lon.y/6.283185307, 0.5-lat_lon.x/3.141592654);
    let air = textureSampleLevel(t_weather, samp_r, uv, 0.0);
    let s = sin(lat_lon.y);
    let c = cos(lat_lon.y);
    let y = sin(lat_lon.x);
    let r = cos(lat_lon.x);
    let p = vec3f(r*c,y,r*s);
    let wind = vec3f(-s*air.x-y*c*air.y, r*air.y, c*air.x-y*s*air.y);
    let d = u.generated_clouds.detail;
    let a = normalize(p-wind*(d.w*d.x));
    let b = normalize(p+wind*(d.w*(1.0-d.x)));
    let blend = smoothstep(0.0,1.0,d.x);
    let fa = distorted(a,d.y);
    let fb = distorted(b,d.z);
    var fluctuation = 0.52*transported(fa,fb,blend,12.0)
        +0.32*transported(fa,fb,blend,33.0)
        +0.20*transported(fa,fb,blend,95.0)
        +0.21*transported(a,b,blend,172.0)
        +0.16*transported(a,b,blend,410.0)
        +0.12*transported(a,b,blend,920.0)
        +0.07*transported(a,b,blend,2050.0);
    // Finer turbulence is only visible when zoomed in. The optical model
    // uses the same resolved terms at all camera scales.
    let pixel = max(length(dpdx(p)),length(dpdy(p)));
    if pixel < 0.00015 {
        fluctuation += 0.085*(1.0-smoothstep(0.00004,0.00015,pixel))*transported(a,b,blend,3800.0)
            +0.050*(1.0-smoothstep(0.00001,0.00005,pixel))*transported(a,b,blend,10500.0)
            +0.026*(1.0-smoothstep(0.000003,0.000018,pixel))*transported(a,b,blend,35000.0);
    }
    let excess = 0.222+0.26*fluctuation-air.z;
    let root_path = max(sqrt(max(air.w,0.0))*(1.0+0.95*fluctuation)+excess,0.0);
    let path = root_path*root_path;
    return 125.0*path;
}

fn apply_generated_clouds(terrain: vec3f, tau: f32, light: f32) -> vec3f {
    // The globe shows diffuse reflection as well as transmitted light. The
    // swath report separately measures loss of the direct beam.
    let reflectance = tau/(tau+5.0);
    let cloud = mix(vec3f(0.70,0.79,0.88),vec3f(1.0),reflectance)*light;
    return mix(terrain,cloud,reflectance);
}
