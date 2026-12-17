struct GeneratedClouds {
    detail: vec4f,
    overlay: vec4f,
    sun: vec4f,
    colors: array<vec4f, 5>,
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

// Keep the layer response in sync with Scenario::optical_depth.
fn cloud_sheet(n: f32, contrast: f32) -> f32 {
    let v = max(1.0 + contrast*n, 0.0);
    return v*v / (1.0 + 0.10*contrast*contrast);
}
fn cloud_peaks(n: f32) -> f32 {
    let v = max(0.62 + 2.15*n, 0.0);
    return v*v*v*v / 1.9;
}

struct CloudSample {
    bands: vec3f, // low, middle, high optical depths
    depth: f32,
    altitude: f32,
};

// The cloud field and the three short shadow rays share the large-scale
// structure (wavelengths around 160 km and up). Evaluate the smaller
// billows at each intersection, with its own local wind and water paths.
struct CloudStructure {
    wx: f32,
    wy: f32,
    clusters: f32,
    streak: f32,
    shear: f32,
};

struct CloudPoint {
    uv: vec2f,
    air: vec4f,
    a: vec3f,
    b: vec3f,
    blend: f32,
    cos_lat: f32,
    sin_lat: f32,
};

fn cloud_point(lat_lon: vec2f) -> CloudPoint {
    let uv = vec2f(0.5+lat_lon.y/6.283185307, 0.5-lat_lon.x/3.141592654);
    let air = textureSampleLevel(t_weather, samp_r, uv, 0, 0.0);
    let s = sin(lat_lon.y);
    let c = cos(lat_lon.y);
    let y = sin(lat_lon.x);
    let r = cos(lat_lon.x);
    let p = vec3f(r*c,y,r*s);
    let wind = vec3f(-s*air.x-y*c*air.y, r*air.y, c*air.x-y*s*air.y);
    let d = u.generated_clouds.detail;
    let original_a = normalize(p-wind*(d.w*d.x));
    let original_b = normalize(p+wind*(d.w*(1.0-d.x)));
    let blend = smoothstep(0.0,1.0,d.x);
    return CloudPoint(uv, air, original_a, original_b, blend, r, y);
}

fn cloud_structure(point: CloudPoint) -> CloudStructure {
    let uv = point.uv;
    let air = point.air;
    let original_a = point.a;
    let original_b = point.b;
    let blend = point.blend;
    let wx = transported(original_a,original_b,blend,16.0);
    let wy = transported(original_a,original_b,blend,26.0);
    let flow = textureSampleLevel(t_weather,samp_r,uv,2,0.0);
    let a = normalize(original_a+flow.xyz);
    let b = normalize(original_b+flow.xyz);
    let broad = transported(a,b,blend,10.0);
    let cluster = transported(original_a,original_b,blend,39.0);
    let bend = 0.009*wx+0.006*wy-0.00039*air.z*point.sin_lat*(1.0-flow.w);
    let fa = vec3f(a.x,(a.y+bend)*1.65,a.z);
    let fb = vec3f(b.x,(b.y+bend)*1.65,b.z);
    let streak = 0.49*transported(fa,fb,blend,12.0)+0.23*transported(fa,fb,blend,39.0);
    return CloudStructure(wx, wy, 0.58*broad+0.38*cluster, streak, flow.w);
}

// Smoothly remove frequencies finer than the projected footprint. A zero
// footprint preserves the visible field and the optical depth diagnostic.
fn filtered_detail(point: CloudPoint, scale: f32, footprint: f32) -> f32 {
    let width = scale*footprint;
    if width >= 0.25 { return 0.0; }
    return (1.0-smoothstep(0.06,0.25,width))*transported(point.a,point.b,point.blend,scale);
}

// Band 3 requests the full column. A shadow ray needs just one band.
fn sample_cloud(point: CloudPoint, structure: CloudStructure, pixel: f32, band: u32) -> CloudSample {
    let wx = structure.wx;
    let wy = structure.wy;
    let footprint = select(pixel, 0.0, band == 3u);
    let billow = filtered_detail(point,94.0,footprint);
    let cell = filtered_detail(point,210.0,footprint);
    let shifted = point.uv + vec2f((0.021*wx+0.009*billow)/6.283185307, -point.cos_lat*(0.019*wy+0.006*cell)/3.141592654);
    // Reconstruct water paths after the last stage of interpolation.
    let root = textureSampleLevel(t_weather,samp_r,shifted,0,0.0).w;
    if root <= 0.0 { return CloudSample(); }
    let scale = root*root*root;
    let water = root*scale;
    let local_water = point.air.w*point.air.w*point.air.w*point.air.w;
    let layers = textureSampleLevel(t_weather,samp_r,shifted,1,0.0)*vec4f(scale,scale,1.0,1.0);
    let middle = max(water-layers.x-layers.y,0.0);
    let amounts = vec3f(layers.x,middle,layers.y);
    if band < 3u && amounts[band] < 0.000001 { return CloudSample(); }
    let grain = filtered_detail(point,460.0,footprint);
    var fine = 0.16*filtered_detail(point,970.0,footprint) + 0.10*filtered_detail(point,2100.0,footprint);
    // Only the display adds turbulence below the shared footprint scale.
    if pixel < 0.00015 {
        fine += 0.085*(1.0-smoothstep(0.00004,0.00015,pixel))*filtered_detail(point,3800.0,footprint)
            +0.050*(1.0-smoothstep(0.00001,0.00005,pixel))*filtered_detail(point,10500.0,footprint)
            +0.026*(1.0-smoothstep(0.000003,0.000018,pixel))*filtered_detail(point,35000.0,footprint);
    }
    let streak = structure.streak+0.18*billow;
    let clusters = structure.clusters+0.16*billow;
    let edge = 0.14*grain+fine;
    let deck = 0.35*clusters+0.71*streak+0.24*cell+0.34*edge;
    let cumulus = 0.60*clusters+0.28*billow+0.34*cell+0.80*edge;
    let breakup = (1.0-min(water/0.09,1.0))*layers.z;
    let cells = 0.54*cell+0.31*grain+0.35*clusters+fine;
    let low_factor = mix(mix(cloud_sheet(deck,1.4),cloud_peaks(cumulus),layers.z),cloud_peaks(cells),breakup);
    let plume = 1.14*clusters+0.10*cell+0.27*edge;
    let veil = streak+0.19*wy+0.20*cell+0.60*edge;
    let mid_factor = mix(cloud_sheet(veil,1.50),cloud_peaks(plume),layers.w);
    let high_factor = mix(cloud_sheet(veil,2.4),cloud_sheet(1.14*clusters+0.12*billow+0.21*edge,1.75),layers.w);
    let limit = min(2.0*local_water/(local_water+water+0.0001),1.25)
        *mix(1.0,cloud_sheet(streak+0.28*clusters+0.18*wx,2.2),0.68*structure.shear);
    let factors = vec3f(low_factor,mid_factor,high_factor);
    let paths = amounts*factors;
    let path = paths.x+paths.y+paths.z;
    var altitude = 0.0;
    if u.generated_clouds.overlay.x == 11.0 && path > 0.0 {
        let moments = textureSampleLevel(t_weather,samp_r,shifted,3,0.0).xyz;
        altitude = scale*dot(moments,factors)/path;
    }
    return CloudSample(125.0*limit*paths,125.0*limit*path,altitude);
}

fn generated_cloud(lat_lon: vec2f, pixel: f32) -> CloudSample {
    let point = cloud_point(lat_lon);
    if point.air.w <= 0.0 { return CloudSample(); }
    return sample_cloud(point,cloud_structure(point),pixel,3u);
}

// Trace from the ground towards the Sun through three concentric cloud
// shells. The stable quadratic form also works at low solar elevations.
fn cloud_shadow(point: CloudPoint, structure: CloudStructure, normal: vec3f, pixel: f32) -> f32 {
    let sun = u.generated_clouds.sun.xyz;
    let mu = dot(normal,sun);
    if mu <= 0.0 { return 1.0; }
    let uv = point.uv;
    let root = point.air.w;
    // Estimate the share of daylight arriving directly from the Sun.
    // Cloudier skies increase the fraction supplied by scattered light.
    let beam = mu*exp(-0.15/mu);
    let tau = 125.0*root*root*root*root;
    let sky = 0.18+0.30*tau/(tau+5.0);
    let direct = beam/(beam+sky);
    if direct < 0.002 { return 1.0; }

    let layers = textureSampleLevel(t_weather,samp_r,uv,1,0.0).xy;
    let moments = textureSampleLevel(t_weather,samp_r,uv,3,0.0);
    // Estimate each band's local centroid. A clear column can still be in
    // shadow, so use representative heights when a local band is absent.
    let weights = vec3f(layers.x, max(0.0,root-layers.x-layers.y), layers.y);
    let heights = select(vec3f(1.0,3.8,8.0),moments.xyz/max(weights,vec3f(0.0001)),weights>vec3f(0.0001));
    let radius = 6371.0+moments.w;
    let rise = clamp(heights-moments.w,vec3f(0.0),vec3f(14.0));
    let unresolved = smoothstep(0.5,12.0,pixel*radius);
    var depth = 0.0;
    // Visit the wettest band first. Bound both terms in the transmission
    // estimate below before skipping the rest of the layers.
    let opaque = mu*(7.0+1000.0*unresolved);
    let first = select(select(0u,1u,weights.y>weights.x),2u,weights.z>max(weights.x,weights.y));
    for (var j = 0u; j < 3u; j++) {
        let i = (first+j)%3u;
        let dr2 = rise[i]*(2.0*radius+rise[i]);
        let along = radius*mu;
        let distance = dr2/(sqrt(along*along+dr2)+along);
        let hit = radius*normal+distance*sun;
        let ll = vec2f(atan2(hit.y,length(hit.xz)),atan2(-hit.z,hit.x));
        let projected = cloud_point(ll);
        if projected.air.w <= 0.0 { continue; }
        // The Sun spans 0.53 degrees. Use an equal-area circular
        // approximation to its elliptical footprint at grazing angles.
        let penumbra = 0.0093*distance/(radius*sqrt(mu));
        let width = sqrt(pixel*pixel+penumbra*penumbra);
        depth += sample_cloud(projected,structure,width,i).bands[i];
        if depth > opaque { break; }
    }
    // At coarse scales approximate unresolved variation with exponentially
    // distributed optical depth. Average transmission before dimming the
    // display RGB, using a square root to approximate the display response.
    let slant = depth/mu;
    let transmission = mix(exp(-slant),1.0/(1.0+slant),unresolved);
    return sqrt(1.0-direct*(1.0-transmission));
}

fn apply_generated_clouds(terrain: vec3f, tau: f32, light: f32) -> vec3f {
    // The globe shows diffuse reflection as well as transmitted light. The
    // swath report separately measures loss of the direct beam.
    let reflectance = tau/(tau+5.0);
    let cloud = mix(vec3f(0.70,0.79,0.88),vec3f(1.0),reflectance)*light;
    return mix(terrain,cloud,reflectance);
}

// Both projections sample the same Earth-fixed field. Keep a little
// terrain contrast for orientation, including when night shading is on.
@diagnostic(off, derivative_uniformity)
fn draw_atmosphere(terrain: vec3f, lat_lon: vec2f, light: f32) -> vec3f {
    let r = cos(lat_lon.x);
    let normal = vec3f(r*cos(lat_lon.y),sin(lat_lon.x),-r*sin(lat_lon.y));
    let pixel = max(length(dpdx(normal)),length(dpdy(normal)));
    let settings = u.generated_clouds.overlay;
    let channel = u32(settings.x);
    var color = terrain;
    if channel > 0u {
        let uv = vec2f(0.5+lat_lon.y/6.283185307, 0.5-lat_lon.x/3.141592654);
        var value: f32;
        switch channel {
            case 5u: { value = length(textureSampleLevel(t_weather, samp_r, uv, 0, 0.0).xy); }
            case 6u, 7u, 8u, 9u: {
                let water = textureSampleLevel(t_weather, samp_r, uv, 3, 0.0);
                if channel == 6u { value = water.x + water.y; }
                if channel == 7u { value = water.x; }
                if channel == 8u { value = water.y; }
                if channel == 9u { value = length(water.zw); }
            }
            case 10u: { value = generated_cloud(lat_lon,pixel).depth; }
            case 11u: {
                let cloud = generated_cloud(lat_lon,pixel);
                if cloud.depth < settings.y { return terrain*0.52; }
                value = cloud.altitude;
            }
            default: { value = textureSampleLevel(t_weather, samp_r, uv, 3, 0.0)[channel-1u]; }
        }
        // Each stop pairs an RGB colour with the corresponding legend value.
        let stops = u.generated_clouds.colors;
        var i = 0u;
        while i < 3u && value > stops[i+1u].w { i += 1u; }
        let a = stops[i];
        let b = stops[i+1u];
        let ramp = mix(a.rgb, b.rgb, clamp((value-a.w)/(b.w-a.w), 0.0, 1.0));
        color = mix(terrain, ramp, 0.82);
    }
    // Cloud diagnostic maps already show the cloud field.
    if settings.w > 0.5 && channel < 10u {
        let point = cloud_point(lat_lon);
        let shadows = u.generated_clouds.sun.w > 0.5;
        if !shadows && point.air.w <= 0.0 { return color; }
        let structure = cloud_structure(point);
        if shadows {
            color *= cloud_shadow(point,structure,normal,pixel);
        }
        var depth = 0.0;
        if point.air.w > 0.0 {
            depth = sample_cloud(point,structure,pixel,3u).depth;
        }
        let cloudy = apply_generated_clouds(color, depth, light);
        // Keep precipitation visible even under the densest storm clouds.
        let precipitation = channel >= 6u && channel <= 8u;
        color = select(cloudy, mix(color, cloudy, 0.2), precipitation);
    }
    return color;
}
