struct GeneratedCloudSystem {
    center: vec4f,
    heading: vec4f,
    shape: vec4f,
};

struct GeneratedClouds {
    params: vec4f,
    detail: vec4f,
    systems: array<GeneratedCloudSystem, 128>,
};

fn generated_hash(cell: vec3i) -> u32 {
    let c = bitcast<vec3u>(cell);
    var value = (c.x * 0x9e3779b9u) ^ (c.y * 0x85ebca6bu) ^ (c.z * 0xc2b2ae35u);
    value = (value ^ (value >> 16u)) * 0x7feb352du;
    value = (value ^ (value >> 15u)) * 0x846ca68bu;
    return value ^ (value >> 16u);
}

fn generated_lattice(cell: vec3i) -> f32 {
    return f32(generated_hash(cell) >> 8u) / 16777216.0;
}

fn cloud_gradient(cell: vec3i, delta: vec3f) -> f32 {
    let rim = max(0.6 - dot(delta, delta), 0.0);
    let hash = generated_hash(cell);
    let axis = (hash >> 2u) % 3u;
    let a = select(delta[axis], -delta[axis], (hash & 1u) != 0u);
    let next = (axis + 1u) % 3u;
    let b = select(delta[next], -delta[next], (hash & 2u) != 0u);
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

fn cloud_detail_octave(p: vec3f, pixel_angle: f32, scale: f32, offset: f32) -> f32 {
    let resolved = 1.0 - smoothstep(0.22, 0.65, scale * pixel_angle);
    if resolved <= 0.0 { return 0.0; }
    return resolved * cloud_billows(p * scale + vec3f(offset, -0.5 * offset, 0.75 * offset));
}

fn generated_noise(position: vec3f) -> f32 {
    let origin = floor(position);
    let cell = vec3i(origin);
    let f = position - origin;
    let t = f * f * (3.0 - 2.0 * f);
    let lower = mix(
        mix(generated_lattice(cell), generated_lattice(cell + vec3i(1, 0, 0)), t.x),
        mix(generated_lattice(cell + vec3i(0, 1, 0)), generated_lattice(cell + vec3i(1, 1, 0)), t.x),
        t.y,
    );
    let upper = mix(
        mix(generated_lattice(cell + vec3i(0, 0, 1)), generated_lattice(cell + vec3i(1, 0, 1)), t.x),
        mix(generated_lattice(cell + vec3i(0, 1, 1)), generated_lattice(cell + vec3i(1, 1, 1)), t.x),
        t.y,
    );
    return mix(lower, upper, t.z);
}

fn formation_coverage(system: GeneratedCloudSystem, p: vec3f) -> f32 {
    if system.shape.z <= 0.0 || dot(p, system.center.xyz) <= system.center.w {
        return 0.0;
    }
    let heading = system.heading.xyz;
    let kind = system.heading.w;
    let coord = vec2f(dot(p, heading), dot(p, cross(heading, system.center.xyz))) * system.shape.xy;
    let phase = system.shape.w;
    let structure = generated_noise(vec3f(coord.x * 3.2, coord.y * 3.0, phase * 0.28));
    let eddy = generated_noise(vec3f(coord.x * 4.1 + 8.0, coord.y * 2.8 - 3.0, phase * 0.23 + 5.0));
    let x = coord.x + (structure - 0.5) * 0.29;
    let y = coord.y + (eddy - 0.5) * 0.34;
    var field: f32;
    if kind == 1.0 {
        let r = length(vec2f(x, y));
        let azimuth = atan2(y, x + 0.0000001);
        let band = 0.5 + 0.5 * cos(
            2.0 * azimuth + 9.0 * r + phase + 1.8 * (structure - 0.5)
            + 0.48 * sin(3.0 * azimuth + phase));
        let outer = 1.0 - smoothstep(0.62, 1.0, r + 0.14 * (eddy - 0.5));
        let sector = 0.61 + 0.39 * (0.5 + 0.5 * cos(azimuth + 0.26 * phase));
        field = outer * sector * smoothstep(0.04, 0.19, r)
            * (0.31 + 0.69 * smoothstep(0.15, 0.84, band));
    } else {
        let bend = (x * x - 0.25) * 0.43 + 0.16 * sin(3.4 * x + phase);
        let curved_y = y - bend;
        let body = 1.0 - smoothstep(0.16, 1.0, length(vec2f(0.87 * x, curved_y)));
        let left = 1.0 - smoothstep(0.16, 0.62, length(vec2f(x + 0.41, curved_y - 0.27)));
        let right = 1.0 - smoothstep(0.08, 0.64, length(vec2f(x - 0.36, curved_y + 0.28)));
        let broad = max(body, 0.85 * max(left, right));
        let bands = 0.5 + 0.5 * sin(7.5 * curved_y - 2.4 * x + phase);
        field = broad * select(0.64 + 0.23 * bands + 0.13 * structure, 0.37 + 0.63 * bands, kind == 2.0);
    }
    return clamp(system.shape.z * field, 0.0, 1.0);
}

// The original formation field supplies the large shapes. Resolve more
// detail as the camera gets closer, while keeping it fixed in world space.
@diagnostic(off, derivative_uniformity)
fn generated_cloud_fraction(lat_lon: vec2f) -> f32 {
    let active_count = u32(u.generated_clouds.params.y);
    if active_count == 0u { return 0.0; }
    let lat = lat_lon.x;
    let lon = lat_lon.y;
    let p = vec3f(cos(lat) * cos(lon), sin(lat), cos(lat) * sin(lon));
    let pixel_angle = max(length(dpdx(p)), length(dpdy(p)));
    var clear = 1.0;
    for (var index = 0u; index < active_count; index++) {
        clear *= 1.0 - formation_coverage(u.generated_clouds.systems[index], p);
    }
    let cloud = 1.0 - clear;
    if cloud <= 0.0 { return 0.0; }
    let s = u.generated_clouds.detail.x;
    let c = u.generated_clouds.detail.y;
    let q = vec3f(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
    let detail = 0.56 * generated_noise(q * 49.0 + vec3f(0.0, 0.0, u.generated_clouds.detail.z))
        + 0.26 * generated_noise(q * 137.0)
        + 0.13 * generated_noise(q * 373.0)
        + 0.05 * generated_noise(q * 961.0);
    var broken = smoothstep(0.09, 0.82, cloud + (detail - 0.53) * 0.52 * smoothstep(0.0, 0.34, cloud));
    let resolve = 1.0 - smoothstep(0.000018, 0.000125, pixel_angle);
    if resolve > 0.0 && broken > 0.0 && broken < 1.0 {
        let body = cloud_detail_octave(q, pixel_angle, 1050.0, 0.0);
        let flecks = 0.31 * cloud_detail_octave(q, pixel_angle, 2600.0, 31.0)
            + 0.18 * cloud_detail_octave(q, pixel_angle, 6900.0, 53.0)
            + 0.10 * cloud_detail_octave(q, pixel_angle, 18400.0, 79.0)
            + 0.055 * cloud_detail_octave(q, pixel_angle, 49000.0, 103.0)
            + 0.027 * cloud_detail_octave(q, pixel_angle, 118000.0, 137.0);
        let billows = 0.46 * body + (0.66 + 0.34 * smoothstep(-0.45, 0.42, body)) * flecks;
        let edge = sqrt(broken * (1.0 - broken));
        broken = clamp(broken + 0.69 * resolve * edge * billows, 0.0, 1.0);
    }
    return broken;
}

fn apply_generated_clouds(terrain: vec3f, coverage: f32, light: f32) -> vec3f {
    let obscured = 0.72 * coverage * (0.25 + 0.75 * coverage);
    let transmission = pow(1.0 - obscured, u.generated_clouds.params.z);
    let scattered_light = mix(vec3f(0.39, 0.63, 0.72), vec3f(0.90, 0.96, 1.0),
        smoothstep(0.33, 1.0, coverage)) * light;
    return terrain * transmission + scattered_light * (1.0 - transmission);
}
