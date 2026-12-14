//! Draws moving cloud formations for a repeatable optical-imaging scenario.

use nalgebra::Vector3;

use super::wind::FlowLine;

const FORMATIONS_PER_GROUP: usize = 64;
pub const SYSTEM_COUNT: usize = 2 * FORMATIONS_PER_GROUP;
pub(crate) const CLOUD_SIZE_RANGE: std::ops::RangeInclusive<f32> = 0.5..=1.5;

pub(crate) fn formation_count(amount: f32) -> usize {
    (amount.clamp(0.0, 1.0) * SYSTEM_COUNT as f32).round() as usize
}

/// The moving tangent frame, shape and lifecycle of one cloud formation.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CloudSystem {
    center: [f32; 4],
    heading: [f32; 4],
    shape: [f32; 4],
}

pub struct Scenario {
    pub detail: [f32; 4],
    pub active_count: usize,
    pub systems: [CloudSystem; SYSTEM_COUNT],
}

impl Scenario {
    pub fn new(seconds: f64, amount: f32, size: f32) -> Self {
        let hours = seconds / 3600.0;
        let (sin, cos) = (-0.018 * hours).sin_cos();
        let active_count = formation_count(amount);
        let size = size.clamp(*CLOUD_SIZE_RANGE.start(), *CLOUD_SIZE_RANGE.end());
        let mut systems = [CloudSystem::default(); SYSTEM_COUNT];
        for (slot, system) in systems[..active_count].iter_mut().enumerate() {
            // Visit every latitude band in each group, with smaller counts
            // spread across the globe. Adding slots leaves earlier ones intact.
            let group = slot / FORMATIONS_PER_GROUP;
            let band = (slot * 25 + 19) % FORMATIONS_PER_GROUP;
            let index = group * FORMATIONS_PER_GROUP + band;
            *system = CloudSystem::at(index as u32, hours, size);
        }
        Self {
            detail: [sin as f32, cos as f32, (hours * 0.13) as f32, 0.0],
            active_count,
            systems,
        }
    }

    /// The same geometric field is evaluated per pixel in generated_clouds.wgsl.
    pub fn coverage_at(&self, lon: f64, lat: f64) -> f32 {
        if self.active_count == 0 {
            return 0.0;
        }
        let (sin_lat, cos_lat) = (lat as f32).to_radians().sin_cos();
        let (sin_lon, cos_lon) = (lon as f32).to_radians().sin_cos();
        let p = Vector3::new(cos_lat * cos_lon, sin_lat, cos_lat * sin_lon);
        let mut clear = 1.0;
        for system in &self.systems[..self.active_count] {
            clear *= 1.0 - system.coverage(p);
        }
        finish_coverage(p, 1.0 - clear, self.detail)
    }

    /// Optical depth at reference density, calibrated to the original cloud appearance.
    pub(crate) fn optical_depth(&self, lon: f64, lat: f64) -> f32 {
        let coverage = self.coverage_at(lon, lat);
        let obscured = 0.72 * coverage * (0.25 + 0.75 * coverage);
        -(-obscured).ln_1p()
    }
}

impl CloudSystem {
    fn at(index: u32, hours: f64, size: f32) -> Self {
        let seed = index.wrapping_mul(0x9e37_79b9) ^ 0x297a_2d39;
        let period = 16.0 + 22.0 * f64::from(random(seed, 1));
        let clock = hours + period * f64::from(random(seed, 2));
        let age = clock.rem_euclid(period);
        let generation = (clock / period).floor() as i64 as u32;
        let seed = seed ^ generation.wrapping_mul(0x85eb_ca6b);
        let a = age as f32;
        let life = (age / period) as f32;
        let growth = smooth(0.0, 0.22, life);
        let strength = growth * (1.0 - smooth(0.64, 0.96, life));
        let major = index.is_multiple_of(11);
        let high = !major && index.is_multiple_of(4);

        // Carry the original tangent frame along the same flow as the wind streaks.
        let band_index = index as usize % FORMATIONS_PER_GROUP;
        let stagger = 2.0 * (band_index as f64 + 0.5) / FORMATIONS_PER_GROUP as f64 - 1.0;
        let band = (stagger.asin() + (f64::from(random(seed, 3)) - 0.5) * 0.53).clamp(-1.38, 1.38);
        let seed_lon =
            2.399_963_229_728_653 * f64::from(index) + (f64::from(random(seed, 4)) - 0.5) * 3.2;
        let [longitude, latitude] = FlowLine::new(band).position(seed_lon, hours, age);
        let (longitude, latitude) = (longitude as f32, latitude as f32);
        let (sin_lat, cos_lat) = latitude.sin_cos();
        let (sin_lon, cos_lon) = longitude.sin_cos();
        let center = Vector3::new(cos_lat * cos_lon, sin_lat, cos_lat * sin_lon);
        let east = Vector3::new(-sin_lon, 0.0, cos_lon);
        let north = east.cross(&center);
        let angle = (random(seed, 6) - 0.5) * if high { 1.1 } else { 2.3 };
        let (s, c) = (angle + 0.14 * (a * 0.21 + index as f32).sin()).sin_cos();
        let heading = c * east + s * north;
        let growth_scale = size * (0.74 + 0.26 * growth);
        let (width, height, kind, density) = if major {
            let width = 0.25 + 0.13 * random(seed, 7);
            (width, width * 0.94, 1.0, 0.96)
        } else if high {
            (
                0.33 + 0.23 * random(seed, 7),
                0.075 + 0.08 * random(seed, 8),
                2.0,
                0.55,
            )
        } else {
            (
                0.31 + 0.24 * random(seed, 7),
                0.16 + 0.12 * random(seed, 8),
                0.0,
                0.95,
            )
        };
        let width = width * growth_scale;
        let height = height * growth_scale;
        let span = width.max(height) * 1.18;
        let phase = std::f32::consts::TAU * random(seed, 9)
            + a * if major {
                -latitude.signum() * 0.27
            } else {
                0.19
            };
        Self {
            center: [center.x, center.y, center.z, (1.0 - span * span).sqrt()],
            heading: [heading.x, heading.y, heading.z, kind],
            shape: [1.0 / width, 1.0 / height, strength * density, phase],
        }
    }

    fn coverage(self, p: Vector3<f32>) -> f32 {
        let [cx, cy, cz, cutoff] = self.center;
        let center = Vector3::new(cx, cy, cz);
        let [width, height, strength, phase] = self.shape;
        if strength <= 0.0 || p.dot(&center) <= cutoff {
            return 0.0;
        }
        let [hx, hy, hz, kind] = self.heading;
        let heading = Vector3::new(hx, hy, hz);
        let u = width * p.dot(&heading);
        let v = height * p.dot(&heading.cross(&center));
        let structure = noise(Vector3::new(u * 3.2, v * 3.0, phase * 0.28));
        let eddy = noise(Vector3::new(
            u * 4.1 + 8.0,
            v * 2.8 - 3.0,
            phase * 0.23 + 5.0,
        ));
        let x = u + (structure - 0.5) * 0.29;
        let y = v + (eddy - 0.5) * 0.34;
        let field = if kind == 1.0 {
            let r = x.hypot(y);
            let azimuth = y.atan2(x + 1e-7);
            let band = 0.5
                + 0.5
                    * (2.0 * azimuth
                        + 9.0 * r
                        + phase
                        + 1.8 * (structure - 0.5)
                        + 0.48 * (3.0 * azimuth + phase).sin())
                    .cos();
            let outer = 1.0 - smooth(0.62, 1.0, r + 0.14 * (eddy - 0.5));
            let sector = 0.61 + 0.39 * (0.5 + 0.5 * (azimuth + 0.26 * phase).cos());
            outer * sector * smooth(0.04, 0.19, r) * (0.31 + 0.69 * smooth(0.15, 0.84, band))
        } else {
            let bend = (x * x - 0.25) * 0.43 + 0.16 * (3.4 * x + phase).sin();
            let y = y - bend;
            let body = 1.0 - smooth(0.16, 1.0, (0.87 * x).hypot(y));
            let left = 1.0 - smooth(0.16, 0.62, (x + 0.41).hypot(y - 0.27));
            let right = 1.0 - smooth(0.08, 0.64, (x - 0.36).hypot(y + 0.28));
            let broad = body.max(0.85 * left.max(right));
            let bands = 0.5 + 0.5 * (7.5 * y - 2.4 * x + phase).sin();
            if kind == 2.0 {
                broad * (0.37 + 0.63 * bands)
            } else {
                broad * (0.64 + 0.23 * bands + 0.13 * structure)
            }
        };
        (strength * field).clamp(0.0, 1.0)
    }
}

fn finish_coverage(p: Vector3<f32>, cloud: f32, detail: [f32; 4]) -> f32 {
    if cloud <= 0.0 {
        return 0.0;
    }
    let [sin, cos, z, _] = detail;
    let q = Vector3::new(cos * p.x - sin * p.z, p.y, sin * p.x + cos * p.z);
    let detail = 0.56 * noise(q * 49.0 + Vector3::new(0.0, 0.0, z))
        + 0.26 * noise(q * 137.0)
        + 0.13 * noise(q * 373.0)
        + 0.05 * noise(q * 961.0);
    smooth(
        0.09,
        0.82,
        cloud + (detail - 0.53) * 0.52 * smooth(0.0, 0.34, cloud),
    )
}

fn smooth(low: f32, high: f32, x: f32) -> f32 {
    let x = ((x - low) / (high - low)).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn hash(mut value: u32) -> u32 {
    value = (value ^ (value >> 16)).wrapping_mul(0x7feb_352d);
    value = (value ^ (value >> 15)).wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
}

fn random(seed: u32, lane: u32) -> f32 {
    (hash(seed ^ lane.wrapping_mul(0xc2b2_ae35)) >> 8) as f32 / 16_777_216.0
}

fn lattice(x: i32, y: i32, z: i32) -> f32 {
    let seed = (x as u32).wrapping_mul(0x9e37_79b9)
        ^ (y as u32).wrapping_mul(0x85eb_ca6b)
        ^ (z as u32).wrapping_mul(0xc2b2_ae35);
    (hash(seed) >> 8) as f32 / 16_777_216.0
}

fn noise(position: Vector3<f32>) -> f32 {
    let origin = position.map(f32::floor);
    let t = (position - origin).map(|v| v * v * (3.0 - 2.0 * v));
    let cell = origin.map(|v| v as i32);
    let sample = |x, y, z| lattice(cell.x + x, cell.y + y, cell.z + z);
    let lerp = |a, b, weight| a * (1.0 - weight) + b * weight;
    let plane = |z| {
        lerp(
            lerp(sample(0, 0, z), sample(1, 0, z), t.x),
            lerp(sample(0, 1, z), sample(1, 1, z), t.x),
            t.y,
        )
    };
    lerp(plane(0), plane(1), t.z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scenario_renews_formations_and_does_not_depend_on_elapsed_runtime() {
        let a = Scenario::new(0.0, 0.5, 1.0);
        let b = Scenario::new(4.0 * 3600.0, 0.5, 1.0);
        let late = Scenario::new(28.0 * 24.0 * 3600.0, 0.5, 1.0);
        let more = Scenario::new(0.0, 0.85, 1.0);
        assert_eq!(Scenario::new(0.0, 0.0, 1.0).coverage_at(0.0, 0.0), 0.0);
        let mut changed = 0;
        let mut clear = [0; 2];
        let mut cloudy = [0; 2];
        for lat in (-80..=80).step_by(5) {
            let lat = f64::from(lat);
            assert!((late.coverage_at(-180.0, lat) - late.coverage_at(180.0, lat)).abs() < 0.002);
            for lon in (-180..180).step_by(5) {
                let lon = f64::from(lon);
                let now = a.coverage_at(lon, lat);
                let later = late.coverage_at(lon, lat);
                assert!(more.coverage_at(lon, lat) >= now);
                for (i, sample) in [now, later].into_iter().enumerate() {
                    assert!((0.0..=1.0).contains(&sample));
                    clear[i] += usize::from(sample < 0.15);
                    cloudy[i] += usize::from(sample > 0.65);
                }
                changed += usize::from((b.coverage_at(lon, lat) - now).abs() > 0.1);
            }
        }
        assert!(changed > 450, "{changed}");
        assert!(clear.iter().all(|&count| count > 450), "{clear:?}");
        assert!(cloudy.iter().all(|&count| count > 100), "{cloudy:?}");
    }

    #[test]
    fn amount_adds_formations_and_size_scales_their_dimensions() {
        let time = 3_600.0 * 31.0;
        let fewer = Scenario::new(time, 0.25, 1.0);
        let more = Scenario::new(time, 1.0, 1.0);
        let bigger = Scenario::new(time, 0.25, 1.5);
        assert_eq!(fewer.active_count, 32);
        assert_eq!(more.active_count, 128);
        assert_eq!(bigger.active_count, fewer.active_count);
        for index in 0..fewer.active_count {
            let a = &fewer.systems[index];
            let b = &more.systems[index];
            let c = &bigger.systems[index];
            assert_eq!(bytemuck::bytes_of(a), bytemuck::bytes_of(b));
            assert_eq!(a.center[..3], c.center[..3]);
            assert_eq!(a.shape[2..], c.shape[2..]);
            assert!((a.shape[0] / c.shape[0] - 1.5).abs() < 1e-6);
            assert!((a.shape[1] / c.shape[1] - 1.5).abs() < 1e-6);
        }
    }

    #[test]
    fn formation_shape_does_not_stretch_as_it_moves_and_renews() {
        for index in 0..SYSTEM_COUNT as u32 {
            for hours in [10.0, 96.0, 365.0 * 24.0] {
                let system = CloudSystem::at(index, hours, 1.0);
                let [cx, cy, cz, _] = system.center;
                let [hx, hy, hz, _] = system.heading;
                let center = Vector3::new(cx, cy, cz);
                let heading = Vector3::new(hx, hy, hz);
                assert!((center.norm() - 1.0).abs() < 1e-5);
                assert!((heading.norm() - 1.0).abs() < 1e-5);
                assert!(center.dot(&heading).abs() < 1e-5);
                let [width, height, strength, _] = system.shape;
                assert!((1.0..=20.0).contains(&width) && (1.0..=20.0).contains(&height));
                assert!((0.0..=1.0).contains(&strength));
            }
        }
    }

    #[test]
    fn replacement_occurs_when_both_formations_are_faded() {
        let index = 17_u32;
        let seed = index.wrapping_mul(0x9e37_79b9) ^ 0x297a_2d39;
        let period = 16.0 + 22.0 * f64::from(random(seed, 1));
        let boundary = period * (10.0 - f64::from(random(seed, 2)));
        assert!(CloudSystem::at(index, boundary - 1e-4, 1.0).shape[2] < 1e-6);
        assert!(CloudSystem::at(index, boundary + 1e-4, 1.0).shape[2] < 1e-6);
    }
}
