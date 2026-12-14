//! The same cloud water and optical depth are sampled for the globe, map,
//! coverage statistic and satellite footprint. No camera state enters the model.

#[cfg(test)]
use super::atmosphere::Timeline;
use super::atmosphere::{self, Field, HEIGHT, RADIUS, STEP, WIDTH};
use nalgebra::Vector3;

// Visible extinction of liquid droplets, effective radius 12 micrometres.
const EXTINCTION: f32 = 3. / (2. * 1000. * 12.0e-6);
const TURBULENCE_SECONDS: f64 = 21600.;

#[derive(Clone)]
pub struct Scenario {
    pub fields: [Field; 2],
    pub fraction: f32,
    pub detail: [f32; 4],
}

#[cfg(test)]
impl Timeline {
    pub fn scenario(&mut self, seconds: f64) -> Scenario {
        let step = (seconds / STEP).floor() as i64;
        Scenario::from_fields(seconds, self.poll_pair(step, usize::MAX).unwrap())
    }
}

impl Scenario {
    pub(super) fn from_fields(seconds: f64, fields: [Field; 2]) -> Self {
        let age = seconds / TURBULENCE_SECONDS;
        let epoch = age.floor() as i64;
        let seed = |e: i64| ((e as u32).wrapping_mul(0x9e3779b9) >> 22) as f32;
        Scenario {
            fields,
            fraction: seconds.rem_euclid(STEP) as f32 / STEP as f32,
            detail: [
                (age - age.floor()) as f32,
                seed(epoch),
                seed(epoch + 1),
                TURBULENCE_SECONDS as f32 / RADIUS,
            ],
        }
    }

    #[cfg(test)]
    pub fn new(seconds: f64) -> Self {
        Timeline::default().scenario(seconds)
    }

    fn grid_position(lon: f32, lat: f32) -> [f32; 2] {
        let scale = HEIGHT as f32 / std::f32::consts::PI;
        [
            lon * scale + (WIDTH as f32 - 1.) * 0.5,
            (HEIGHT as f32 - 1.) * 0.5 - lat * scale,
        ]
    }

    fn velocity_at(&self, x: f32, y: f32) -> [f32; 2] {
        let a = atmosphere::sample(&self.fields[0], x, y);
        let b = atmosphere::sample(&self.fields[1], x, y);
        std::array::from_fn(|i| a[i] + (b[i] - a[i]) * self.fraction)
    }

    // Tracers need only the local velocity. Skip both displaced moisture samples.
    pub(super) fn wind(&self, lon: f32, lat: f32) -> [f32; 2] {
        let [x, y] = Self::grid_position(lon, lat);
        self.velocity_at(x, y)
    }

    // Follow air forward from the earlier frame and back from the later
    // frame. This is also evaluated on a 768 x 384 grid by atmosphere.wgsl.
    pub(super) fn air(&self, lon: f32, lat: f32) -> [f32; 4] {
        let [x, y] = Self::grid_position(lon, lat);
        let t = self.fraction;
        let [u, v] = self.velocity_at(x, y);
        let mix = |a: f32, b: f32| a + (b - a) * t;
        let dt = STEP as f32 * (HEIGHT as f32 / std::f32::consts::PI) / RADIUS;
        let dx = u * dt / lat.cos().max(0.35);
        let dy = -v * dt;
        let a = atmosphere::sample(&self.fields[0], x - t * dx, y - t * dy);
        let b = atmosphere::sample(&self.fields[1], x + (1. - t) * dx, y + (1. - t) * dy);
        [u, v, mix(a[2], b[2]), mix(a[3], b[3])]
    }

    pub fn optical_depth(&self, lon: f64, lat: f64) -> f32 {
        let (lon, lat) = ((lon as f32).to_radians(), (lat as f32).to_radians());
        let [u, v, deficit, water] = self.air(lon, lat);
        let (s, c) = lon.sin_cos();
        let (y, r) = lat.sin_cos();
        let p = Vector3::new(r * c, y, r * s);
        let wind = Vector3::new(-s * u - y * c * v, r * v, c * u - y * s * v);
        let [t, seed, next, travel] = self.detail;
        let a = (p - wind * (travel * t)).normalize();
        let b = (p + wind * (travel * (1. - t))).normalize();
        let blend = t * t * (3. - 2. * t);
        // Keep the RMS of unresolved fluctuations steady as one realization
        // replaces another. The flow bends the long axes of frontal bands.
        let norm = (blend * blend + (1. - blend).powi(2)).sqrt().recip();
        let distort = |mut q: Vector3<f32>, seed: f32| {
            let bend = noise(q * 4.2 + Vector3::repeat(seed)) * 0.064
                + noise(q * 15. + Vector3::repeat(seed)) * 0.009;
            q.y = (q.y + bend) * (1.4 + 1.6 * q.y.abs());
            q
        };
        let (fa, fb) = (distort(a, seed), distort(b, next));
        let n = |x: Vector3<f32>, y: Vector3<f32>, scale: f32| {
            let a = noise(x * scale + Vector3::repeat(seed));
            let b = noise(y * scale + Vector3::repeat(next));
            (a + (b - a) * blend) * norm
        };
        let fluctuation = 0.52 * n(fa, fb, 12.)
            + 0.32 * n(fa, fb, 33.)
            + 0.20 * n(fa, fb, 95.)
            + 0.21 * n(a, b, 172.)
            + 0.16 * n(a, b, 410.)
            + 0.12 * n(a, b, 920.)
            + 0.07 * n(a, b, 2050.);
        // Redistribute the simulated liquid within each column. Normalize
        // the second moment using the measured variance of the noise field.
        let contrast = 1.65 + 3. * deficit.min(0.25);
        let factor =
            (1. + contrast * fluctuation).max(0.).powi(2) / (1. + 0.095 * contrast * contrast);
        EXTINCTION * water * factor
    }
}

// 3D simplex gradient noise, mirrored in generated_clouds.wgsl.
pub(super) fn noise(p: Vector3<f32>) -> f32 {
    let cell = (p + Vector3::repeat(p.sum() / 3.)).map(f32::floor);
    let a = p - cell + Vector3::repeat(cell.sum() / 6.);
    let order = Vector3::new((a.x >= a.y) as i32, (a.y >= a.z) as i32, (a.z > a.x) as i32);
    let rank = order + Vector3::repeat(1) - Vector3::new(order.z, order.x, order.y);
    let first = rank.map(|v| (v == 2) as i32);
    let second = rank.map(|v| (v >= 1) as i32);
    let base = cell.map(|v| v as i32);
    let gradient = |cell: Vector3<i32>, delta: Vector3<f32>| {
        let mut h = (cell.x as u32).wrapping_mul(0x9e37_79b9)
            ^ (cell.y as u32).wrapping_mul(0x85eb_ca6b)
            ^ (cell.z as u32).wrapping_mul(0xc2b2_ae35);
        h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
        h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
        h ^= h >> 16;
        let axis = (h >> 2) as usize % 3;
        let x = delta[axis] * if h & 1 == 0 { 1. } else { -1. };
        let y = delta[(axis + 1) % 3] * if h & 2 == 0 { 1. } else { -1. };
        (0.6 - delta.norm_squared()).max(0.).powi(4) * (x + y)
    };
    32. * (gradient(base, a)
        + gradient(
            base + first,
            a - first.cast::<f32>() + Vector3::repeat(1. / 6.),
        )
        + gradient(
            base + second,
            a - second.cast::<f32>() + Vector3::repeat(1. / 3.),
        )
        + gradient(base + Vector3::repeat(1), a - Vector3::repeat(0.5)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeking_matches_forward_integration_and_crosses_boundaries_continuously() {
        let mut clock = Timeline::default();
        let before = clock.scenario(-0.02);
        let after = clock.scenario(0.02);
        let direct = Scenario::new(0.02);
        assert_eq!(after.fields, direct.fields);
        for y in (-80..=80).step_by(10) {
            for x in (-180..180).step_by(10) {
                let obs = |s: &Scenario| (-s.optical_depth(x as f64, y as f64)).exp();
                assert!((obs(&before) - obs(&after)).abs() < 0.01);
            }
        }
        // Regression for the former instantaneous sign flip of a cyclone.
        let a = clock.scenario(1797053415.);
        let b = clock.scenario(1797053416.);
        let transmittance = |s: &Scenario| (-s.optical_depth(73.17, -2.)).exp();
        assert!((transmittance(&a) - transmittance(&b)).abs() < 0.03);
        assert_eq!(clock.scenario(-0.02).fields, before.fields);
    }

    #[test]
    fn procedural_detail_cannot_create_water_in_a_dry_column() {
        let field = std::sync::Arc::new(vec![[5., -2., 0., 0.]; atmosphere::CELLS]);
        let s = Scenario::from_fields(900., [field.clone(), field]);
        for lat in (-85..85).step_by(5) {
            for lon in (-180..180).step_by(5) {
                assert_eq!(s.optical_depth(lon as f64, lat as f64), 0.);
            }
        }
    }

    #[test]
    fn moisture_produces_clear_sky_and_both_thin_and_thick_clouds() {
        let scenario = Scenario::new(0.);
        let mut count = [0; 3];
        for y in (-80..80).step_by(4) {
            for x in (-180..180).step_by(4) {
                let depth = scenario.optical_depth(x as f64, y as f64);
                assert!(depth.is_finite() && depth >= 0.);
                count[0] += usize::from(depth == 0.);
                count[1] += usize::from((0.3..3.6).contains(&depth));
                count[2] += usize::from(depth >= 23.);
            }
        }
        assert!(count.into_iter().all(|v| v > 40), "{count:?}");
    }

    #[test]
    fn weather_is_periodic_across_the_date_line() {
        let s = Scenario::new(900.);
        for lat in -89..90 {
            let west = (-s.optical_depth(-180., lat as f64)).exp();
            let east = (-s.optical_depth(180., lat as f64)).exp();
            assert!((west - east).abs() < 0.005);
        }
    }
}
