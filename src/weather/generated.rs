//! The same cloud water and optical depth are sampled for the globe, map,
//! coverage statistic and satellite footprint. No camera state enters the model.

use super::atmosphere::{self, Field, HEIGHT, RADIUS, STEP, WIDTH};
#[cfg(test)]
use super::atmosphere::{Column, Timeline};
use nalgebra::Vector3;

// Visible extinction of liquid droplets, effective radius 12 micrometres.
const EXTINCTION: f32 = 3. / (2. * 1000. * 12.0e-6);
const TURBULENCE_SECONDS: f64 = 21600.;

// Differential rotation around the same pressure centres that force
// the solver. Use Earth-centred coordinates to cross the dateline.
#[derive(Clone, Copy)]
pub(super) struct Circulation {
    pub axis: Vector3<f32>,
    pub scale: f32,
    pub spin: f32,
}

#[derive(Clone)]
pub struct Scenario {
    pub fields: [Field; 2],
    pub fraction: f32,
    pub detail: [f32; 4],
    pub(super) lows: Vec<Circulation>,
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
        let mut scenario = Scenario {
            lows: Vec::new(),
            fields,
            fraction: seconds.rem_euclid(STEP) as f32 / STEP as f32,
            detail: [
                (age - age.floor()) as f32,
                seed(epoch),
                seed(epoch + 1),
                TURBULENCE_SECONDS as f32 / RADIUS,
            ],
        };
        scenario.lows = [-1., 1.]
            .into_iter()
            .flat_map(|h| atmosphere::extratropical_lows(seconds / 86400., h))
            .map(|low| scenario.storm_circulation(low))
            .collect();
        scenario
    }

    fn storm_circulation(&self, low: atmosphere::Low) -> Circulation {
        let (s, c) = low.lat.sin_cos();
        let (a, b) = low.lon.sin_cos();
        // Estimate vertical vorticity of the actual transport wind across
        // the core, in a local tangent plane. A low with no cyclonic wind
        // must not introduce a swirl. Half the curl is angular velocity.
        let h = 0.68 * low.radius;
        let sample = |east: f32, north: f32| self.wind(low.lon + east * h / c, low.lat + north * h);
        let dv = sample(1., 0.)[1] - sample(-1., 0.)[1];
        let du = sample(0., 1.)[0] - sample(0., -1.)[0];
        let sign = low.lat.signum();
        let rate = (sign * (dv - du) / (4. * h * RADIUS)).max(0.);
        // Limit the deformation of older fronts. Fade both ends of a
        // disturbance's lifetime even when two lows overlap.
        let spin = 2.7 * (rate * 86400. / 1.65).tanh() * (1.55 * low.strength).min(1.);
        Circulation {
            axis: Vector3::new(c * b, s, c * a),
            scale: 2. / low.radius.powi(2),
            spin: sign * spin,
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
    // frame. This is also evaluated on a 1152 x 576 grid by atmosphere.wgsl.
    fn advect<const N: usize>(
        &self,
        lon: f32,
        lat: f32,
        sample: fn(&Field, f32, f32) -> [f32; N],
    ) -> ([f32; 2], [f32; N]) {
        let [x, y] = Self::grid_position(lon, lat);
        let t = self.fraction;
        let [u, v] = self.velocity_at(x, y);
        let dt = STEP as f32 * (HEIGHT as f32 / std::f32::consts::PI) / RADIUS;
        let dx = u * dt / lat.cos().max(0.35);
        let dy = -v * dt;
        let a = sample(&self.fields[0], x - t * dx, y - t * dy);
        let b = sample(&self.fields[1], x + (1. - t) * dx, y + (1. - t) * dy);
        ([u, v], std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t))
    }

    pub(crate) fn air(&self, lon: f32, lat: f32) -> [f32; 12] {
        let (wind, mut air) = self.advect(lon, lat, atmosphere::sample);
        air[..2].copy_from_slice(&wind);
        let scale = air[3].powi(3);
        for value in &mut air[3..6] {
            *value *= scale;
        }
        air
    }

    pub(crate) fn water(&self, lon: f32, lat: f32) -> [f32; 4] {
        self.advect(lon, lat, atmosphere::sample_water).1
    }

    // Rodrigues rotation with a smooth falloff. Mirrored in atmosphere.wgsl.
    fn circulation(&self, p: Vector3<f32>) -> (Vector3<f32>, f32) {
        let mut disp = Vector3::<f32>::zeros();
        let mut influence = 0.0_f32;
        for &Circulation { axis, scale, spin } in &self.lows {
            let cos_distance = axis.dot(&p);
            let d2 = (1. - cos_distance).max(0.) * scale;
            if d2 > 9. {
                continue;
            }
            let amount = ((-0.53 * d2).exp() - 0.0085).max(0.);
            let (s, c) = (spin * amount).sin_cos();
            disp += (axis * cos_distance - p) * (1. - c) + axis.cross(&p) * s;
            influence = influence.max((spin.abs() * 0.72 * amount).min(1.));
        }
        (disp, influence)
    }

    pub fn optical_depth(&self, lon: f64, lat: f64) -> f32 {
        self.cloud_properties::<false>(lon, lat).0
    }

    pub fn cloud_altitude(&self, lon: f64, lat: f64) -> Option<f32> {
        let (depth, altitude) = self.cloud_properties::<true>(lon, lat);
        (depth >= super::CLOUD_THRESHOLD).then_some(altitude)
    }

    // Optical depth and extinction-weighted mean altitude (km above sea level).
    // Only the altitude probe needs the extra moment samples.
    fn cloud_properties<const ALTITUDE: bool>(&self, lon: f64, lat: f64) -> (f32, f32) {
        let (lon, lat) = ((lon as f32).to_radians(), (lat as f32).to_radians());
        let [u, v, height, local_water, ..] = self.air(lon, lat);
        if local_water <= 0. {
            return (0., 0.);
        }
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
        let n = |x: Vector3<f32>, y: Vector3<f32>, scale: f32| {
            let a = noise(x * scale + Vector3::repeat(seed));
            let b = noise(y * scale + Vector3::repeat(next));
            (a + (b - a) * blend) * norm
        };
        // Advected displacement of the unresolved moisture boundary, in
        // tangent coordinates. It vanishes towards either polar singularity.
        let billow = n(a, b, 94.);
        let cell = n(a, b, 210.);
        let wx = n(a, b, 16.);
        let wy = n(a, b, 26.);
        let cloud_lon = lon + 0.021 * wx + 0.009 * billow;
        let cloud_lat = lat + r * (0.019 * wy + 0.006 * cell);
        let [_, _, _, water, low, high, broken, convective, ..] = self.air(cloud_lon, cloud_lat);
        if water <= 0. {
            return (0., 0.);
        }
        // Keep small cells in the local flow. Only broad formations and
        // ribbons follow the turning of the large-scale front.
        let (disp, influence) = self.circulation(p);
        let grain = n(a, b, 460.);
        let fine = 0.16 * n(a, b, 970.) + 0.10 * n(a, b, 2100.);
        let cluster = n(a, b, 39.);
        let a = (a + disp).normalize();
        let b = (b + disp).normalize();
        let broad = n(a, b, 10.);

        // Warp a separate elongated field for the lifted and sheared layers.
        let bend = 0.009 * wx + 0.006 * wy - 0.00039 * height * y * (1. - influence);
        let ribbon = |q: Vector3<f32>| Vector3::new(q.x, (q.y + bend) * 1.65, q.z);
        let (fa, fb) = (ribbon(a), ribbon(b));
        let streak = 0.49 * n(fa, fb, 12.) + 0.23 * n(fa, fb, 39.) + 0.18 * billow;
        let patch = 0.58 * broad + 0.38 * cluster + 0.16 * billow;
        let edge = 0.14 * grain + fine;
        // A capped marine layer keeps a sheet between cells. In less stable
        // air the same low-level water collects in separated updrafts.
        let deck = 0.35 * patch + 0.71 * streak + 0.24 * cell + 0.34 * edge;
        let cumulus = 0.60 * patch + 0.28 * billow + 0.34 * cell + 0.80 * edge;
        let breakup = (1. - (water / 0.09).min(1.)) * broken;
        let cells = 0.54 * cell + 0.31 * grain + 0.35 * patch + fine;
        let low_factor = mix(
            mix(power(deck, 1.4), peaks(cumulus), broken),
            peaks(cells),
            breakup,
        );

        let plume = 1.14 * patch + 0.10 * cell + 0.27 * edge;
        let veil = streak + 0.19 * wy + 0.20 * cell + 0.60 * edge;
        let middle = (water - low - high).max(0.);
        let mid_factor = mix(power(veil, 1.50), peaks(plume), convective);
        let high_factor = mix(
            power(veil, 2.4),
            power(1.14 * patch + 0.12 * billow + 0.21 * edge, 1.75),
            convective,
        );
        // Do not import cloud into dry columns at the edge of a bank.
        let limit = (2. * local_water / (local_water + water + 0.0001)).min(1.25)
            * mix(
                1.,
                power(streak + 0.28 * patch + 0.18 * wx, 2.2),
                0.68 * influence,
            );
        let path = low * low_factor + middle * mid_factor + high * high_factor;
        let depth = EXTINCTION * limit * path;
        if !ALTITUDE || depth <= 0. {
            return (depth, 0.);
        }
        let (_, [l, m, h]) = self.advect(cloud_lon, cloud_lat, atmosphere::sample_height_moments);
        let scale = water.sqrt().sqrt().powi(3);
        let altitude = scale * (l * low_factor + m * mid_factor + h * high_factor) / path;
        (depth, altitude)
    }
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

// Positive optical path with approximate normalization for subgrid variance.
fn peaks(n: f32) -> f32 {
    (0.62 + 2.15 * n).max(0.).powi(4) / 1.9
}
fn power(n: f32, contrast: f32) -> f32 {
    (1. + contrast * n).max(0.).powi(2) / (1. + 0.10 * contrast * contrast)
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
    fn pressure_tracks_cannot_rotate_clouds_in_still_air() {
        let field = std::sync::Arc::new(vec![Column::default(); atmosphere::CELLS]);
        let s = Scenario::from_fields(900., [field.clone(), field]);
        assert!(!s.lows.is_empty());
        assert!(s.lows.iter().all(|l| l.spin == 0.));
    }

    #[test]
    fn procedural_detail_cannot_create_water_in_a_dry_column() {
        let mut dry = Column::default();
        dry[..2].copy_from_slice(&[5., -2.]);
        let field = std::sync::Arc::new(vec![dry; atmosphere::CELLS]);
        let s = Scenario::from_fields(900., [field.clone(), field]);
        for lat in (-85..85).step_by(5) {
            for lon in (-180..180).step_by(5) {
                assert_eq!(s.optical_depth(lon as f64, lat as f64), 0.);
            }
        }
    }

    #[test]
    fn wet_to_dry_transition_preserves_layers_and_tapers_to_zero() {
        let mut columns = vec![Column::default(); atmosphere::CELLS];
        // Last two columns at the dateline are wet, with a quarter of
        // their water in low cloud. The cells to the east are dry.
        let mut wet = Column::default();
        wet[3..6].copy_from_slice(&[0.5, 0.125, 0.375]);
        for row in columns.chunks_exact_mut(WIDTH) {
            row[WIDTH - 2..].fill(wet);
        }
        let field = std::sync::Arc::new(columns);
        let s = Scenario::from_fields(900., [field.clone(), field]);
        let dx = std::f32::consts::TAU / WIDTH as f32;
        let edge = |x| s.air(std::f32::consts::PI + x * dx, 0.);
        let [_, _, _, water, low, high, ..] = edge(0.);
        assert!((edge(-1.)[3] - 0.0625).abs() < 1e-6);
        assert!(water > 0. && water < 0.01);
        assert!((low / water - 0.25).abs() < 1e-6 && (low + high - water).abs() < 1e-6);
        assert_eq!(edge(1.)[3], 0.);
        for lat in -75..75 {
            assert_eq!(s.optical_depth(-178.8, lat as f64), 0.);
        }
    }

    #[test]
    fn unstable_low_cloud_breaks_into_more_gaps_at_equal_water_path() {
        let gaps = |broken| {
            let mut wet = Column::default();
            wet[3..7].copy_from_slice(&[0.5, 0.5, 0., broken]);
            let field = std::sync::Arc::new(vec![wet; atmosphere::CELLS]);
            let s = Scenario::from_fields(7200., [field.clone(), field]);
            (0..720)
                .filter(|i| s.optical_depth(*i as f64 / 2. - 180., -10.) < 0.3)
                .count()
        };
        let (sheet, cells) = (gaps(0.), gaps(1.));
        assert!(
            cells > sheet + 100,
            "{cells} gaps in broken cloud vs {sheet} in a sheet"
        );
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
