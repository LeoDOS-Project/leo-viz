//! Forced shallow-water perturbations about a balanced zonal flow. Eight moist layers
//! are transported with height-dependent shear. All quantities are SI except pressure
//! (hPa) and temperature (C). This is a synthetic atmosphere, not a forecast.

use super::generated::noise;
use super::thermodynamics::{overturn, precipitate, saturation, Layer, N, PRESSURE};
use nalgebra::Vector3;
use std::{
    collections::VecDeque,
    f32::consts::{PI, TAU},
    sync::Arc,
};

pub const WIDTH: usize = 288;
pub const HEIGHT: usize = WIDTH / 2;
pub const CELLS: usize = WIDTH * HEIGHT;
pub const STEP: f64 = 1800.;
pub const RADIUS: f32 = 6_371_000.;
const DT: f32 = STEP as f32;
const DY: f32 = PI * RADIUS / HEIGHT as f32;
const GRAVITY: f32 = 9.81;
// Hydrostatic mass per unit area of a 100 hPa slab in kg/m².
const LAYER_MASS: f32 = 10_000. / GRAVITY;
const DEPTH: f32 = 80.; // equivalent depth of the wave mode
const RELIEF: &[u8; CELLS] = include_bytes!("relief.bin"); // scripts/weather-relief.py
const LAND: &[u8; CELLS] = include_bytes!("land.bin"); // scripts/weather-land.py
const FORCING_STEPS: i64 = 12;
const WARMUP: i64 = 96; // two days of forcing before publishing a cold start
const MAX_REPLAY: i64 = 144; // three days, including warm-up

// Keep a day and a half of six-hour checkpoints and a day of rendering frames.
const CHECKPOINTS: usize = 7;
const FRAMES: usize = 48;

#[derive(Clone, Copy, Default)]
struct Cell {
    east: f32,
    north: f32,
    height: f32,
    layers: [Layer; N],
    precipitation: [f32; 2], // surface rain and snow, kg/kg of one slab per step
    surface: f32,            // skin temperature anomaly in K
    shear: [f32; 2],         // upper minus lower velocity (m/s)
}

#[derive(Clone, Copy)]
struct Row {
    dx: f32,
    coriolis: f32,
    jet: f32,
    tropical: f32,
    storm: f32,
    temperature: f32,
    cos: f32,
    sin: f32,
}

impl Row {
    fn new(y: usize, season: f32) -> Self {
        let lat = PI * (0.5 - (y as f32 + 0.5) / HEIGHT as f32);
        let (sin, cos) = lat.sin_cos();
        let storm = (-((lat.abs() - 0.90) / 0.31).powi(2)).exp();
        let tropical = (-((lat - 0.10 * season) / 0.32).powi(2)).exp();
        Self {
            // Limit the zonal derivative near the pole for the gravity-wave CFL.
            dx: DY * cos.max(0.35),
            coriolis: 2. * 7.292115e-5 * sin,
            jet: cos * (21. * storm - 7. * (-((lat - 0.10 * season) / 0.34).powi(2)).exp()),
            temperature: 19. - 43. * sin * sin + 7. * season * sin,
            tropical,
            storm,
            cos,
            sin,
        }
    }

    fn humidity(self, land: f32) -> f32 {
        // Dry descending air on the equatorward side of the storm tracks.
        0.848 - 0.018 * self.tropical + 0.055 * self.storm + 0.080 * self.sin.powi(8)
            - land * (0.21 - 0.12 * self.tropical - 0.165 * self.storm - 0.09 * self.sin.powi(8))
    }
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

struct Stencil {
    indices: [usize; 4],
    x: f32,
    y: f32,
}
impl Stencil {
    fn at(x: f32, y: f32) -> Self {
        let y = y.clamp(0., (HEIGHT - 1) as f32);
        let a = (x.floor() as i32).rem_euclid(WIDTH as i32) as usize;
        let b = (a + 1) % WIDTH;
        let j = y as usize * WIDTH;
        let k = (j + WIDTH).min(CELLS - WIDTH);
        Self {
            indices: [a + j, b + j, a + k, b + k],
            x: x - x.floor(),
            y: y.fract(),
        }
    }
    fn sample(&self, values: [f32; 4]) -> f32 {
        let [a, b, c, d] = values;
        mix(mix(a, b, self.x), mix(c, d, self.x), self.y)
    }
    fn layer(&self, field: &[Cell], k: usize) -> Layer {
        let l = self.indices.map(|i| field[i].layers[k]);
        Layer {
            temperature: self.sample(l.map(|c| c.temperature)),
            vapour: self.sample(l.map(|c| c.vapour)),
            liquid: self.sample(l.map(|c| c.liquid)),
            ice: self.sample(l.map(|c| c.ice)),
            rain: self.sample(l.map(|c| c.rain)),
            snow: self.sample(l.map(|c| c.snow)),
        }
    }
}

fn neighbours(i: usize) -> [usize; 4] {
    let x = i % WIDTH;
    [
        if x == 0 { i + WIDTH - 1 } else { i - 1 },
        if x + 1 == WIDTH { i + 1 - WIDTH } else { i + 1 },
        if i < WIDTH { i } else { i - WIDTH },
        if i + WIDTH >= CELLS { i } else { i + WIDTH },
    ]
}

// These are environmental targets. The solver transports and condenses
// the water, including after a pressure disturbance has dissipated.
#[derive(Clone, Copy, Default)]
struct Forcing {
    height: f32,
    humidity: f32,
    lapse: f32,
    ascent: f32,
    surface: f32,
}

fn bell(x: f32) -> f32 {
    (-x * x).exp()
}

// Key each disturbance by its birth time so rewinding recovers its life cycle.
fn disturbance(birth: i64, hemisphere: f32) -> impl FnMut() -> f32 {
    let mut state = (birth as u32).wrapping_mul(0xa511e9b3) ^ hemisphere.to_bits();
    move || {
        state = state.wrapping_add(0x9e3779b9);
        let mut h = state;
        h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
        h = (h ^ (h >> 15)).wrapping_mul(0x846ca68b);
        ((h ^ (h >> 16)) >> 8) as f32 / 16777216.
    }
}

// Up to 3.6 births per day per hemisphere, each lasting at most 4.8 days.
pub(super) const LOWS_PER_HEMISPHERE: usize = 18;

#[derive(Clone, Copy)]
pub(super) struct Low {
    pub lon: f32,
    pub lat: f32,
    pub radius: f32,
    pub strength: f32,
    pub tilt: f32,
    pub twist: f32,
}

pub(super) fn extratropical_lows(days: f64, hemisphere: f32) -> impl Iterator<Item = Low> {
    let count = if hemisphere < 0. { 3.6 } else { 2.8 };
    let now = days * count;
    let last = now.floor() as i64;
    (last + 1 - LOWS_PER_HEMISPHERE as i64..=last).filter_map(move |birth| {
        let mut draw = disturbance(birth, hemisphere);
        let age = (now - birth as f64) as f32 / count as f32;
        let life = 2.6 + 2.2 * draw();
        if age >= life {
            return None;
        }
        let t = age / life;
        let strength = (PI * t).sin().powi(2) * (0.68 + 0.78 * draw());
        let lon = TAU * draw() + age * (0.16 + 0.14 * draw());
        let lat = 0.56 + 0.32 * draw() + 0.24 * t;
        let radius = 0.111 + 0.092 * draw();
        let tilt = 0.25 + draw() * 0.85;
        let twist = (4.8 + 3.0 * draw()) * t;
        Some(Low {
            lon,
            lat: lat * hemisphere,
            radius,
            strength,
            tilt,
            twist,
        })
    })
}

// The upstream temperature boundary turns faster near the low, bending
// the front and leaving dry air behind it.
fn storm_track(field: &mut [Forcing], days: f64, hemisphere: f32) {
    for Low {
        lon,
        lat,
        radius,
        strength,
        tilt,
        twist,
    } in extratropical_lows(days, hemisphere)
    {
        let lat = lat.abs();
        let (sy, cy) = lat.sin_cos();
        // East / poleward tangent coordinates have the same orientation
        // relative to the circulation in both hemispheres.
        for y in 0..HEIGHT {
            let phi = hemisphere * PI * (0.5 - (y as f32 + 0.5) / HEIGHT as f32);
            if (phi - lat).abs() > 3.5 * radius {
                continue;
            }
            let (s, c) = phi.sin_cos();
            for x in 0..WIDTH {
                let lambda = TAU * ((x as f32 + 0.5) / WIDTH as f32 - 0.5) - lon;
                let (sl, cl) = lambda.sin_cos();
                let d2 = 2. * (1. - (s * sy + c * cy * cl)) / (radius * radius);
                if d2 > 12. {
                    continue;
                }
                let east = c * sl / radius;
                let pole = (s * cy - c * sy * cl) / radius;
                let spin = twist / (1. + 0.90 * d2);
                let (a, b) = (tilt + spin).sin_cos();
                let along = east * b + pole * a;
                let across = pole * b - east * a + 0.49 - 0.10 * along * along;
                let front = bell(across / (0.22 + 0.16 * along.max(0.)));
                let envelope = strength * (-0.19 * d2).exp();
                let f = &mut field[y * WIDTH + x];
                f.height -= 250. * strength * (-0.65 * d2).exp();
                f.humidity +=
                    envelope * (0.47 * front - 0.37 * bell((across - 0.69) / 0.46) - 0.045);
                // Subsiding dry intrusion wraps around the warm conveyor.
                f.ascent += envelope * (1.18 * front - 0.85 * bell((across - 0.90) / 0.38));
                f.lapse += envelope * (3. * across.tanh() - 2. * front);
            }
        }
    }
}

// Warm-ocean disturbances move with the trade winds and gradually turn
// poleward. Land and dry air inhibit the moist circulation. This is a
// parameterization of organized convection, not a resolved hurricane eye.
fn tropical_lows(field: &mut [Forcing], days: f64) {
    let last = days.floor() as i64;
    for birth in last - 5..=last {
        let age = (days - birth as f64) as f32;
        let mut draw = disturbance(birth, 0.);
        let hemi = if draw() < 0.5 + 0.38 * season_at(birth as f64) {
            1.
        } else {
            -1.
        };
        let t = age / (3. + 2. * draw());
        if t >= 1. {
            continue;
        }
        let lon = TAU * draw() - age * (0.085 + 0.07 * draw()) + 0.30 * t * t;
        let lat = 0.135 + 0.17 * draw() + 0.26 * t * t;
        let radius = 0.062 + 0.044 * draw();
        let strength = (PI * t).sin().powi(2) * (0.65 + 0.85 * draw());
        let (sy, cy) = lat.sin_cos();
        let centre = Stencil::at(
            (lon / TAU + 0.5) * WIDTH as f32 - 0.5,
            (0.5 - hemi * lat / PI) * HEIGHT as f32 - 0.5,
        );
        let ocean = 1. - centre.sample(centre.indices.map(|i| LAND[i] as f32 / 255.));
        let humidity = centre.sample(centre.indices.map(|i| field[i].humidity));
        let warmth = centre.sample(centre.indices.map(|i| field[i].surface));
        let fuel = (0.72 + 3. * humidity + 0.12 * warmth).clamp(0., 1.);
        for y in 0..HEIGHT {
            let phi = hemi * PI * (0.5 - (y as f32 + 0.5) / HEIGHT as f32);
            if (phi - lat).abs() > 3. * radius {
                continue;
            }
            let (s, c) = phi.sin_cos();
            for x in 0..WIDTH {
                let lambda = TAU * ((x as f32 + 0.5) / WIDTH as f32 - 0.5) - lon;
                let (sl, cl) = lambda.sin_cos();
                let d2 = 2. * (1. - (s * sy + c * cy * cl)) / (radius * radius);
                if d2 > 9. {
                    continue;
                }
                let envelope = strength * ocean * fuel * (-0.55 * d2).exp();
                let spin = 6. * t / (1. + d2);
                let feeder = (s * cy - c * sy * cl) * spin.cos() - c * sl * spin.sin();
                let band = bell(feeder / (0.27 * radius));
                let lift = envelope * (0.95 * band + (-2. * d2).exp());
                let f = &mut field[y * WIDTH + x];
                f.height -= 155. * envelope;
                f.humidity += lift * 0.38 - envelope * 0.10;
                f.ascent += lift;
                f.lapse += 2. * lift;
            }
        }
    }
}

fn season_at(days: f64) -> f32 {
    ((days - 79.) * std::f64::consts::TAU / 365.2425).sin() as f32
}

fn forcing(step: i64) -> Vec<Forcing> {
    let days = step as f64 * STEP / 86400.;
    let phase = |rate: f64| (days * rate).rem_euclid(std::f64::consts::TAU) as f32;
    let offset = Vector3::new(
        phase(0.053).sin() * 6.,
        phase(0.039).cos() * 7.,
        phase(0.071).cos() * 4.,
    );
    let mut field = Vec::with_capacity(CELLS);
    let season = season_at(days);
    for y in 0..HEIGHT {
        let r = Row::new(y, season);
        for x in 0..WIDTH {
            let lon = TAU * ((x as f32 + 0.5) / WIDTH as f32 - 0.5);
            let at = |angle: f32| {
                let (s, k) = (lon - angle).sin_cos();
                Vector3::new(r.cos * k, r.sin, r.cos * s)
            };
            let west = (1. - r.sin.abs() * 2.).clamp(0., 1.);
            let wave = |scale: f32, shift: Vector3<f32>| {
                let a = noise(at(phase(0.19)) * scale + shift);
                if west == 0. {
                    return a;
                }
                let b = noise(at(phase(-0.085)) * scale + shift);
                mix(a, b, west) / ((1. - west).powi(2) + west * west).sqrt()
            };
            let broad = wave(3.2, offset);
            let front = wave(8.5, -offset);
            let land = LAND[y * WIDTH + x] as f32 / 255.;
            // Uneven surface warmth and travelling waves favour distinct
            // convective regions. Avoid specifying an unbroken cloud belt.
            let basin = noise(at(0.) * 1.6 + offset * 0.25);
            let surface = 2.7 * broad + 1.3 * front + 3.8 * basin;
            let convection =
                r.tropical * (0.63 * front + 0.46 * basin + 0.28 * broad + 0.07).max(0.);
            let marine = (1. - land) * bell((r.sin.abs() - 0.39) / 0.24);
            // Maritime air near the eastern margins of ocean basins is
            // more likely to remain capped by a stable layer.
            // Keep the original 22.5° reach as grid spacing changes.
            let east_land = (1..=4)
                .map(|n| {
                    let dx = n as f32 * WIDTH as f32 / 64.;
                    let at = |i| LAND[y * WIDTH + (x + i) % WIDTH] as f32;
                    mix(at(dx as usize), at(dx as usize + 1), dx.fract())
                })
                .sum::<f32>()
                / (4. * 255.);
            let inversion = marine * (0.30 + 0.92 * east_land + 0.9 * broad).clamp(0., 1.);
            let marine_lid = inversion * (1. - convection).max(0.);
            field.push(Forcing {
                surface,
                height: (90. * broad + 23. * front) * r.cos.sqrt() - 26. * convection,
                humidity: -0.070 * broad
                    + 0.068 * front
                    + 0.042 * convection
                    + 0.097 * basin * r.cos
                    + 0.105 * marine_lid,
                lapse: 2.8 * front + 1.6 * convection - 7.5 * marine_lid,
                ascent: 0.46 * convection,
            });
        }
    }
    tropical_lows(&mut field, days);
    for hemisphere in [-1., 1.] {
        storm_track(&mut field, days, hemisphere);
    }
    field
}

// Geostrophic part of the vertical wind difference. Thermal contrasts
// also drive the evolving ageostrophic component in Run::advance.
fn thermal_gradient(cells: &[Cell], i: usize, r: Row) -> [f32; 2] {
    let [w, e, n, s] = neighbours(i).map(|k| {
        let l = &cells[k].layers;
        (l[1].temperature + l[3].temperature + l[5].temperature) / 3.
    });
    let factor = 0.5 * 287. * (950.0_f32 / 350.).ln();
    [factor * (e - w) / r.dx, factor * (n - s) / DY]
}

fn initial_shear(cells: &[Cell], i: usize, r: Row) -> [f32; 2] {
    let [gx, gy] = thermal_gradient(cells, i, r);
    let factor = r.coriolis / (r.coriolis.powi(2) + 0.00005_f32.powi(2));
    [
        (-factor * gy).clamp(-25., 25.),
        (factor * gx).clamp(-25., 25.),
    ]
}

const LEVEL: [f32; N] = [-0.5, -0.41, -0.31, -0.18, -0.04, 0.12, 0.30, 0.50];
const SPREAD: [f32; N] = [0.215, 0.23, 0.22, 0.20, 0.20, 0.20, 0.19, 0.19];
const COOLING: [f32; N] = [0., 5.8, 12., 19., 27., 36., 46., 58.];
const DRYING: [f32; N] = [0.025, 0.02, 0.065, 0.11, 0.14, 0.17, 0.20, 0.27];

fn elevation(i: usize) -> f32 {
    RELIEF[i] as f32 * 25.
}

fn slope_wind(i: usize, r: Row, u: f32, v: f32) -> f32 {
    let [w, e, n, s] = neighbours(i).map(elevation);
    (0.5 * (u * (e - w) / r.dx + v * (n - s) / DY)).clamp(-0.2, 0.2)
}

// Cosine of solar zenith angle at each longitude, before latitude and
// declination corrections. Clock seconds are UTC, noon at Greenwich.
fn hour_angles(step: i64) -> [f32; WIDTH] {
    let phase = step.rem_euclid(48) as f32 / 48.;
    std::array::from_fn(|x| (TAU * ((x as f32 + 0.5) / WIDTH as f32 + phase)).cos())
}

fn daylight(r: Row, declination: (f32, f32), hour: f32) -> f32 {
    (r.sin * declination.0 + r.cos * declination.1 * hour).max(0.)
}

struct Run {
    cells: Vec<Cell>,
    work: Vec<Cell>,
    forcing: [Vec<Forcing>; 2],
    step: i64,
    ready_from: i64,
}

fn rows(step: i64) -> [Row; HEIGHT] {
    let days = step as f64 * STEP / 86400.;
    let season = season_at(days);
    std::array::from_fn(|y| Row::new(y, season))
}

impl Run {
    fn new(epoch: i64) -> Self {
        debug_assert_eq!(epoch.rem_euclid(FORCING_STEPS), 0);
        let rows = rows(epoch);
        let forcing = [forcing(epoch), forcing(epoch + FORCING_STEPS)];
        let mut cells = vec![Cell::default(); CELLS];
        for (i, c) in cells.iter_mut().enumerate() {
            let r = rows[i / WIDTH];
            let f = forcing[0][i];
            c.height = f.height;
            c.surface = f.surface;
            c.layers = std::array::from_fn(|j| {
                let temperature = r.temperature + 5. - COOLING[j] + f.surface;
                let rh = r.humidity(LAND[i] as f32 / 255.) - DRYING[j] + f.humidity;
                let mut layer = Layer {
                    temperature,
                    vapour: rh.clamp(0.15, 1.06) * saturation(temperature, PRESSURE[j]),
                    ..Layer::default()
                };
                layer.adjust(PRESSURE[j], SPREAD[j]);
                layer
            });
        }
        // Regularized geostrophic initialization. The equator is continuous.
        for i in 0..CELLS {
            let r = rows[i / WIDTH];
            let [w, e, n, s] = neighbours(i).map(|k| cells[k].height);
            let factor = 0.5 * GRAVITY * r.coriolis / (r.coriolis.powi(2) + 0.00005_f32.powi(2));
            cells[i].shear = initial_shear(&cells, i, r);
            cells[i].east = r.jet - factor * (n - s) / DY;
            cells[i].north = factor * (e - w) / r.dx;
        }
        Self {
            forcing,
            cells,
            work: vec![Cell::default(); CELLS],
            step: epoch,
            ready_from: epoch + WARMUP,
        }
    }

    fn advance(&mut self) {
        let rows = rows(self.step);
        let sun = (0.4091 * season_at(self.step as f64 * STEP / 86400.)).sin_cos();
        let hours = hour_angles(self.step);
        let phase = self.step.rem_euclid(FORCING_STEPS) as f32 / FORCING_STEPS as f32;
        // Semi-Lagrangian transport. Update thickness from horizontal convergence
        // before taking its pressure gradient (forward-backward gravity wave step).
        let advance_column = |i: usize, dst: &mut Cell| {
            let r = rows[i / WIDTH];
            let src = &self.cells[i];
            let [w, e, n, s] = neighbours(i).map(|k| &self.cells[k]);
            let convergence = 0.5 * ((w.east - e.east) / r.dx + (s.north - n.north) / DY);
            let departure = |u: f32, v: f32| {
                Stencil::at(
                    (i % WIDTH) as f32 - DT * u / r.dx,
                    (i / WIDTH) as f32 + DT * v / DY,
                )
            };
            let stencil = departure(src.east, src.north);
            let cells = stencil.indices.map(|k| &self.cells[k]);
            dst.east = stencil.sample(cells.map(|c| c.east));
            dst.north = stencil.sample(cells.map(|c| c.north));
            let height = stencil.sample(cells.map(|c| c.height));
            let [du, dv] = src.shear;
            let (a, b) = (self.forcing[0][i], self.forcing[1][i]);
            let pressure = mix(a.height, b.height, phase);
            let humidity = mix(a.humidity, b.humidity, phase);
            let lapse = mix(a.lapse, b.lapse, phase);
            let ascent = mix(a.ascent, b.ascent, phase).clamp(-1., 1.5);
            // Surface heating drives a thermal low. Temperature and moisture
            // perturbations can persist independently of imposed disturbances.
            dst.height =
                height + DT * DEPTH * convergence + 0.090 * (pressure - 6. * src.surface - height);
            let land = LAND[i] as f32 / 255.;
            let light = daylight(r, sun, hours[i % WIDTH]);
            let cloud = src.layers.iter().map(|l| l.optical_water()).sum::<f32>();
            let shade = cloud / (cloud + 0.00010);
            // Sea has greater thermal inertia. Remove a daily mean baseline
            // because the seasonal equilibrium already includes insolation.
            let net = light * (1. - 0.58 * shade) - 0.30 * r.cos;
            let target_skin = mix(a.surface, b.surface, phase) + (2.4 + 16. * land) * net;
            dst.surface = src.surface + (target_skin - src.surface) * (0.01 + 0.19 * land);
            let slope = slope_wind(i, r, src.east - 0.5 * du, src.north - 0.5 * dv);
            // Warm advection across a sloping temperature boundary lifts air.
            // Estimate the temperature change (K per step) near 850 hPa.
            let warm_advection = -0.5
                * DT
                * ((src.east - 0.41 * du) * (e.layers[1].temperature - w.layers[1].temperature)
                    / r.dx
                    + (src.north - 0.41 * dv)
                        * (n.layers[1].temperature - s.layers[1].temperature)
                        / DY);
            // Convergence below with outflow aloft produces ascent even
            // when the column-mean wind has no horizontal divergence.
            let differential =
                0.5 * ((e.shear[0] - w.shear[0]) / r.dx + (n.shear[1] - s.shear[1]) / DY);
            let uplift = (DT * (convergence + 0.16 * differential)
                + 0.023 * ascent
                + 0.36 * slope
                + 0.020 * warm_advection.clamp(-1., 1.))
            .clamp(-0.07, 0.07);
            let mut warming = 0.;
            for (j, layer) in dst.layers.iter_mut().enumerate() {
                let offset = LEVEL[j];
                *layer = departure(src.east + du * offset, src.north + dv * offset)
                    .layer(&self.cells, j);
                let coupling = [1., 0.61, 0.32, 0.16, 0.08, 0., 0., 0.][j];
                let t = r.temperature + 5. - COOLING[j] + dst.surface * coupling
                    - (lapse - 6.0 * r.sin.powi(8)) * (1. - coupling);
                let cooling = [7., 12., 16., 20., 23., 22., 17., 10.][j];
                layer.temperature +=
                    (t - layer.temperature) * (0.049 + 0.10 * coupling) - uplift * cooling;
                // The sea replenishes low-level vapour. Free-tropospheric
                // humidity relaxes more slowly, retaining transported plumes.
                let rh = r.humidity(land) - DRYING[j]
                    + humidity
                    + ascent * (0.032 + 0.17 * (1. - coupling))
                    + 0.020 * lapse.min(0.) * (1. - coupling)
                    + 0.011 * (1. - land) * coupling * dst.surface;
                let target = saturation(t, PRESSURE[j]) * rh.clamp(0.13, 1.10);
                layer.vapour += (target - layer.vapour)
                    * (0.046 + coupling * (0.10 - 0.035 * land) + ascent.abs() * 0.13);
            }
            overturn(&mut dst.layers, 2.1 * uplift);
            for (j, layer) in dst.layers.iter_mut().enumerate() {
                warming += layer.adjust(PRESSURE[j], SPREAD[j]);
            }
            let before = dst.layers.iter().map(|l| l.temperature).sum::<f32>();
            dst.precipitation = precipitate(&mut dst.layers);
            warming += dst.layers.iter().map(|l| l.temperature).sum::<f32>() - before;
            // Net latent heating changes the column thickness.
            dst.height += (287. / GRAVITY) * (950.0_f32 / 250.).ln() * warming / N as f32;
            // Damp two-cell waves in the centred pressure/divergence pair.
            let transported = |k: usize| {
                let advected = stencil.sample(cells.map(|c| c.shear[k]));
                let mean = (w.shear[k] + e.shear[k] + n.shear[k] + s.shear[k]) * 0.25;
                mix(advected, mean, 0.22 + 0.22 * r.sin.powi(4))
            };
            dst.shear = [transported(0), transported(1)];
        };
        // Adjacent output cells are independent until the pressure update.
        // Leave CPU capacity for the UI, satellite calculations and GPU driver.
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::scope(|scope| {
            let count = std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(4);
            let block = CELLS.div_ceil(count);
            let mut chunks = self.work.chunks_mut(block);
            let first = chunks.next().unwrap();
            let update = move |index: usize, chunk: &mut [Cell]| {
                for (offset, dst) in chunk.iter_mut().enumerate() {
                    advance_column(index * block + offset, dst);
                }
            };
            for (index, chunk) in chunks.enumerate() {
                scope.spawn(move || update(index + 1, chunk));
            }
            update(0, first);
        });
        #[cfg(target_arch = "wasm32")]
        for (i, dst) in self.work.iter_mut().enumerate() {
            advance_column(i, dst);
        }
        for (i, dst) in self.cells.iter_mut().enumerate() {
            let r = rows[i / WIDTH];
            let [w, e, n, s] = neighbours(i).map(|k| self.work[k].height);
            let c = self.work[i];
            let u = c.east - r.jet - DT * GRAVITY * 0.5 * (e - w) / r.dx;
            let v = c.north - DT * GRAVITY * 0.5 * (n - s) / DY;
            let (sin, cos) = (r.coriolis * DT).sin_cos();
            let drag = 0.958 - 0.016 * LAND[i] as f32 / 255.;
            *dst = c;
            // Use the newly updated temperature field for a forward-backward
            // gravity wave step. Split the upper-minus-lower pressure impulse
            // around the Coriolis rotation, then damp the vertical shear.
            let [gx, gy] = thermal_gradient(&self.work, i, r);
            let su = c.shear[0] - 0.5 * DT * gx;
            let sv = c.shear[1] - 0.5 * DT * gy;
            dst.shear = [
                (0.94 * (su * cos + sv * sin - 0.5 * DT * gx)).clamp(-32., 32.),
                (0.94 * (sv * cos - su * sin - 0.5 * DT * gy)).clamp(-32., 32.),
            ];
            dst.east = r.jet + drag * (u * cos + v * sin);
            dst.north = drag * (v * cos - u * sin);
        }
        self.step += 1;
        if self.step.rem_euclid(FORCING_STEPS) == 0 {
            self.forcing.swap(0, 1);
            self.forcing[1] = forcing(self.step + FORCING_STEPS);
        }
    }
}

// Five vec4s per grid point for interpolation and GPU upload.
// East and north velocity (m/s), height perturbation (m), liquid-equivalent optical water path
// (kg/m²), low and high water paths, low cloud breakup and convective weight.
// The third vector stores temperature (°C) and relative humidity (%) at 950 and 550 hPa.
// The fourth holds rain and snow rates (mm/h) and east/north vapour transport (kg/m/s).
// Each of the eight layers represents 100 hPa. For interpolation we store
// the fourth root of liquid-equivalent optical water path and weight layer fractions by that
// same root. This tapers the bank smoothly where it meets a dry cell,
// without changing the mass in the solver. Decode in air and generated_clouds.wgsl.
// The fifth vector holds the low/middle/high optical first moments of
// altitude, scaled like water path above, and stationary terrain height (km).
pub type Column = [f32; 20];

// Hypsometric thickness in km per kelvin of mean layer temperature.
static THICKNESS: std::sync::LazyLock<[f32; N]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|j| {
        let below = if j == 0 { 1013.25 } else { PRESSURE[j - 1] };
        (0.287 / GRAVITY) * (below / PRESSURE[j]).ln()
    })
});
pub type Field = Arc<Vec<Column>>;

fn column(cells: &[Cell], i: usize, r: Row) -> Column {
    let c = &cells[i];
    let [du, dv] = c.shear;
    let mut moment = 0.;
    let mut vapour = 0.;
    let mut vapour_moment = 0.;
    let mut deficit = 1.0_f32;
    let mut humidity = [0.; N];
    let mut water = 0.;
    let mut low = 0.;
    let mut high = 0.;
    let mut height_moment = [0.; 3];
    let terrain = elevation(i) * 0.001;
    let mut altitude = 0.;
    let mut below = c.layers[0].temperature;
    let thickness = &*THICKNESS;
    for (j, (layer, pressure)) in c.layers.iter().zip(PRESSURE).enumerate() {
        humidity[j] = layer.vapour / saturation(layer.temperature, pressure);
        deficit = deficit.min(1. - humidity[j]);
        // Integrate each velocity component before computing the magnitude.
        // The layer velocity is the mean plus LEVEL[j] times the shear.
        let moisture = layer.vapour * LAYER_MASS;
        vapour += moisture;
        vapour_moment += moisture * LEVEL[j];
        let mass = layer.optical_water() * 10000. / GRAVITY;
        altitude += thickness[j] * (273.15 + 0.5 * (below + layer.temperature));
        below = layer.temperature;
        // Pressure levels can intersect mountains. Keep their condensate
        // at ground level for display without changing optical depth.
        let band = if j < 2 {
            low += mass;
            0
        } else if j >= 5 {
            high += mass;
            2
        } else {
            1
        };
        height_moment[band] += mass * altitude.max(terrain);
        water += mass;
        moment += mass * LEVEL[j];
    }
    // A small clear-sky weight avoids an abrupt turn as the last drops evaporate.
    let level = moment / (water + 0.005);
    let root = water.sqrt().sqrt();
    let layer_weight = root / water.max(1e-12);
    // One kg/m² is one mm of water, including the melted equivalent of snow.
    let [rain, snow] = c.precipitation.map(|q| q * LAYER_MASS * (3600. / DT));
    let [bottom, middle] = [c.layers[0], c.layers[3]];
    let [w, e, n, s] = neighbours(i).map(|k| &cells[k]);
    let convergence = 0.5 * ((w.east - e.east) / r.dx + (s.north - n.north) / DY);
    let lapse = bottom.temperature - middle.temperature;
    let instability =
        ((lapse - 15.5) / 5. + 0.14 * r.tropical + convergence * 14000.).clamp(0., 1.);
    let front = (0.40 * r.storm + 0.62 * du.hypot(dv) / 24. + convergence * 10000.).clamp(0., 1.);
    [
        c.east + level * du,
        c.north + level * dv,
        c.height,
        root,
        low * layer_weight,
        high * layer_weight,
        (instability * 1.15 + 2.6 * deficit.max(0.) - 0.12 - 0.20 * front).clamp(0., 1.),
        (instability * 1.55 - front * 1.35).clamp(0., 1.),
        bottom.temperature,
        100. * humidity[0].clamp(0., 1.),
        c.layers[4].temperature,
        100. * humidity[4].clamp(0., 1.),
        rain,
        snow,
        c.east * vapour + du * vapour_moment,
        c.north * vapour + dv * vapour_moment,
        height_moment[0] * layer_weight,
        height_moment[1] * layer_weight,
        height_moment[2] * layer_weight,
        terrain,
    ]
}

// Keep recent outputs for instant reversal and full solver checkpoints for
// longer rewinds. Forward playback crosses checkpoints without reseeding.
#[derive(Default)]
pub struct Timeline {
    run: Option<Run>,
    checkpoints: VecDeque<(i64, Vec<Cell>)>,
    frames: VecDeque<(i64, Field)>,
}

impl Timeline {
    pub(super) fn poll_pair(&mut self, step: i64, mut budget: usize) -> Option<[Field; 2]> {
        Some([
            self.poll_field(step, &mut budget)?,
            self.poll_field(step + 1, &mut budget)?,
        ])
    }

    fn poll_field(&mut self, step: i64, budget: &mut usize) -> Option<Field> {
        if let Some((_, f)) = self.frames.iter().find(|(t, _)| *t == step) {
            return Some(f.clone());
        }
        if *budget == 0 {
            return None;
        }
        let current = self
            .run
            .as_ref()
            .filter(|r| r.ready_from <= step)
            .map(|r| r.step);
        let checkpoint = self
            .checkpoints
            .iter()
            .filter(|(t, _)| *t <= step)
            .max_by_key(|(t, _)| *t);
        let restore = current.is_none_or(|t| {
            t > step || step - t > MAX_REPLAY || checkpoint.is_some_and(|(k, _)| *k > t)
        });
        if restore {
            // Distant uncached dates need bounded spin-up under the forcing
            // for that date. Normal playback never enters this branch.
            self.run = Some(
                if let Some((t, cells)) = checkpoint.filter(|(t, _)| step - t <= MAX_REPLAY) {
                    Run {
                        cells: cells.clone(),
                        work: vec![Cell::default(); CELLS],
                        forcing: [forcing(*t), forcing(*t + FORCING_STEPS)],
                        step: *t,
                        ready_from: *t,
                    }
                } else {
                    // Include the preceding checkpoint for reverse playback.
                    let first =
                        (step + FORCING_STEPS).div_euclid(FORCING_STEPS * 2) * FORCING_STEPS * 2;
                    Run::new(first - FORCING_STEPS - WARMUP)
                },
            );
        }
        let run = self.run.as_mut().unwrap();
        while run.step < step {
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            run.advance();
            if run.step >= run.ready_from
                && run.step.rem_euclid(FORCING_STEPS) == 0
                && !self.checkpoints.iter().any(|(t, _)| *t == run.step)
            {
                if self.checkpoints.len() >= CHECKPOINTS {
                    self.checkpoints.pop_front();
                }
                self.checkpoints.push_back((run.step, run.cells.clone()));
            }
        }
        let rows = rows(step);
        let values = Arc::new(
            (0..CELLS)
                .map(|i| column(&run.cells, i, rows[i / WIDTH]))
                .collect::<Vec<_>>(),
        );
        if self.frames.len() >= FRAMES {
            self.frames.pop_front();
        }
        self.frames.push_back((step, values.clone()));
        Some(values)
    }
}

pub fn sample(field: &Field, x: f32, y: f32) -> [f32; 12] {
    let s = Stencil::at(x, y);
    std::array::from_fn(|j| s.sample(s.indices.map(|i| field[i][j])))
}

pub fn sample_height_moments(field: &Field, x: f32, y: f32) -> [f32; 3] {
    let s = Stencil::at(x, y);
    std::array::from_fn(|j| s.sample(s.indices.map(|i| field[i][16 + j])))
}

// Rain and snow are cell averages. A cubic B-spline gives a continuous
// gradient across cells and keeps each component within its local range.
// Keep the signed transport components separate until after interpolation.
pub fn sample_water(field: &Field, x: f32, y: f32) -> [f32; 4] {
    fn weights(t: f32) -> [f32; 4] {
        let u = 1. - t;
        [
            u.powi(3),
            4. - 6. * t * t + 3. * t.powi(3),
            4. - 6. * u * u + 3. * u.powi(3),
            t.powi(3),
        ]
        .map(|w| w / 6.)
    }

    let x0 = x.floor() as i32 - 1;
    let y0 = y.floor() as i32 - 1;
    let wx = weights(x - x.floor());
    let wy = weights(y - y.floor());
    let mut result = [0.; 4];
    for (j, v) in wy.into_iter().enumerate() {
        let row = (y0 + j as i32).clamp(0, HEIGHT as i32 - 1) as usize * WIDTH;
        for (i, u) in wx.into_iter().enumerate() {
            let col = (x0 + i as i32).rem_euclid(WIDTH as i32) as usize;
            let water = &field[row + col][12..16];
            for (value, sample) in result.iter_mut().zip(water) {
                *value += (u * v) * sample;
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saturation_and_phase_changes_conserve_water_and_latent_heat() {
        let q = saturation(20., 1000.);
        assert!((q - 0.0147).abs() < 0.0001);
        for (vapour, liquid) in [(q + 0.001, 0.), (q - 0.005, 0.0001)] {
            let mut l = Layer {
                temperature: 20.,
                vapour,
                liquid,
                ..Layer::default()
            };
            l.adjust(1000., 0.);
            assert!(
                l.vapour >= 0. && l.liquid >= 0. && l.ice >= 0. && l.rain >= 0. && l.snow >= 0.
            );
            assert!((l.liquid + l.vapour - vapour - liquid).abs() < 1e-8);
            assert!((l.temperature + 2490. * (l.vapour - vapour) - 20.).abs() < 1e-5);
            if vapour > q {
                assert!(l.temperature > 20. && l.liquid > 0.);
            } else {
                assert!(l.temperature < 20. && l.liquid == 0.);
            }
        }
    }

    #[test]
    fn water_reconstruction_is_smooth_across_grid_lines_and_the_dateline() {
        let mut cells = vec![Column::default(); CELLS];
        for row in cells.chunks_exact_mut(WIDTH) {
            row[0][12] = 1.;
            row[WIDTH - 1][13] = 1.;
            row[0][14] = -20.;
            row[WIDTH - 1][14] = 20.;
        }
        let field = Arc::new(cells);
        let sample = |x| sample_water(&field, x, 20.25);
        assert_eq!(sample(-0.5), sample(WIDTH as f32 - 0.5));
        assert!(sample(-0.5)[2].abs() < 1e-5);
        assert_eq!(sample(2.), [0.; 4]);
        let h = 0.001;
        let left = (sample(0.)[0] - sample(-h)[0]) / h;
        let right = (sample(h)[0] - sample(0.)[0]) / h;
        assert!((left - right).abs() < 0.01);
        // An isolated column's contribution stays nonnegative and sums
        // to one on a shifted grid, even when it straddles the dateline.
        for i in 0..32 {
            let offset = i as f32 / 32.;
            let mut total = [0.; 2];
            for j in -3..=1 {
                let v = sample(j as f32 + offset);
                for k in 0..2 {
                    assert!((0.0..=1.0).contains(&v[k]));
                    total[k] += v[k];
                }
            }
            assert!(total.iter().all(|v| (v - 1.).abs() < 1e-5));
        }
    }

    #[test]
    fn water_reconstruction_clamps_poles_and_preserves_a_linear_gradient() {
        let mut cells = vec![Column::default(); CELLS];
        for (i, cell) in cells.iter_mut().enumerate() {
            cell[12] = 2.;
            cell[15] = (i / WIDTH) as f32;
        }
        let field = Arc::new(cells);
        for y in [-0.5, 0., 4.25, 16.9, HEIGHT as f32 - 0.5] {
            let [rain, snow, _, north] = sample_water(&field, -0.75, y);
            assert!((rain - 2.).abs() < 1e-5 && snow == 0.);
            if (1.0..HEIGHT as f32 - 2.).contains(&y) {
                assert!((north - y).abs() < 1e-5);
            } else {
                assert!((north - y.clamp(0., HEIGHT as f32 - 1.)).abs() < 0.2);
            }
        }
    }

    #[test]
    fn cloud_heights_follow_pressure_temperature_and_terrain() {
        let mut cells = vec![Cell::default(); CELLS];
        let sea = RELIEF.iter().position(|&z| z == 0).unwrap();
        let peak = RELIEF.iter().enumerate().max_by_key(|(_, z)| *z).unwrap().0;
        let mut altitude = |i: usize, k: usize, temperature: f32, band: usize| {
            let c = &mut cells[i];
            c.layers.fill(Layer {
                temperature,
                ..Layer::default()
            });
            c.layers[k].liquid = 0.0001;
            let col = column(&cells, i, Row::new(i / WIDTH, 0.));
            col[16 + band] / col[3]
        };
        // Isothermal columns have a closed-form height at each pressure.
        for (k, band) in [(0, 0), (3, 1), (7, 2)] {
            let z = altitude(sea, k, 0., band);
            let expected = 0.287 * 273.15 / GRAVITY * (1013.25 / PRESSURE[k]).ln();
            assert!((z - expected).abs() < 1e-4);
            assert!(altitude(sea, k, 10., band) > z);
        }
        assert!((altitude(peak, 0, 0., 0) - elevation(peak) * 0.001).abs() < 1e-4);
    }

    #[test]
    fn surface_rates_and_vapour_transport_use_the_slab_mass() {
        let mut cells = vec![Cell::default(); CELLS];
        let r = Row::new(0, 0.);
        // 0.5 and 0.125 kg/m² fall out in one half-hour step.
        cells[0].precipitation = [0.5 / LAYER_MASS, 0.125 / LAYER_MASS];
        // Moisture in the lowest slab sees the mean wind minus half the shear.
        cells[0].layers[0].vapour = 0.001;
        cells[0].shear = [12., -8.];
        let air = column(&cells, 0, r);
        assert!((air[12] - 1.).abs() < 1e-6);
        assert!((air[13] - 0.25).abs() < 1e-6);
        assert!((air[14] + 6. * 10. / GRAVITY).abs() < 1e-5);
        assert!((air[15] - 4. * 10. / GRAVITY).abs() < 1e-5);
        // Equal moist layers flowing in opposite directions cancel.
        cells[0].layers[N - 1].vapour = 0.001;
        assert_eq!(&column(&cells, 0, r)[14..16], &[0., 0.]);
    }

    #[test]
    fn solar_heating_follows_utc_longitude_and_season() {
        let equator = Row::new(HEIGHT / 2, 0.);
        let north = Row::new(HEIGHT / 8, 1.);
        let noon = hour_angles(24);
        let midnight = hour_angles(0);
        let equinox = (0., 1.);
        assert!(daylight(equator, equinox, noon[WIDTH / 2]) > 0.99);
        assert_eq!(daylight(equator, equinox, midnight[WIDTH / 2]), 0.);
        assert!(daylight(equator, equinox, midnight[0]) > 0.99);
        assert!(
            daylight(north, 0.4091_f32.sin_cos(), noon[WIDTH / 2])
                > daylight(north, (-0.4091_f32).sin_cos(), noon[WIDTH / 2])
        );
    }

    #[test]
    fn flow_reverses_lift_at_the_andes() {
        let y = (110.0 / 180. * HEIGHT as f32) as usize;
        let x = (110.0 / 360. * WIDTH as f32) as usize;
        let i = y * WIDTH + x;
        let r = Row::new(y, 0.);
        assert!(elevation(i + 1) > elevation(i - 1) + 1000.);
        let rise = slope_wind(i, r, 8., 0.);
        assert!(rise > 0.);
        assert_eq!(slope_wind(i, r, -8., 0.), -rise);
        assert_eq!(slope_wind(i, r, 0., 0.), 0.);
    }

    #[test]
    fn temperature_contrast_develops_shear_without_a_prescribed_storm() {
        let mut run = Run::new(0);
        let i = CELLS / 4 + WIDTH / 2;
        for f in &mut run.forcing {
            f.fill(Forcing::default());
        }
        let mut state = run.cells[i];
        state.shear = [0.; 2];
        state.east = 0.;
        state.north = 0.;
        run.cells.fill(state);
        for layer in &mut run.cells[i + 1].layers {
            layer.temperature += 4.;
        }
        run.advance();
        assert!(run.cells[i].shear[0] < -1.);
        assert!(run.cells[i].shear[1] > 0.);
    }

    #[test]
    fn integration_stays_bounded_and_changes_the_wind() {
        let mut run = Run::new(0);
        let before = run.cells.clone();
        for _ in 0..32 {
            run.advance();
            for c in &run.cells {
                assert!(c.east.hypot(c.north) < 100.);
                assert!(c.precipitation.iter().all(|q| q.is_finite() && *q >= 0.));
                assert!(c.layers.iter().all(|l| l.vapour >= 0.
                    && l.liquid >= 0.
                    && l.ice >= 0.
                    && l.rain >= 0.
                    && l.snow >= 0.
                    && (-110.0..60.0).contains(&l.temperature)));
            }
        }
        assert!(run.cells.iter().any(|c| c.precipitation[0] > 0.));
        assert!(run.cells.iter().any(|c| c.precipitation[1] > 0.));
        let changed = before
            .iter()
            .zip(&run.cells)
            .filter(|(a, b)| (a.north - b.north).abs() > 1.)
            .count();
        assert!(changed > CELLS / 10);
    }

    #[test]
    fn replay_from_checkpoint_after_frame_eviction_is_exact() {
        let mut clock = Timeline::default();
        assert!(clock.poll_pair(15, 1).is_none());
        let before = clock.poll_pair(15, usize::MAX).unwrap();
        let after = clock.poll_pair(16, usize::MAX).unwrap();
        assert!(Arc::ptr_eq(&before[1], &after[0]));
        // Cross the old 8-hour boundary by integrating the same state.
        let mut run = clock.run.take().unwrap();
        assert_eq!(run.step, 17);
        run.advance();
        let expected = column(&run.cells, WIDTH * 20, rows(18)[20]);
        clock.frames.clear();
        let replay = clock.poll_pair(15, usize::MAX).unwrap();
        assert!(before == replay);
        assert_eq!(
            clock.poll_pair(17, usize::MAX).unwrap()[1][WIDTH * 20],
            expected
        );
    }

    #[test]
    fn cloud_transport_uses_the_wind_at_the_wet_level() {
        let mut cells = vec![Cell::default(); CELLS];
        let i = CELLS / 4 + WIDTH / 2;
        let r = rows(0)[i / WIDTH];
        cells[i - WIDTH].layers[1].temperature = -5.;
        cells[i + WIDTH].layers[1].temperature = 5.;
        cells[i].shear = initial_shear(&cells, i, r);
        cells[i].layers[0].liquid = 0.0001;
        let low = column(&cells, i, r);
        cells[i].layers.swap(0, N - 1);
        let high = column(&cells, i, r);
        assert!(low[0] < 0. && high[0] > 0.);
        assert_eq!(low[3], high[3]);
    }

    #[test]
    fn condensation_changes_pressure_and_horizontal_motion() {
        let mut dry = Run::new(0);
        let mut wet = Run::new(0);
        let i = CELLS / 4 + WIDTH / 2;
        let layer = &mut wet.cells[i].layers[0];
        layer.vapour = 1.2 * saturation(layer.temperature, PRESSURE[0]);
        dry.cells[i].layers[0].vapour = 0.;
        dry.advance();
        wet.advance();
        assert!(wet.cells[i].height > dry.cells[i].height);
        assert_ne!(wet.cells[i + 1].east, dry.cells[i + 1].east);
    }

    #[test]
    fn rotating_pressure_gradient_drives_the_flow() {
        // Isolate the impulse from an eastward increase in pressure.
        // The large-scale forcing and relaxation towards the jet can also
        // change both components even when the initial wind is zero.
        let indices = [HEIGHT / 4, HEIGHT * 3 / 4].map(|row| row * WIDTH + WIDTH / 2);
        let advance = |height| {
            let mut run = Run::new(0);
            for c in &mut run.cells {
                c.height = 0.;
                c.east = 0.;
                c.north = 0.;
            }
            for i in indices {
                run.cells[i + 1].height = height;
            }
            run.advance();
            indices.map(|i| run.cells[i])
        };
        let control = advance(0.);
        let perturbed = advance(20.);
        for (i, hemisphere) in [(0, 1.), (1, -1.)] {
            let west = control[i].east - perturbed[i].east;
            let north = perturbed[i].north - control[i].north;
            assert!(west > 0. && north * hemisphere > 0.);
            let angle = rows(0)[indices[i] / WIDTH].coriolis * DT;
            assert!((north.atan2(west) - angle).abs() < 1e-4);
        }
    }
}
