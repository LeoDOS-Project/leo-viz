//! Forced shallow-water perturbations about a balanced zonal flow. Three moist layers
//! are transported with height-dependent shear. All quantities are SI except pressure
//! (hPa) and temperature (C). This is a synthetic atmosphere, not a forecast.

use super::generated::noise;
use nalgebra::Vector3;
use std::{
    collections::VecDeque,
    f32::consts::{PI, TAU},
    sync::Arc,
};

pub const WIDTH: usize = 192;
pub const HEIGHT: usize = WIDTH / 2;
pub const CELLS: usize = WIDTH * HEIGHT;
pub const STEP: f64 = 1800.;
pub const RADIUS: f32 = 6_371_000.;
const DT: f32 = STEP as f32;
const DY: f32 = PI * RADIUS / HEIGHT as f32;
const GRAVITY: f32 = 9.81;
const DEPTH: f32 = 80.; // equivalent depth of the wave mode
const PRESSURE: [f32; 3] = [880., 650., 420.];
const LAND: &[u8; CELLS] = include_bytes!("land.bin"); // scripts/weather-land.py
const FORCING_STEPS: i64 = 12;
const WARMUP: i64 = 96; // two days of forcing before publishing a cold start
const MAX_REPLAY: i64 = 144; // three days, including warm-up
const CHECKPOINTS: usize = 16;
const FRAMES: usize = 48;

#[derive(Clone, Copy, Default)]
struct Layer {
    temperature: f32,
    vapour: f32,
    liquid: f32,
}

fn saturation(t: f32, pressure: f32) -> f32 {
    // Tetens saturation pressure over water and saturation specific humidity.
    let e = 6.112 * (17.67 * t / (t + 243.5)).exp();
    0.622 * e / (pressure - 0.378 * e)
}

impl Layer {
    fn adjust(&mut self, pressure: f32, spread: f32) -> f32 {
        // Linearize saturation including latent warming. Integrate the positive
        // excess of total water over a uniform range of subcell humidities.
        // Partial cloud can exist before the cell mean reaches saturation.
        let q = saturation(self.temperature, pressure);
        let slope =
            q * 17.67 * 243.5 / (self.temperature + 243.5).powi(2) * (1. + 0.378 / 0.622 * q);
        let response = 1. / (1. + 2490. * slope);
        let excess = self.liquid + (self.vapour - q) * response;
        let width = spread * q * response;
        let liquid = if excess >= width {
            excess
        } else if excess <= -width {
            0.
        } else {
            (excess + width).powi(2) / (4. * width)
        };
        let transfer = (liquid - self.liquid).min(self.vapour);
        self.vapour -= transfer;
        self.liquid += transfer;
        let warming = 2490. * transfer;
        self.temperature += warming;
        warming
    }
}

#[derive(Clone, Copy, Default)]
struct Cell {
    east: f32,
    north: f32,
    height: f32,
    layers: [Layer; 3],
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
        let tropical = (-((lat - 0.16 * season) / 0.24).powi(2)).exp();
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
        // Moist convergence belt, relatively dry subtropics and maritime storm tracks.
        0.87 + 0.10 * self.tropical + 0.09 * self.storm
            - land * (0.235 - 0.22 * self.tropical - 0.20 * self.storm)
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

// The large-scale pressure and moisture forcing drifts continuously in
// geographic space and time. Only the forcing is sampled at sparse knots.
// All prognostic variables carry forward across every knot.
#[derive(Clone, Copy)]
struct Forcing {
    height: f32,
    humidity: f32,
}

fn forcing(step: i64) -> Vec<Forcing> {
    let days = step as f64 * STEP / 86400.;
    let phase = |rate: f64| (days * rate).rem_euclid(std::f64::consts::TAU) as f32;
    let offset = Vector3::new(
        phase(0.053).sin() * 6.,
        phase(0.039).cos() * 7.,
        phase(0.071).cos() * 4.,
    );
    let midlatitude_drift = phase(0.19);
    let tropical_drift = phase(-0.085);
    let mut field = Vec::with_capacity(CELLS);
    for y in 0..HEIGHT {
        let r = Row::new(y, 0.);
        for x in 0..WIDTH {
            let lon = TAU * (x as f32 + 0.5) / WIDTH as f32 - PI;
            let at = |angle: f32| {
                let (s, k) = (lon - angle).sin_cos();
                Vector3::new(r.cos * k, r.sin, r.cos * s)
            };
            let p = at(midlatitude_drift);
            let equator = at(tropical_drift);
            let wave = |scale: f32, shift: Vector3<f32>| {
                let west = (1. - r.sin.abs() * 2.).clamp(0., 1.);
                let a = noise(p * scale + shift);
                if west == 0. {
                    return a;
                }
                let b = noise(equator * scale + shift);
                mix(a, b, west) / ((1. - west).powi(2) + west * west).sqrt()
            };
            let broad = wave(5.4, offset);
            let front = wave(12.7, -offset);
            field.push(Forcing {
                height: (95. * broad + 38. * front) * r.cos.sqrt(),
                humidity: -0.22 * broad + 0.20 * front,
            });
        }
    }
    field
}

// Regularized thermal wind between the lower and upper levels. Use the
// horizontal gradient of the middle layer and limit unresolved fronts.
fn shear(cells: &[Cell], i: usize, r: Row) -> [f32; 2] {
    let [w, e, n, s] = neighbours(i).map(|k| cells[k].layers[1].temperature);
    let factor = 0.5 * 287. * (880.0_f32 / 420.).ln() * r.coriolis
        / (r.coriolis.powi(2) + 0.00005_f32.powi(2));
    [
        (-factor * (n - s) / DY).clamp(-18., 18.),
        (factor * (e - w) / r.dx).clamp(-18., 18.),
    ]
}

const LEVEL: [f32; 3] = [-0.5, 0., 0.5];
const SPREAD: [f32; 3] = [0.235, 0.205, 0.175];

struct Run {
    cells: Vec<Cell>,
    work: Vec<Cell>,
    forcing: [Vec<Forcing>; 2],
    step: i64,
    ready_from: i64,
}

fn rows(step: i64) -> [Row; HEIGHT] {
    let days = step as f64 * STEP / 86400.;
    let season = ((days - 79.) * std::f64::consts::TAU / 365.2425).sin() as f32;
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
            c.layers = std::array::from_fn(|j| {
                let temperature = r.temperature - [0., 16., 36.][j];
                let rh = r.humidity(LAND[i] as f32 / 255.) - [0., 0.09, 0.13][j] + f.humidity;
                let mut layer = Layer {
                    temperature,
                    vapour: rh.clamp(0.15, 1.06) * saturation(temperature, PRESSURE[j]),
                    liquid: 0.,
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
        let phase = self.step.rem_euclid(FORCING_STEPS) as f32 / FORCING_STEPS as f32;
        // Semi-Lagrangian transport. Update thickness from horizontal convergence
        // before taking its pressure gradient (forward-backward gravity wave step).
        for (i, dst) in self.work.iter_mut().enumerate() {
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
            let [du, dv] = shear(&self.cells, i, r);
            let (a, b) = (self.forcing[0][i], self.forcing[1][i]);
            let pressure = mix(a.height, b.height, phase);
            let humidity = mix(a.humidity, b.humidity, phase);
            dst.height = height + DT * DEPTH * convergence + 0.065 * (pressure - height);
            let land = LAND[i] as f32 / 255.;
            let local_time = TAU * ((i % WIDTH) as f32 + 0.5) / WIDTH as f32
                + TAU * self.step.rem_euclid(48) as f32 / 48.;
            let heating = (local_time - 0.65).cos() * land * r.cos;
            let lift = (DT * convergence).clamp(-0.06, 0.06);
            let mut warming = 0.;
            for (j, layer) in dst.layers.iter_mut().enumerate() {
                let offset = LEVEL[j];
                *layer = departure(src.east + du * offset, src.north + dv * offset)
                    .layer(&self.cells, j);
                let t = r.temperature - [0., 16., 36.][j] + heating * [6., 2., 0.][j];
                // Relax towards the seasonal profile. Convergence lifts and cools
                // the column. The bottom layer exchanges moisture with the surface.
                layer.temperature += (t - layer.temperature) * 0.075 - lift * [10., 22., 28.][j];
                let rh = r.humidity(land) - [0., 0.09, 0.13][j] + humidity;
                let target = saturation(t, PRESSURE[j]) * rh.clamp(0.15, 1.08);
                layer.vapour += (target - layer.vapour) * [0.100, 0.080, 0.065][j];
                warming += layer.adjust(PRESSURE[j], SPREAD[j]);
                layer.liquid -= 0.35 * (layer.liquid - 0.00002).max(0.);
            }
            // Hypsometric thickness response to latent heating in three 100 hPa slabs.
            dst.height += (287. / GRAVITY) * (880.0_f32 / 420.).ln() * warming / 3.;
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

// East and north velocity (m/s), saturation deficit (fraction), and
// vertically integrated condensate (kg/m²). Each slab represents 100 hPa.
pub type Field = Arc<Vec<[f32; 4]>>;

fn column(cells: &[Cell], i: usize, r: Row) -> [f32; 4] {
    let c = &cells[i];
    let [du, dv] = shear(cells, i, r);
    let mut moment = 0.;
    let mut deficit = 1.0_f32;
    let mut water = 0.;
    for (j, (layer, pressure)) in c.layers.iter().zip(PRESSURE).enumerate() {
        deficit = deficit.min(1. - layer.vapour / saturation(layer.temperature, pressure));
        let mass = layer.liquid * 10000. / GRAVITY;
        water += mass;
        moment += mass * LEVEL[j];
    }
    // A small clear-sky weight avoids an abrupt turn as the last drops evaporate.
    let level = moment / (water + 0.005);
    [
        c.east + level * du,
        c.north + level * dv,
        deficit.max(0.),
        water,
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

pub fn sample(field: &Field, x: f32, y: f32) -> [f32; 4] {
    let s = Stencil::at(x, y);
    std::array::from_fn(|j| s.sample(s.indices.map(|i| field[i][j])))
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
            };
            l.adjust(1000., 0.);
            assert!(l.vapour >= 0. && l.liquid >= 0.);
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
    fn integration_stays_bounded_and_changes_the_wind() {
        let mut run = Run::new(0);
        let before = run.cells.clone();
        for _ in 0..32 {
            run.advance();
            for c in &run.cells {
                assert!(c.east.hypot(c.north) < 100.);
                assert!(c.layers.iter().all(|l| l.vapour >= 0.
                    && l.liquid >= 0.
                    && (-110.0..60.0).contains(&l.temperature)));
            }
        }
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
        cells[i].layers[0].liquid = 0.0001;
        let low = column(&cells, i, r);
        cells[i].layers.swap(0, 2);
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
        let mut run = Run::new(0);
        let i = CELLS / 4 + WIDTH / 2;
        for c in &mut run.cells {
            c.height = 0.;
            c.east = 0.;
            c.north = 0.;
        }
        run.cells[i + 1].height = 20.;
        run.advance();
        assert!(run.cells[i].east < 0.);
        assert!(run.cells[i].north > 0.);
        // At latitude 45, low pressure to the west accelerates the air
        // westward and the Coriolis term turns it northward.
    }
}
