//! Forced shallow-water perturbations about a balanced zonal flow. One horizontal
//! velocity transports three moist layers. All quantities are SI except pressure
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
const WINDOW: i64 = 16;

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
    fn adjust(&mut self, pressure: f32) {
        // Linearize saturation about T to include the warming from condensation.
        // Transfer between phases before removing precipitating water.
        let q = saturation(self.temperature, pressure);
        let slope = q * 17.67 * 243.5 / (self.temperature + 243.5).powi(2);
        let transfer = ((self.vapour - q) / (1. + 2490. * slope)).max(-self.liquid);
        self.vapour -= transfer;
        self.liquid += transfer;
        self.temperature += 2490. * transfer;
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
        0.86 + 0.10 * self.tropical + 0.09 * self.storm
            - land * (0.26 - 0.25 * self.tropical - 0.20 * self.storm)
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
    fn advect(&self, field: &[Cell]) -> Cell {
        let cells = self.indices.map(|i| &field[i]);
        Cell {
            east: self.sample(cells.map(|c| c.east)),
            north: self.sample(cells.map(|c| c.north)),
            height: self.sample(cells.map(|c| c.height)),
            layers: std::array::from_fn(|k| Layer {
                temperature: self.sample(cells.map(|c| c.layers[k].temperature)),
                vapour: self.sample(cells.map(|c| c.layers[k].vapour)),
                liquid: self.sample(cells.map(|c| c.layers[k].liquid)),
            }),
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

struct Run {
    epoch: i64,
    rows: [Row; HEIGHT],
    cells: Vec<Cell>,
    work: Vec<Cell>,
    step: i64,
}

impl Run {
    fn new(epoch: i64) -> Self {
        let days = epoch as f64 * STEP / 86400.;
        let season = ((days - 79.) * std::f64::consts::TAU / 365.2425).sin() as f32;
        let rows: [Row; HEIGHT] = std::array::from_fn(|y| Row::new(y, season));
        let mut cells = vec![Cell::default(); CELLS];
        let seed = (epoch as u32).wrapping_mul(0x9e3779b9);
        let offset = Vector3::new(
            (seed & 1023) as f32,
            ((seed >> 10) & 1023) as f32,
            (seed >> 20) as f32,
        );
        for (i, c) in cells.iter_mut().enumerate() {
            let r = rows[i / WIDTH];
            let lon = TAU * ((i % WIDTH) as f32 + 0.5) / WIDTH as f32 - PI;
            let (s, k) = lon.sin_cos();
            let p = Vector3::new(r.cos * k, r.sin, r.cos * s);
            let broad = noise(p * 5.4 + offset);
            let front = noise(p * 12.7 - offset);
            c.height = (68. * broad + 26. * front) * r.cos.sqrt();
            c.layers = std::array::from_fn(|j| {
                let temperature = r.temperature - [0., 16., 36.][j] + 2.5 * front;
                let local = noise(p * 9. + offset + Vector3::repeat(17. * j as f32));
                let rh = r.humidity(LAND[i] as f32 / 255.) - [0., 0.09, 0.13][j] - 0.25 * broad
                    + 0.19 * front
                    + 0.30 * local;
                let mut layer = Layer {
                    temperature,
                    vapour: rh.clamp(0.15, 1.06) * saturation(temperature, PRESSURE[j]),
                    liquid: 0.,
                };
                layer.adjust(PRESSURE[j]);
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
            epoch,
            rows,
            cells,
            work: vec![Cell::default(); CELLS],
            step: epoch,
        }
    }

    fn advance(&mut self) {
        // Semi-Lagrangian transport. Update thickness from horizontal convergence
        // before taking its pressure gradient (forward-backward gravity wave step).
        for (i, dst) in self.work.iter_mut().enumerate() {
            let r = self.rows[i / WIDTH];
            let src = &self.cells[i];
            let [w, e, n, s] = neighbours(i).map(|k| &self.cells[k]);
            let convergence = 0.5 * ((w.east - e.east) / r.dx + (s.north - n.north) / DY);
            let stencil = Stencil::at(
                (i % WIDTH) as f32 - DT * src.east / r.dx,
                (i / WIDTH) as f32 + DT * src.north / DY,
            );
            *dst = stencil.advect(&self.cells);
            dst.height = (dst.height + DT * DEPTH * convergence) * 0.986;
            let land = LAND[i] as f32 / 255.;
            let local_time = TAU * ((i % WIDTH) as f32 + 0.5) / WIDTH as f32
                + TAU * self.step.rem_euclid(48) as f32 / 48.;
            let heating = (local_time - 0.65).cos() * land * r.cos;
            let lift = (DT * convergence).clamp(-0.06, 0.06);
            for (j, layer) in dst.layers.iter_mut().enumerate() {
                let t = r.temperature - [0., 16., 36.][j] + heating * [6., 2., 0.][j];
                // Relax towards the seasonal profile. Convergence lifts and cools
                // the column. The bottom layer exchanges moisture with the surface.
                layer.temperature += (t - layer.temperature) * 0.055 - lift * [10., 22., 28.][j];
                let target = saturation(t, PRESSURE[j]) * (r.humidity(land) - [0., 0.09, 0.13][j]);
                layer.vapour += (target - layer.vapour) * [0.060, 0.018, 0.012][j];
                layer.adjust(PRESSURE[j]);
                layer.liquid -= 0.35 * (layer.liquid - 0.00002).max(0.);
            }
        }
        for (i, dst) in self.cells.iter_mut().enumerate() {
            let r = self.rows[i / WIDTH];
            let [w, e, n, s] = neighbours(i).map(|k| self.work[k].height);
            let c = self.work[i];
            let u = c.east - r.jet - DT * GRAVITY * 0.5 * (e - w) / r.dx;
            let v = c.north - DT * GRAVITY * 0.5 * (n - s) / DY;
            let (sin, cos) = (r.coriolis * DT).sin_cos();
            let drag = 0.986 - 0.016 * LAND[i] as f32 / 255.;
            *dst = c;
            dst.east = r.jet + drag * (u * cos + v * sin);
            dst.north = drag * (v * cos - u * sin);
        }
        self.step += 1;
    }
}

// East and north velocity (m/s), saturation deficit (fraction), and
// vertically integrated condensate (kg/m²). Each slab represents 100 hPa.
pub type Field = Arc<Vec<[f32; 4]>>;

fn column(c: &Cell) -> [f32; 4] {
    let mut deficit = 1.0_f32;
    let mut water = 0.;
    for (layer, pressure) in c.layers.iter().zip(PRESSURE) {
        deficit = deficit.min(1. - layer.vapour / saturation(layer.temperature, pressure));
        water += layer.liquid * 10000. / GRAVITY;
    }
    [c.east, c.north, deficit.max(0.), water]
}

#[derive(Default)]
pub struct Timeline {
    runs: Vec<Run>,
    frames: VecDeque<(i64, Field)>,
}

impl Timeline {
    pub(super) fn field(&mut self, step: i64) -> Field {
        if let Some((_, f)) = self.frames.iter().find(|(t, _)| *t == step) {
            return f.clone();
        }
        // Two overlapping, independently seeded integrations bound work on seeks.
        // Fade in the younger run with zero slope at each eight-hour boundary.
        let epoch = step.div_euclid(WINDOW) * WINDOW;
        self.runs
            .retain(|r| (r.epoch == epoch || r.epoch == epoch - WINDOW) && r.step <= step);
        for start in [epoch - WINDOW, epoch] {
            if !self.runs.iter().any(|r| r.epoch == start) {
                self.runs.push(Run::new(start));
            }
        }
        self.runs.sort_by_key(|r| r.epoch);
        for run in &mut self.runs {
            while run.step < step {
                run.advance();
            }
        }
        let t = (step - epoch) as f32 / WINDOW as f32;
        let blend = t * t * (3. - 2. * t);
        let values: Field = Arc::new(
            self.runs[0]
                .cells
                .iter()
                .zip(&self.runs[1].cells)
                .map(|(a, b)| {
                    let (a, b) = (column(a), column(b));
                    std::array::from_fn(|j| mix(a[j], b[j], blend))
                })
                .collect(),
        );
        if self.frames.len() >= 36 {
            self.frames.pop_front();
        }
        self.frames.push_back((step, values.clone()));
        values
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
            l.adjust(1000.);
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
        for _ in 0..2 * WINDOW {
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
