//! Illustrative tracers follow the column transport velocity.

use super::generated::Scenario;
use crate::{globe_overlay, map_places::Scene};
use eframe::egui::{self, Color32, Mesh, Pos2, Shape};
use egui_plot::{PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform};
use nalgebra::Vector3;
use std::ops::RangeInclusive;

const MAX_TRACERS: usize = 8_500;
const CALM_MPS: f64 = 0.1;
const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;
const SEGMENTS: usize = 3;
const STREAK_LENGTH: f32 = 9.0; // logical screen points
const STREAK_ALPHA: [u8; SEGMENTS + 1] = [8, 60, 115, 193];
const TRACER_RADIANS_PER_SECOND: f64 = 0.079;
const REFERENCE_WIND_MPS: f64 = 6.6; // Approximate median cloud transport speed.

fn tracer_speed_scale(speed_mps: f64) -> f64 {
    // Keep weak winds visible while preserving speed differences in storms.
    (speed_mps / REFERENCE_WIND_MPS).sqrt()
}

#[derive(Clone, Default)]
struct Tracers {
    points: Vec<Vector3<f64>>,
    last_frame: Option<f64>,
    distance_since_balance: f64,
    cursor: usize,
    generation: usize,
    next_seed: usize,
}

impl Tracers {
    fn travel(&mut self, time: f64, playing: bool) -> f64 {
        let previous = self.last_frame.replace(time).unwrap_or(time);
        if playing {
            TRACER_RADIANS_PER_SECOND * (time - previous).clamp(0.0, 0.1)
        } else {
            0.0
        }
    }

    // Only recycle excess particles. A staggered budget avoids a periodic
    // restart of the entire overlay, and leaves the brightness of trails alone.
    fn redistribute(&mut self, count: usize, travel: f64) {
        const ROWS: usize = 30;
        const COLS: usize = 60;
        const BINS: usize = ROWS * COLS;
        if travel == 0.0 {
            return;
        }
        self.distance_since_balance += travel;
        if self.distance_since_balance < 0.006 {
            return;
        }
        let budget = (count as f64 * self.distance_since_balance * 1.5).ceil() as usize;
        self.distance_since_balance = 0.;
        let bin = |p: &Vector3<f64>| {
            let x = (0.5 + (-p.z).atan2(p.x) / std::f64::consts::TAU) * COLS as f64;
            let y = (0.5 + 0.5 * p.y) * ROWS as f64;
            (y as usize).min(ROWS - 1) * COLS + x as usize % COLS
        };
        let mut occupancy = [0usize; BINS];
        for p in &self.points[..count] {
            occupancy[bin(p)] += 1;
        }
        let mean = count / BINS;
        // Visit empty bins first. The coprime stride distributes replacements
        // across the sphere, even when the frame budget is small.
        let counts = occupancy;
        let candidates = (0..BINS).map(|i| (self.generation + 701 * i) % BINS);
        let empty = candidates.clone().filter(|&i| counts[i] == 0);
        let sparse = candidates.filter(|&i| counts[i] > 0 && counts[i] < mean.saturating_sub(1));
        let mut targets = empty.chain(sparse);
        let mut moved = 0;
        for _ in 0..count {
            self.cursor = (self.cursor + 1) % count;
            let p = &mut self.points[self.cursor];
            let src = bin(p);
            if occupancy[src] <= mean + 2 {
                continue;
            }
            let Some(dest) = targets.next() else {
                break;
            };
            occupancy[src] -= 1;
            let seed = (self.generation + moved) as f64;
            let x = (dest % COLS) as f64 + (0.5 + seed * 0.754877666).fract();
            let y = (dest / COLS) as f64 + (0.5 + seed * 0.569840291).fract();
            let (s, c) = ((x / COLS as f64 - 0.5) * std::f64::consts::TAU).sin_cos();
            let h = 2. * y / ROWS as f64 - 1.;
            let r = (1. - h * h).sqrt();
            *p = Vector3::new(r * c, h, -r * s);
            moved += 1;
            if moved >= budget {
                break;
            }
        }
        self.generation = (self.generation + moved + 1) % 1_000_003;
    }

    fn populate(&mut self, count: usize) {
        for index in self.points.len()..count {
            // Every prefix covers the sphere, so resizing the view adds
            // tracers without moving the existing ones.
            self.points.push(seed_point(index));
        }
    }
}

fn seed_point(index: usize) -> Vector3<f64> {
    let area = (0.5 + index as f64 * 0.754_877_666_246_692_7).fract();
    let y = 2.0 * area - 1.0;
    let c = (1.0 - y * y).sqrt();
    let (sl, cl) = (index as f64 * GOLDEN_ANGLE).sin_cos();
    Vector3::new(c * cl, y, -c * sl)
}

// Converging winds can trap several streaks at a single calm point.
// Reuse those slots elsewhere without adding tracers or moving paused ones.
fn recycle_calm(point: &mut Vector3<f64>, speed: f64, travel: f64, next_seed: &mut usize) -> bool {
    if speed >= CALM_MPS {
        return false;
    }
    if travel > 0.0 {
        *point = seed_point(MAX_TRACERS + *next_seed);
        *next_seed = (*next_seed + 1) % 1_000_003;
    }
    true
}

fn wind_tangent(point: Vector3<f64>, scenario: &Scenario) -> Vector3<f64> {
    let lon = (-point.z).atan2(point.x);
    let lat = point.y.atan2(point.x.hypot(point.z));
    let [u, v] = scenario.wind(lon as f32, lat as f32);
    let [east, north] = [f64::from(u), f64::from(v)];
    let (sl, cl) = lon.sin_cos();
    east * Vector3::new(-sl, 0.0, -cl)
        + north * Vector3::new(-point.y * cl, lat.cos(), point.y * sl)
}

fn along_surface(point: Vector3<f64>, direction: Vector3<f64>, angle: f64) -> Vector3<f64> {
    let (s, c) = angle.sin_cos();
    c * point + s * direction
}

fn add_streak_segment(mesh: &mut Mesh, a: Pos2, b: Pos2, half_width: f32, colors: [Color32; 2]) {
    let d = b - a;
    if d.length_sq() < 0.025 {
        return;
    }
    // Two transparent rails give each streak a soft edge without adding a
    // separate stroked shape (or dark halo) for every segment.
    let offset = egui::vec2(-d.y, d.x).normalized() * half_width;
    let first = mesh.vertices.len() as u32;
    for (point, color) in [(a, colors[0]), (b, colors[1])] {
        mesh.colored_vertex(point + offset, Color32::TRANSPARENT);
        mesh.colored_vertex(point, color);
        mesh.colored_vertex(point - offset, Color32::TRANSPARENT);
    }
    mesh.add_triangle(first, first + 1, first + 3);
    mesh.add_triangle(first + 3, first + 1, first + 4);
    mesh.add_triangle(first + 1, first + 2, first + 4);
    mesh.add_triangle(first + 4, first + 2, first + 5);
}

#[derive(Clone)]
pub(crate) struct Clock {
    pub scenario: Scenario,
    pub playing: bool,
}

pub(crate) struct Overlay {
    scene: Scene,
    clock: Clock,
    base: PlotItemBase,
}

impl Overlay {
    pub(crate) fn new(scene: Scene, clock: Clock) -> Self {
        Self {
            scene,
            clock,
            base: PlotItemBase::new("wind".into()),
        }
    }
}

impl PlotItem for Overlay {
    fn shapes(&self, ui: &egui::Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let clip = transform.frame().intersect(ui.clip_rect());
        if !clip.is_positive() {
            return;
        }
        let tracer_id = ui.id().with("wind-tracers");
        let mut tracers = ui
            .ctx()
            .data_mut(|data| data.remove_temp::<Tracers>(tracer_id))
            .unwrap_or_default();
        let travel = tracers.travel(ui.input(|input| input.time), self.clock.playing);
        let screen = |x, y| transform.position_from_point(&PlotPoint::new(x, y));
        let pixels_per_unit = transform.dpos_dvalue_x().abs();
        let travel_scale = match &self.scene {
            Scene::Globe { radius, .. } => 400.0 / (pixels_per_unit * radius),
            Scene::Map(kind) => {
                let (west, east) = kind.instance().x_range();
                2400.0 / (pixels_per_unit * (east - west))
            }
        }
        .min(1.4);
        // Zoom changes the size of the existing streaks, never their population.
        let frame = transform.frame();
        let (world_width, world_height) = match &self.scene {
            Scene::Globe { radius, .. } => (2.0 * radius, 2.0 * radius),
            Scene::Map(kind) => {
                let (west, east) = kind.instance().x_range();
                let (south, north) = kind.instance().y_range();
                (east - west, north - south)
            }
        };
        let zoom = (pixels_per_unit * world_width / f64::from(frame.width()))
            .max(transform.dpos_dvalue_y().abs() * world_height / f64::from(frame.height()));
        let scale = zoom.sqrt().clamp(1.0, 5.0) as f32;
        let length = STREAK_LENGTH * scale;
        let half_width = 0.95 * scale.sqrt();
        let count = ((frame.area() / 105.0) as usize).clamp(4_200, MAX_TRACERS);
        tracers.populate(count);
        tracers.redistribute(count, travel * travel_scale);
        let mut mesh = Mesh::default();
        let colors =
            STREAK_ALPHA.map(|alpha| Color32::from_rgba_unmultiplied(161, 231, 211, alpha));
        for point in &mut tracers.points[..count] {
            let tangent = wind_tangent(*point, &self.clock.scenario);
            let speed = tangent.norm();
            if recycle_calm(point, speed, travel, &mut tracers.next_seed) {
                continue;
            }
            let direction = tangent / speed;
            let motion_scale = if matches!(&self.scene, Scene::Map(_)) {
                // Longitude stretches out near the poles in rectangular maps.
                travel_scale * (point.x.hypot(point.z) / 0.24).min(1.0)
            } else {
                travel_scale
            };
            let angle = travel * motion_scale * tracer_speed_scale(speed);
            let current = along_surface(*point, direction, angle);
            let tangent = direction * angle.cos() - *point * angle.sin();
            *point = current;
            // Project the heading separately to avoid foreshortening near the limb.
            let (head, dx, dy) = match &self.scene {
                Scene::Globe {
                    rotation,
                    radius,
                    polar_scale,
                } => {
                    let project =
                        |p| globe_overlay::project_surface(p, rotation, *radius, *polar_scale);
                    let (p, front) = project(current);
                    if front <= 0.0 {
                        continue;
                    }
                    let (v, _) = project(tangent);
                    (screen(p.x, p.y), v.x, v.y)
                }
                Scene::Map(kind) => {
                    let proj = kind.instance();
                    let project = |p: Vector3<f64>| {
                        proj.project(
                            p.y.clamp(-1.0, 1.0).asin().to_degrees(),
                            (-p.z).atan2(p.x).to_degrees(),
                        )
                    };
                    let Some((x, y)) = project(current) else {
                        continue;
                    };
                    let Some((x0, y0)) = project(along_surface(current, tangent, -1e-5)) else {
                        continue;
                    };
                    // Ignore discontinuities at projection cuts.
                    let (west, east) = proj.x_range();
                    if (x - x0).hypot(y - y0) > (east - west) * 0.05 {
                        continue;
                    }
                    (screen(x, y), x - x0, y - y0)
                }
            };
            let heading = egui::vec2(
                (dx * transform.dpos_dvalue_x()) as f32,
                (dy * transform.dpos_dvalue_y()) as f32,
            );
            if !clip.expand(length).contains(head)
                || !heading.is_finite()
                || heading.length_sq() == 0.0
            {
                continue;
            }
            let tail = head - heading.normalized() * length;
            if self.scene.inverse(transform, tail).is_none() {
                continue;
            }
            let step = (head - tail) / SEGMENTS as f32;
            for segment in 0..SEGMENTS {
                let a = tail + step * segment as f32;
                add_streak_segment(
                    &mut mesh,
                    a,
                    a + step,
                    half_width,
                    [colors[segment], colors[segment + 1]],
                );
            }
        }
        ui.ctx()
            .data_mut(|data| data.insert_temp(tracer_id, tracers));
        if !mesh.is_empty() {
            shapes.push(Shape::mesh(mesh));
        }
    }

    fn initialize(&mut self, _: RangeInclusive<f64>) {}
    fn color(&self) -> Color32 {
        Color32::WHITE
    }
    fn allow_hover(&self) -> bool {
        false
    }
    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }
    fn bounds(&self) -> PlotBounds {
        PlotBounds::NOTHING
    }
    fn base(&self) -> &PlotItemBase {
        &self.base
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::ProjectionKind;
    use nalgebra::Matrix3;

    #[test]
    fn tracers_use_the_velocity_of_the_moisture_field() {
        let scenario = Scenario::new(0.);
        let v = wind_tangent(Vector3::x(), &scenario);
        let [east, north, ..] = scenario.air(0., 0.);
        assert_eq!(v, Vector3::new(0., north as f64, -(east as f64)));
    }

    #[test]
    fn crowded_tracers_repopulate_empty_regions_only_while_playing() {
        let mut tracers = Tracers::default();
        tracers.populate(8500);
        tracers.points.fill(Vector3::x());
        tracers.redistribute(8500, 0.);
        assert!(tracers.points.iter().all(|p| *p == Vector3::x()));
        for _ in 0..100 {
            tracers.redistribute(8500, 0.008);
        }
        let mut bins = [0; 1800];
        for p in &tracers.points {
            assert!((p.norm() - 1.).abs() < 1e-10);
            let lon = (-p.z).atan2(p.x) / std::f64::consts::TAU + 0.5;
            bins[((1. + p.y) * 15.) as usize * 60 + (lon * 60.) as usize % 60] += 1;
        }
        assert!(bins.iter().all(|&n| n > 0));
    }

    #[test]
    fn calm_tracers_separate_only_during_playback() {
        let mut points = [Vector3::x(); 2];
        let mut seed = 0;
        assert!(recycle_calm(&mut points[0], 0., 0., &mut seed));
        assert!(!recycle_calm(&mut points[1], 0.5, 0.001, &mut seed));
        assert_eq!(points, [Vector3::x(); 2]);
        for p in &mut points {
            assert!(recycle_calm(p, 0.01, 0.001, &mut seed));
            assert_ne!(*p, Vector3::x());
        }
        assert_ne!(points[0], points[1]);
    }

    #[test]
    fn tracer_motion_scales_with_the_square_root_of_local_wind_speed() {
        assert_eq!(tracer_speed_scale(0.0), 0.0);
        assert_eq!(tracer_speed_scale(REFERENCE_WIND_MPS), 1.0);
        assert!((tracer_speed_scale(20.0) - 2.0 * tracer_speed_scale(5.0)).abs() < 1e-12);
    }

    #[test]
    fn tracer_animation_uses_display_time_and_respects_pause() {
        let mut tracers = Tracers::default();
        let step = 0.05 * TRACER_RADIANS_PER_SECOND;
        assert_eq!(tracers.travel(0.0, true), 0.0);
        assert!((tracers.travel(0.05, true) - step).abs() < 1e-9);
        assert_eq!(tracers.travel(0.10, false), 0.0);
        assert!((tracers.travel(0.15, true) - step).abs() < 1e-9);
    }

    #[test]
    fn wind_streaks_move_with_time_and_respect_the_visible_surface() {
        let frame = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(720.0, 360.0));
        let ctx = egui::Context::default();
        let _ = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(frame),
                ..Default::default()
            },
            |ui| {
                let now = Scenario::new(0.);
                let later = Scenario::new(3600.);
                let strokes = |scene, bounds, scenario: &Scenario, scale: f32| {
                    let mut shapes = Vec::new();
                    let transform = PlotTransform::new(frame, bounds, [false; 2]);
                    Overlay::new(
                        scene,
                        Clock {
                            scenario: scenario.clone(),
                            playing: false,
                        },
                    )
                    .shapes(ui, &transform, &mut shapes);
                    let [Shape::Mesh(mesh)] = shapes.as_slice() else {
                        panic!("expected one mesh for the wind overlay");
                    };
                    assert!(mesh
                        .vertices
                        .chunks_exact(6)
                        .all(|vertices| STREAK_ALPHA[1..].contains(&vertices[4].color.a())));
                    for trail in mesh.vertices.chunks_exact(6 * SEGMENTS) {
                        let length = trail[1].pos.distance(trail[6 * SEGMENTS - 2].pos);
                        assert!((length - STREAK_LENGTH * scale).abs() < 0.001, "{length}");
                        let width = trail[0].pos.distance(trail[2].pos);
                        assert!((width - 1.9 * scale.sqrt()).abs() < 0.001, "{width}");
                    }
                    mesh.vertices
                        .chunks_exact(6)
                        .map(|quad| [quad[1].pos, quad[4].pos])
                        .collect::<Vec<_>>()
                };
                let scene = Scene::Map(ProjectionKind::Equirectangular);
                let bounds = PlotBounds::from_min_max([-180.0, -90.0], [180.0, 90.0]);
                let first = strokes(scene.clone(), bounds, &now, 1.);
                let zoom = PlotBounds::from_min_max([-45., -22.5], [45., 22.5]);
                let close = strokes(scene.clone(), zoom, &now, 2.);
                assert!(!close.is_empty() && close.len() < first.len() / 4);
                assert_eq!(first, strokes(scene.clone(), bounds, &now, 1.));
                assert!(first.len() > 8_000);
                assert!(first.iter().all(|[a, b]| (a.x - b.x).abs() < 60.0));
                assert_ne!(first, strokes(scene, bounds, &later, 1.));

                let scene = Scene::Globe {
                    rotation: Matrix3::identity(),
                    radius: 1.0,
                    polar_scale: 1.0,
                };
                let zoom = PlotBounds::from_min_max([-0.5, -0.25], [0.5, 0.25]);
                let close = strokes(scene.clone(), zoom, &now, 2.);
                let globe = strokes(
                    scene,
                    PlotBounds::from_min_max([-2.0, -1.0], [2.0, 1.0]),
                    &now,
                    1.,
                );
                assert!(!close.is_empty() && close.len() < globe.len() / 4);
                assert!(!globe.is_empty() && globe.len() < first.len());
                assert!(globe
                    .iter()
                    .flatten()
                    .all(|p| p.distance(frame.center()) < 180.01));
            },
        );
    }
}
