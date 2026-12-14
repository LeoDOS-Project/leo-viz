//! A procedural wind field shared by generated clouds and the wind overlay.

use crate::{globe_overlay, map_places::Scene, projection};
use eframe::egui::{self, Color32, Mesh, Pos2, Shape};
use egui_plot::{PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform};
use nalgebra::Vector3;
use std::{
    f64::consts::{PI, TAU},
    ops::RangeInclusive,
};

const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;
const WAVE_SPEED: f64 = 0.09;
const SEGMENTS: usize = 3;
const STREAK_ALPHA: [u8; SEGMENTS + 1] = [8, 60, 115, 193];
const TRACER_RADIANS_PER_SECOND: f64 = 0.079;

/// A band of air meanders in latitude while moving east or west at a fixed
/// angular rate. Positions depend directly on simulation time for timeline seeks.
pub(super) struct FlowLine {
    latitude: f64,
    zonal_rate: f64,
    amplitude: f64,
}

impl FlowLine {
    pub(super) fn new(latitude: f64) -> Self {
        Self {
            latitude,
            zonal_rate: Self::zonal_rate(latitude),
            amplitude: 0.10 * latitude.cos().powi(2),
        }
    }

    fn zonal_rate(latitude: f64) -> f64 {
        let distance_from_equator = latitude.sin().hypot(0.055);
        0.020 * (4.1 * distance_from_equator - 0.83).sin() + 0.006
    }

    /// Return [longitude, latitude] in radians at the requested time.
    pub(super) fn position(&self, seed_lon: f64, hours: f64, travel_hours: f64) -> [f64; 2] {
        let lon = (seed_lon + self.zonal_rate * travel_hours + PI).rem_euclid(TAU) - PI;
        let lat = self.latitude + self.amplitude * self.phase(lon, phase_at(hours)).sin();
        [lon, lat]
    }

    fn phase(&self, lon: f64, wave_phase: f64) -> f64 {
        3.0 * lon + 0.9 * self.latitude - wave_phase
    }

    fn velocity(&self, [lon, lat]: [f64; 2], wave_phase: f64) -> [f64; 2] {
        let east = lat.cos() * self.zonal_rate;
        let north = self.amplitude
            * (3.0 * self.zonal_rate - WAVE_SPEED)
            * self.phase(lon, wave_phase).cos();
        [east, north]
    }
}

fn phase_at(hours: f64) -> f64 {
    (WAVE_SPEED * hours).rem_euclid(TAU)
}

#[derive(Clone, Default)]
struct Tracers {
    points: Vec<Vector3<f64>>,
    last_frame: Option<f64>,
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

    fn populate(&mut self, count: usize) {
        for index in self.points.len()..count {
            // Every prefix covers the sphere, so resizing the view adds
            // tracers without moving the existing ones.
            let area = (0.5 + index as f64 * 0.754_877_666_246_692_7).fract();
            let y = 2.0 * area - 1.0;
            let c = (1.0 - y * y).sqrt();
            let (sl, cl) = (index as f64 * GOLDEN_ANGLE).sin_cos();
            self.points.push(Vector3::new(c * cl, y, -c * sl));
        }
    }
}

fn wind_tangent(point: Vector3<f64>, wave_phase: f64) -> Vector3<f64> {
    let lon = (-point.z).atan2(point.x);
    let lat = point.y.atan2(point.x.hypot(point.z));
    // Invert the meander to recover the flow band at this position.
    let mut band = lat;
    for _ in 0..3 {
        let (s, c) = (3.0 * lon + 0.9 * band - wave_phase).sin_cos();
        let (sin_band, cos_band) = band.sin_cos();
        let amplitude = 0.10 * cos_band * cos_band;
        let derivative = 1.0 - 0.20 * sin_band * cos_band * s + 0.9 * amplitude * c;
        band -= (band + amplitude * s - lat) / derivative;
    }
    let [east, north] = FlowLine::new(band).velocity([lon, lat], wave_phase);
    let (sl, cl) = lon.sin_cos();
    east * Vector3::new(-sl, 0.0, -cl)
        + north * Vector3::new(-point.y * cl, lat.cos(), point.y * sl)
}

fn along_surface(point: Vector3<f64>, direction: Vector3<f64>, angle: f64) -> Vector3<f64> {
    let (s, c) = angle.sin_cos();
    c * point + s * direction
}

fn add_streak_segment(mesh: &mut Mesh, a: Pos2, b: Pos2, colors: [Color32; 2]) {
    let d = b - a;
    if d.length_sq() < 0.025 {
        return;
    }
    // Two transparent rails give each streak a soft edge without adding a
    // separate stroked shape (or dark halo) for every segment.
    let offset = egui::vec2(-d.y, d.x).normalized() * 0.95;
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

#[derive(Clone, Copy)]
pub(crate) struct Clock {
    pub seconds: f64,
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
        if !self.clock.seconds.is_finite() || !clip.is_positive() {
            return;
        }
        let wave_phase = phase_at(self.clock.seconds / 3_600.0);
        let tracer_id = ui.id().with("wind-tracers");
        let mut tracers = ui
            .ctx()
            .data_mut(|data| data.remove_temp::<Tracers>(tracer_id))
            .unwrap_or_default();
        let travel = tracers.travel(ui.input(|input| input.time), self.clock.playing);
        let screen = |x, y| transform.position_from_point(&PlotPoint::new(x, y));
        let scale = match &self.scene {
            Scene::Globe { radius, .. } => {
                let diameter = f64::from(screen(*radius, 0.0).x - screen(-radius, 0.0).x);
                (800.0 / diameter.abs()).clamp(0.001, 1.4)
            }
            Scene::Map(kind) => {
                let (west, east) = kind.instance().x_range();
                let width = f64::from(screen(east, 0.0).x - screen(west, 0.0).x);
                (2_400.0 / width.abs()).clamp(0.001, 1.4)
            }
        };
        let count = ((clip.width() * clip.height() / 105.0) as usize).clamp(4_200, 8_500);
        tracers.populate(count);
        let mut mesh = Mesh::default();
        let colors =
            STREAK_ALPHA.map(|alpha| Color32::from_rgba_unmultiplied(161, 231, 211, alpha));
        for point in &mut tracers.points[..count] {
            let tangent = wind_tangent(*point, wave_phase);
            let speed = tangent.norm();
            if speed <= 1e-6 {
                continue;
            }
            let direction = tangent / speed;
            let streak_scale = if matches!(&self.scene, Scene::Map(_)) {
                // Longitude stretches out near the poles in rectangular maps.
                scale * (point.x.hypot(point.z) / 0.24).min(1.0)
            } else {
                scale
            };
            // Continue from the preceding rendered position. Near calm air,
            // taper the travel to avoid jumping when the direction reverses.
            let angle = travel * streak_scale * (speed / 0.002).min(1.0);
            let positions: [Vector3<f64>; SEGMENTS + 1] = std::array::from_fn(|segment| {
                let trail = (SEGMENTS - segment) as f64 / SEGMENTS as f64;
                along_surface(*point, direction, angle - trail * streak_scale * 0.023)
            });
            *point = positions[SEGMENTS];
            let mut draw = |a: egui::Pos2, b: egui::Pos2, segment: usize| {
                if clip.intersects(egui::Rect::from_two_pos(a, b)) {
                    add_streak_segment(&mut mesh, a, b, [colors[segment], colors[segment + 1]]);
                }
            };
            match &self.scene {
                Scene::Globe {
                    rotation,
                    radius,
                    polar_scale,
                } => {
                    let projected = positions.map(|point| {
                        globe_overlay::project_surface(point, rotation, *radius, *polar_scale)
                    });
                    for (segment, points) in projected.windows(2).enumerate() {
                        if let Some((a, b)) = globe_overlay::front_segment(points[0], points[1]) {
                            draw(screen(a.x, a.y), screen(b.x, b.y), segment);
                        }
                    }
                }
                Scene::Map(kind) => {
                    let degrees = positions.map(|p| {
                        [
                            (-p.z).atan2(p.x).to_degrees(),
                            p.y.clamp(-1.0, 1.0).asin().to_degrees(),
                        ]
                    });
                    for (segment, points) in degrees.windows(2).enumerate() {
                        for path in projection::project_path(kind.instance(), points) {
                            for edge in path.windows(2) {
                                let [a, b] = [edge[0], edge[1]].map(|[x, y]| screen(x, y));
                                draw(a, b, segment);
                            }
                        }
                    }
                }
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
    fn wind_direction_matches_position_changes_through_a_longitude_wrap() {
        for band in [0.0, 0.5, -0.5, 1.4] {
            let flow = FlowLine::new(band);
            let step = 0.0001;
            let hours = -42.0;
            let start = flow.position(PI, hours, 0.0);
            let end = flow.position(PI, hours + step, step);
            let east = ((end[0] - start[0] + PI).rem_euclid(TAU) - PI) * start[1].cos();
            let north = end[1] - start[1];
            let [expected_east, expected_north] = flow.velocity(start, phase_at(hours));
            assert!((expected_east - east / step).abs() < 1e-6);
            assert!((expected_north - north / step).abs() < 1e-6);
        }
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
                let strokes = |scene, bounds, seconds| {
                    let mut shapes = Vec::new();
                    let transform = PlotTransform::new(frame, bounds, [false; 2]);
                    Overlay::new(
                        scene,
                        Clock {
                            seconds,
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
                    mesh.vertices
                        .chunks_exact(6)
                        .map(|quad| [quad[1].pos, quad[4].pos])
                        .collect::<Vec<_>>()
                };
                let scene = Scene::Map(ProjectionKind::Equirectangular);
                let bounds = PlotBounds::from_min_max([-180.0, -90.0], [180.0, 90.0]);
                let first = strokes(scene.clone(), bounds, 0.0);
                assert!(first.len() > 8_000);
                assert!(first.iter().all(|[a, b]| (a.x - b.x).abs() < 60.0));
                assert_ne!(first, strokes(scene, bounds, 3_600.0));

                let globe = strokes(
                    Scene::Globe {
                        rotation: Matrix3::identity(),
                        radius: 1.0,
                        polar_scale: 1.0,
                    },
                    PlotBounds::from_min_max([-2.0, -1.0], [2.0, 1.0]),
                    0.0,
                );
                assert!(!globe.is_empty() && globe.len() < first.len());
                assert!(globe
                    .iter()
                    .flatten()
                    .all(|p| p.distance(frame.center()) < 180.01));
            },
        );
    }
}
