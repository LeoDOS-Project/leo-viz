//! Bounded, body-fixed imaging swaths with fading in simulation time.

use crate::walker::SatelliteState;
use eframe::egui;
use egui_plot::{PlotPoint, PlotTransform};
use nalgebra::{Matrix3, Vector3};
use std::collections::{HashMap, VecDeque};

#[derive(Clone)]
struct Sample {
    normal: Vector3<f64>,
    time: f64,
}

#[derive(Clone)]
struct Trail {
    samples: VecDeque<Sample>,
    head: Sample,
}

#[derive(Clone)]
pub struct Pushbroom {
    pub show: bool,
    pub duration_s: f64,
    pub width_km: f64,
    history: HashMap<(usize, usize), Trail>,
    last_time: Option<f64>,
    orbit_hash: u64,
}

impl Default for Pushbroom {
    fn default() -> Self {
        Self {
            show: false,
            duration_s: 120.0,
            width_km: 100.0,
            history: HashMap::new(),
            last_time: None,
            orbit_hash: 0,
        }
    }
}

impl Pushbroom {
    pub fn update(
        &mut self,
        positions: &[SatelliteState],
        time: f64,
        body_angle: f64,
        orbit_hash: u64,
    ) {
        let discontinuity = self
            .last_time
            .is_some_and(|last| time < last || time - last > self.duration_s);
        if !self.show || discontinuity || self.orbit_hash != orbit_hash {
            self.history.clear();
        }
        self.last_time = Some(time);
        self.orbit_hash = orbit_hash;
        if !self.show || !time.is_finite() {
            return;
        }
        let min_interval = (self.duration_s / 64.0).clamp(1.0, 10.0);
        let cutoff = time - self.duration_s;
        let (sin, cos) = body_angle.sin_cos();
        for sat in positions {
            let normal = Vector3::new(sat.x * cos - sat.z * sin, sat.y, sat.x * sin + sat.z * cos);
            let Some(normal) = normal.try_normalize(1e-9) else {
                continue;
            };
            let trail = self
                .history
                .entry((sat.plane, sat.sat_index))
                .or_insert_with(|| Trail {
                    samples: VecDeque::new(),
                    head: Sample { normal, time },
                });
            // The live head follows every frame; only the older path is subsampled.
            trail.head = Sample { normal, time };
            while trail.samples.len() >= 2 && trail.samples[1].time <= cutoff {
                trail.samples.pop_front();
            }
            if trail
                .samples
                .back()
                .is_none_or(|last| time - last.time >= min_interval)
            {
                trail.samples.push_back(Sample { normal, time });
            }
            while trail.samples.len() > 128 {
                trail.samples.pop_front();
            }
        }
    }

    fn alpha(&self, time: f64, sample_time: f64) -> f32 {
        (1.0 - (time - sample_time) / self.duration_s).clamp(0.0, 1.0) as f32 * 0.4
    }

    fn for_each_quad(
        &self,
        radius: f64,
        mut f: impl FnMut((usize, usize), [(Vector3<f64>, f32); 4]),
    ) {
        if !self.show {
            return;
        }
        let Some(time) = self.last_time else { return };
        let angle = (self.width_km / (2.0 * radius)).min(0.5);
        let (sin, cos) = angle.sin_cos();
        for (&key, trail) in &self.history {
            let samples = trail.samples.iter().chain(std::iter::once(&trail.head));
            for (a, b) in samples.clone().zip(samples.skip(1)) {
                // Avoid joining across a teleport or a large simulation step.
                if a.normal.dot(&b.normal) < 0.98 {
                    continue;
                }
                let Some(across) = a.normal.cross(&b.normal).try_normalize(1e-9) else {
                    continue;
                };
                let aa = self.alpha(time, a.time);
                let ba = self.alpha(time, b.time);
                if ba <= 0.0 {
                    continue;
                }
                f(
                    key,
                    [
                        ((a.normal * cos + across * sin) * radius, aa),
                        ((b.normal * cos + across * sin) * radius, ba),
                        ((b.normal * cos - across * sin) * radius, ba),
                        ((a.normal * cos - across * sin) * radius, aa),
                    ],
                );
            }
        }
    }

    pub fn draw_globe(
        &self,
        painter: &egui::Painter,
        transform: &PlotTransform,
        rotation: &Matrix3<f64>,
        radius: f64,
        color: impl Fn((usize, usize)) -> egui::Color32,
    ) {
        let mut mesh = egui::Mesh::default();
        self.for_each_quad(radius, |key, quad| {
            let vertices: Vec<_> = quad
                .into_iter()
                .map(|(p, alpha)| (rotation * p, alpha))
                .collect();
            // Clip the surface footprint to the visible hemisphere.
            let mut clipped = Vec::with_capacity(6);
            let mut previous = *vertices.last().unwrap();
            for &current in &vertices {
                if (previous.0.z >= 0.0) != (current.0.z >= 0.0) {
                    let t = previous.0.z / (previous.0.z - current.0.z);
                    clipped.push((
                        previous.0 + (current.0 - previous.0) * t,
                        previous.1 + (current.1 - previous.1) * t as f32,
                    ));
                }
                if current.0.z >= 0.0 {
                    clipped.push(current);
                }
                previous = current;
            }
            let points: Vec<_> = clipped.into_iter().map(|(p, a)| ([p.x, p.y], a)).collect();
            add_polygon(&mut mesh, transform, &points, color(key));
        });
        painter
            .with_clip_rect(*transform.frame())
            .add(egui::Shape::mesh(mesh));
    }

    pub fn draw_map(
        &self,
        painter: &egui::Painter,
        transform: &PlotTransform,
        projection: &dyn crate::projection::Projection,
        radius: f64,
        color: impl Fn((usize, usize)) -> egui::Color32,
    ) {
        let mut mesh = egui::Mesh::default();
        self.for_each_quad(radius, |key, quad| {
            let points: Option<Vec<_>> = quad
                .into_iter()
                .map(|(p, alpha)| {
                    let lat = (p.y / radius).clamp(-1.0, 1.0).asin().to_degrees();
                    let lon = (-p.z).atan2(p.x).to_degrees();
                    projection.project(lat, lon).map(|(x, y)| ([x, y], alpha))
                })
                .collect();
            if let Some(points) = points {
                if points
                    .windows(2)
                    .any(|w| (w[0].0[0] - w[1].0[0]).abs() > 180.0)
                {
                    return;
                }
                add_polygon(&mut mesh, transform, &points, color(key));
            }
        });
        painter
            .with_clip_rect(*transform.frame())
            .add(egui::Shape::mesh(mesh));
    }
}

fn add_polygon(
    mesh: &mut egui::Mesh,
    transform: &PlotTransform,
    points: &[([f64; 2], f32)],
    color: egui::Color32,
) {
    if points.len() < 3 {
        return;
    }
    let first = mesh.vertices.len() as u32;
    for &(p, alpha) in points {
        mesh.colored_vertex(
            transform.position_from_point(&PlotPoint::new(p[0], p[1])),
            egui::Color32::from_rgba_unmultiplied(
                color.r(),
                color.g(),
                color.b(),
                (alpha * 255.0) as u8,
            ),
        );
    }
    for i in 1..points.len() as u32 - 1 {
        mesh.add_triangle(first, first + i, first + i + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn satellite(angle: f64) -> SatelliteState {
        SatelliteState {
            plane: 0,
            sat_index: 0,
            x: 7000.0 * angle.cos(),
            y: 7000.0 * angle.sin(),
            z: 0.0,
            lat: 0.0,
            lon: 0.0,
            ascending: true,
            neighbors: Vec::new(),
            name: None,
            tle_inclination_deg: None,
            tle_mean_motion: None,
        }
    }

    #[test]
    fn history_expires_and_resets_on_rewind_or_orbit_change() {
        let mut swath = Pushbroom {
            show: true,
            duration_s: 10.0,
            ..Default::default()
        };
        for t in 0..=30 {
            swath.update(&[satellite(t as f64 * 0.001)], t as f64, 0.0, 1);
        }
        let trail = &swath.history[&(0, 0)].samples;
        assert!(trail.len() <= 12);
        assert!(trail.front().unwrap().time >= 19.0);
        assert_eq!(swath.alpha(30.0, 20.0), 0.0);
        assert!(swath.alpha(30.0, 29.0) > swath.alpha(30.0, 25.0));
        swath.update(&[satellite(0.0)], 0.0, 0.0, 1);
        assert_eq!(swath.history[&(0, 0)].samples.len(), 1);
        swath.update(&[satellite(0.001)], 1.0, 0.0, 2);
        assert_eq!(swath.history[&(0, 0)].samples.len(), 1);
        swath.show = false;
        swath.update(&[satellite(0.002)], 2.0, 0.0, 2);
        assert!(swath.history.is_empty());
    }

    #[test]
    fn swath_is_on_surface_and_has_requested_width() {
        let mut swath = Pushbroom {
            show: true,
            ..Default::default()
        };
        swath.update(&[satellite(0.0)], 0.0, 0.0, 1);
        swath.update(&[satellite(0.01)], 10.0, 0.0, 1);
        let mut quads = 0;
        swath.for_each_quad(6371.0, |_, quad| {
            quads += 1;
            for (p, _) in &quad {
                assert!((p.norm() - 6371.0).abs() < 1e-8);
            }
            let width = (quad[0].0.dot(&quad[3].0) / 6371.0_f64.powi(2)).acos() * 6371.0;
            assert!((width - swath.width_km).abs() < 1e-6);
        });
        assert_eq!(quads, 1);
    }

    #[test]
    fn live_head_follows_every_frame_and_camera_rotation() {
        let mut swath = Pushbroom {
            show: true,
            ..Default::default()
        };
        for frame in 0..180 {
            let time = frame as f64 / 60.0;
            let body_angle = time * 0.0001;
            let sat = satellite(time * 0.001);
            let inertial = Vector3::new(sat.x, sat.y, sat.z).normalize();
            swath.update(&[sat], time, body_angle, 1);
            let trail = &swath.history[&(0, 0)];
            assert_eq!(trail.head.time, time);
            assert!(trail.samples.len() <= 3);
            if frame == 0 {
                continue;
            }
            let (s, c) = body_angle.sin_cos();
            let body_rotation = Matrix3::new(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c);
            let (s, c) = (time * 20.0).sin_cos();
            let camera = Matrix3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0);
            let mut head = None;
            swath.for_each_quad(6371.0, |_, quad| {
                head = Some((quad[1].0 + quad[2].0).normalize());
            });
            let head = head.expect("The head must move before the next history sample");
            let actual = camera * body_rotation * head;
            let expected = camera * inertial;
            assert!((actual - expected).norm() < 1e-10);
        }
    }

    #[test]
    fn globe_draws_fading_mesh_and_hides_the_far_side() {
        let mut swath = Pushbroom {
            show: true,
            ..Default::default()
        };
        swath.update(&[satellite(0.0)], 0.0, 0.0, 1);
        swath.update(&[satellite(0.01)], 10.0, 0.0, 1);
        let transform = PlotTransform::new(
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0)),
            egui_plot::PlotBounds::from_min_max([-7000.0, -7000.0], [7000.0, 7000.0]),
            [false, false],
        );
        let front = Matrix3::new(0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0);
        let render = |rotation: &Matrix3<f64>| {
            let ctx = egui::Context::default();
            let mut output = ctx.run_ui(Default::default(), |ui| {
                swath.draw_globe(ui.painter(), &transform, rotation, 6371.0, |_| {
                    egui::Color32::GREEN
                });
            });
            output.textures_delta.clear();
            output
        };
        let visible = render(&front);
        let mesh = visible
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                egui::Shape::Mesh(mesh) if !mesh.indices.is_empty() => Some(mesh),
                _ => None,
            })
            .expect("Visible swath must produce a mesh");
        assert!(mesh
            .vertices
            .iter()
            .all(|v| v.pos.x.is_finite() && v.pos.y.is_finite()));
        let min_alpha = mesh.vertices.iter().map(|v| v.color.a()).min().unwrap();
        let max_alpha = mesh.vertices.iter().map(|v| v.color.a()).max().unwrap();
        assert!(min_alpha < max_alpha);
        let invisible = render(&front.transpose());
        assert!(!invisible.shapes.iter().any(|s| matches!(&s.shape,
            egui::Shape::Mesh(mesh) if !mesh.indices.is_empty())));
    }

    #[test]
    fn swaths_use_each_satellites_color() {
        let mut swath = Pushbroom {
            show: true,
            ..Default::default()
        };
        for time in [0.0, 10.0] {
            let first = satellite(time * 0.001);
            let mut second = satellite(time * 0.001 + 0.1);
            second.plane = 1;
            swath.update(&[first, second], time, 0.0, 1);
        }
        let transform = PlotTransform::new(
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0)),
            egui_plot::PlotBounds::from_min_max([-7000.0, -7000.0], [7000.0, 7000.0]),
            [false, false],
        );
        let front = Matrix3::new(0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0);
        let ctx = egui::Context::default();
        let mut output = ctx.run_ui(Default::default(), |ui| {
            swath.draw_globe(ui.painter(), &transform, &front, 6371.0, |(plane, _)| {
                if plane == 0 {
                    egui::Color32::RED
                } else {
                    egui::Color32::BLUE
                }
            });
        });
        output.textures_delta.clear();
        let vertices: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                egui::Shape::Mesh(mesh) => Some(mesh.vertices.iter()),
                _ => None,
            })
            .flatten()
            .collect();
        assert!(vertices.iter().any(|v| v.color.r() > 0 && v.color.b() == 0));
        assert!(vertices.iter().any(|v| v.color.b() > 0 && v.color.r() == 0));
    }
}
