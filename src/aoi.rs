//! Dataset-weighted AOIs and geographic boundaries for circles and convex polygons.

use crate::config::{AoiJobMode, AoiShape, AoiSource, AreaOfInterest, SpaceCompReducerPlacement};
use eframe::egui;
use rand::distr::{weighted::WeightedIndex, Distribution};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::sync::OnceLock;

#[derive(Clone)]
pub struct AoiGenerator {
    source: AoiSource,
    pub count: usize,
    pub min_radius_km: f64,
    pub max_radius_km: f64,
    pub seed: u32,
    pub randomize_shapes: bool,
}

pub enum AoiAction {
    Import,
    Clear,
}

impl Default for AoiGenerator {
    fn default() -> Self {
        Self {
            source: AoiSource::Gdp,
            count: 1000,
            min_radius_km: 25.0,
            max_radius_km: 200.0,
            seed: 42,
            randomize_shapes: false,
        }
    }
}

impl AoiGenerator {
    pub fn forest() -> Self {
        Self {
            source: AoiSource::Forest,
            ..Default::default()
        }
    }

    pub fn source(&self) -> AoiSource {
        self.source
    }

    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        is_earth: bool,
        existing_count: usize,
    ) -> Option<AoiAction> {
        let mut action = None;
        let label = self.source.label();
        egui::CollapsingHeader::new(format!("{label} AOI ({existing_count})"))
            .id_salt(("aoi_group", label)).show(ui, |ui| {
            ui.add_enabled_ui(is_earth, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Count:");
                    ui.add(egui::DragValue::new(&mut self.count).range(1..=50_000).speed(25.0));
                    ui.label("Seed:");
                    ui.add(egui::DragValue::new(&mut self.seed));
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("Radius:");
                    ui.add(egui::DragValue::new(&mut self.min_radius_km)
                        .range(1.0..=5000.0).speed(1.0).suffix(" km"));
                    ui.label("to");
                    ui.add(egui::DragValue::new(&mut self.max_radius_km)
                        .range(self.min_radius_km..=5000.0).speed(1.0).suffix(" km"));
                    self.max_radius_km = self.max_radius_km.max(self.min_radius_km);
                });
                ui.checkbox(&mut self.randomize_shapes, "Randomize shapes");
                if ui.button(if existing_count == 0 { "Import AOIs" } else { "Regenerate AOIs" }).on_hover_text(
                    "Replace this dataset's AOIs using the selected count, size, seed, and shapes."
                ).clicked() {
                    action = Some(AoiAction::Import);
                }
            }).response.on_disabled_hover_text("AOI datasets are available for Earth");
            if existing_count > 0 && ui.button(format!("Remove {label} AOIs")).clicked() {
                action = Some(AoiAction::Clear);
            }
            match self.source {
                AoiSource::Gdp => { ui.hyperlink_to("GDP 2024: Kummu et al. (CC BY 4.0)", "https://doi.org/10.5281/zenodo.18429133"); }
                AoiSource::Forest => { ui.hyperlink_to("MODIS 2023 / ICDC (CC BY 4.0)", "https://doi.org/10.25592/uhhfdm.16656"); }
                AoiSource::Manual => unreachable!(),
            }
        });
        action
    }

    pub fn import(&self, areas: &mut Vec<AreaOfInterest>) {
        areas.retain(|aoi| aoi.source != self.source);
        areas.extend(self.generate(areas.len() + 1));
    }

    pub fn generate(&self, first_index: usize) -> Vec<AreaOfInterest> {
        let grid = match self.source {
            AoiSource::Gdp => gdp_grid(),
            AoiSource::Forest => forest_grid(),
            AoiSource::Manual => unreachable!(),
        };
        let mut rng = StdRng::seed_from_u64(u64::from(self.seed));
        let mut shape_rng = StdRng::seed_from_u64(u64::from(self.seed) ^ 0x7368_6170_6573);
        (0..self.count)
            .map(|i| {
                let cell = grid.indices[grid.distribution.sample(&mut rng)];
                let row = cell / 720;
                let col = cell % 720;
                let north = (90.0 - f64::from(row) * 0.5).to_radians();
                let south = north - 0.5_f64.to_radians();
                // Sample uniformly in surface area within the selected WGS84 cell.
                let lat = rng
                    .random_range(south.sin()..north.sin())
                    .asin()
                    .to_degrees();
                let lon = -180.0 + f64::from(col) * 0.5 + rng.random_range(0.0..0.5);
                let hue = rng.random_range(0.0..1.0);
                let color = egui::Color32::from(egui::ecolor::Hsva::new(hue, 0.7, 1.0, 1.0));
                AreaOfInterest {
                    name: format!("{} AOI{}", self.source.label(), first_index + i),
                    source: self.source,
                    shape: if self.randomize_shapes {
                        random_polygon(&mut shape_rng)
                    } else {
                        AoiShape::Circle
                    },
                    lat,
                    lon,
                    radius_km: rng.random_range(self.min_radius_km..=self.max_radius_km),
                    color: egui::Color32::from_rgba_unmultiplied(
                        color.r(),
                        color.g(),
                        color.b(),
                        100,
                    ),
                    ground_station_idx: None,
                    job_mode: AoiJobMode::Route,
                    job_n: 3,
                    reducer_placement: SpaceCompReducerPlacement::NearMappers,
                    show_spacecomp_flow: false,
                    selected: false,
                }
            })
            .collect()
    }
}

impl AoiSource {
    fn label(self) -> &'static str {
        match self {
            Self::Gdp => "GDP",
            Self::Forest => "Forest",
            Self::Manual => "Manual",
        }
    }
}

fn random_polygon(rng: &mut StdRng) -> AoiShape {
    let count = rng.random_range(3..=9);
    let aspect = rng.random_range(0.5..=1.0);
    let rotation: f64 = rng.random_range(0.0..std::f64::consts::TAU);
    let (sin, cos) = rotation.sin_cos();
    let step = std::f64::consts::TAU / count as f64;
    // Ordered points on a rotated ellipse remain convex and contain the center.
    AoiShape::Polygon(
        (0..count)
            .map(|i| {
                let angle = (i as f64 + rng.random_range(-0.2..=0.2)) * step;
                let x = angle.cos();
                let y = aspect * angle.sin();
                [x * cos - y * sin, x * sin + y * cos]
            })
            .collect(),
    )
}

impl AreaOfInterest {
    fn offset_lat_lon(&self, east: f64, north: f64, planet_radius: f64) -> (f64, f64) {
        let lat = self.lat.to_radians();
        let lon = self.lon.to_radians();
        let length = east.hypot(north);
        let distance = length * self.radius_km / planet_radius;
        let step = if length > 0.0 {
            distance.sin() / length
        } else {
            0.0
        };
        // A Cartesian tangent basis stays well-conditioned at the poles.
        let x = lat.cos() * lon.cos() * distance.cos()
            + (-lon.sin() * east - lat.sin() * lon.cos() * north) * step;
        let y = lat.cos() * lon.sin() * distance.cos()
            + (lon.cos() * east - lat.sin() * lon.sin() * north) * step;
        let z = lat.sin() * distance.cos() + lat.cos() * north * step;
        (
            z.atan2(x.hypot(y)).to_degrees(),
            (y.atan2(x).to_degrees() + 180.0).rem_euclid(360.0) - 180.0,
        )
    }

    pub fn boundary_lat_lon(&self, planet_radius: f64) -> Vec<(f64, f64)> {
        let points: Vec<_> = match &self.shape {
            AoiShape::Circle => (0..32)
                .map(|i| {
                    let angle = std::f64::consts::TAU * i as f64 / 32.0;
                    [angle.cos(), angle.sin()]
                })
                .collect(),
            AoiShape::Polygon(vertices) => vertices
                .iter()
                .zip(vertices.iter().cycle().skip(1))
                .flat_map(|(a, b)| {
                    (0..4).map(move |i| {
                        let t = i as f64 / 4.0;
                        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
                    })
                })
                .collect(),
        };
        points
            .iter()
            .chain(points.first())
            .map(|p| self.offset_lat_lon(p[0], p[1], planet_radius))
            .collect()
    }

    pub fn contains(&self, lat: f64, lon: f64, planet_radius: f64) -> bool {
        let center_lat = self.lat.to_radians();
        let lat = lat.to_radians();
        let dlon = (lon - self.lon).to_radians();
        let east = lat.cos() * dlon.sin();
        let north = center_lat.cos() * lat.sin() - center_lat.sin() * lat.cos() * dlon.cos();
        let sin_distance = east.hypot(north);
        let cos_distance = center_lat.sin() * lat.sin() + center_lat.cos() * lat.cos() * dlon.cos();
        let distance = sin_distance.atan2(cos_distance) * planet_radius;
        if distance > self.radius_km + 1e-7 {
            return false;
        }
        if distance < 1e-7 {
            return true;
        }
        match &self.shape {
            AoiShape::Circle => true,
            AoiShape::Polygon(vertices) => {
                // Invert the same spherical projection used by boundary_lat_lon.
                let scale = distance / (self.radius_km * sin_distance);
                let (x, y) = (east * scale, north * scale);
                vertices
                    .iter()
                    .zip(vertices.iter().cycle().skip(1))
                    .all(|(a, b)| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= -1e-9)
            }
        }
    }
}

struct SamplingGrid {
    indices: Vec<u32>,
    distribution: WeightedIndex<f64>,
}

impl SamplingGrid {
    fn from_bytes(bytes: &[u8], magic: &[u8; 4]) -> Self {
        assert_eq!(&bytes[..4], magic);
        assert_eq!(&bytes[4..8], b"\xd0\x02\x68\x01");
        assert_eq!((bytes.len() - 8) % 8, 0);
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        for record in bytes[8..].chunks_exact(8) {
            indices.push(u32::from_le_bytes(record[..4].try_into().unwrap()));
            weights.push(f64::from(f32::from_le_bytes(
                record[4..].try_into().unwrap(),
            )));
        }
        assert!(indices.iter().all(|&i| i < 720 * 360));
        assert!(weights.iter().all(|w| w.is_finite() && *w > 0.0));
        Self {
            indices,
            distribution: WeightedIndex::new(weights)
                .expect("Bundled sampling weights must be positive"),
        }
    }
}

fn gdp_grid() -> &'static SamplingGrid {
    static GRID: OnceLock<SamplingGrid> = OnceLock::new();
    GRID.get_or_init(|| {
        SamplingGrid::from_bytes(include_bytes!("../assets/data/gdp-2024.bin"), b"GDP1")
    })
}

fn forest_grid() -> &'static SamplingGrid {
    static GRID: OnceLock<SamplingGrid> = OnceLock::new();
    GRID.get_or_init(|| {
        SamplingGrid::from_bytes(include_bytes!("../assets/data/forest-2023.bin"), b"FOR1")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_aois_are_reproducible_and_within_bounds() {
        let generator = AoiGenerator {
            count: 200,
            ..Default::default()
        };
        let first = generator.generate(10);
        let second = generator.generate(10);
        assert_eq!(first.len(), 200);
        assert_eq!(first[0].name, "GDP AOI10");
        for (a, b) in first.iter().zip(&second) {
            assert_eq!(
                (a.lat, a.lon, a.radius_km, a.color),
                (b.lat, b.lon, b.radius_km, b.color)
            );
            assert!((-90.0..90.0).contains(&a.lat));
            assert!((-180.0..180.0).contains(&a.lon));
            assert!((25.0..=200.0).contains(&a.radius_km));
            let cell = ((90.0 - a.lat) * 2.0).floor() as u32 * 720
                + ((a.lon + 180.0) * 2.0).floor() as u32;
            assert!(gdp_grid().indices.contains(&cell));
        }
        assert!(first.windows(2).any(|w| w[0].color != w[1].color));
        assert!(first.windows(2).any(|w| w[0].radius_km != w[1].radius_km));
    }

    #[test]
    fn gdp_sampling_favors_cells_with_more_gdp() {
        let grid = gdp_grid();
        let high_gdp: std::collections::HashSet<_> = grid
            .indices
            .iter()
            .copied()
            .zip(grid.distribution.weights())
            .filter(|(_, weight)| *weight > 0.0001)
            .map(|(index, _)| index)
            .collect();
        let generator = AoiGenerator {
            count: 2000,
            ..Default::default()
        };
        let hits = generator
            .generate(1)
            .iter()
            .filter(|a| {
                let cell = ((90.0 - a.lat) * 2.0).floor() as u32 * 720
                    + ((a.lon + 180.0) * 2.0).floor() as u32;
                high_gdp.contains(&cell)
            })
            .count();
        assert!(hits as f64 / 2000.0 > high_gdp.len() as f64 / grid.indices.len() as f64 * 3.0);
    }

    #[test]
    fn importing_replaces_only_the_gdp_group() {
        let generator = AoiGenerator::default();
        let mut manual = generator.generate(1).remove(0);
        manual.name = "Existing AOI".into();
        manual.source = AoiSource::Manual;
        let mut areas = vec![manual];
        generator.import(&mut areas);
        generator.import(&mut areas);
        assert_eq!(areas.len(), 1001);
        assert_eq!(areas[0].name, "Existing AOI");
        assert_eq!(
            areas.iter().filter(|a| a.source == AoiSource::Gdp).count(),
            1000
        );
    }

    #[test]
    fn forest_grid_and_sampling_use_real_forest_cells() {
        let grid = forest_grid();
        assert_eq!(grid.indices.len(), 29_120);
        let cell = |lat: f64, lon: f64| {
            ((90.0 - lat) * 2.0).floor() as u32 * 720 + ((lon + 180.0) * 2.0).floor() as u32
        };
        assert!(grid.indices.contains(&cell(-5.0, -60.0))); // Amazon
        assert!(grid.indices.contains(&cell(60.0, 100.0))); // Siberia
        assert!(!grid.indices.contains(&cell(25.0, 15.0))); // Sahara
        let generator = AoiGenerator {
            count: 500,
            ..AoiGenerator::forest()
        };
        let first = generator.generate(1);
        let second = generator.generate(1);
        for (a, b) in first.iter().zip(second) {
            assert!(a.source == AoiSource::Forest);
            assert!(grid.indices.contains(&cell(a.lat, a.lon)));
            assert_eq!(
                (a.lat, a.lon, a.radius_km, a.color),
                (b.lat, b.lon, b.radius_km, b.color)
            );
        }
    }

    #[test]
    fn forest_and_gdp_groups_can_be_replaced_independently() {
        let gdp = AoiGenerator {
            count: 5,
            ..Default::default()
        };
        let forest = AoiGenerator {
            count: 7,
            ..AoiGenerator::forest()
        };
        let mut manual = gdp.generate(1).remove(0);
        manual.source = AoiSource::Manual;
        let mut areas = vec![manual];
        gdp.import(&mut areas);
        forest.import(&mut areas);
        gdp.import(&mut areas);
        forest.import(&mut areas);
        assert_eq!(areas.len(), 13);
        assert_eq!(
            areas
                .iter()
                .filter(|a| a.source == AoiSource::Manual)
                .count(),
            1
        );
        assert_eq!(
            areas.iter().filter(|a| a.source == AoiSource::Gdp).count(),
            5
        );
        assert_eq!(
            areas
                .iter()
                .filter(|a| a.source == AoiSource::Forest)
                .count(),
            7
        );
    }

    #[test]
    fn random_shapes_repeat_without_changing_locations_sizes_or_colors() {
        let mut generator = AoiGenerator {
            count: 100,
            ..Default::default()
        };
        let circles = generator.generate(1);
        assert!(circles.iter().all(|a| a.shape == AoiShape::Circle));
        generator.randomize_shapes = true;
        let polygons = generator.generate(1);
        let repeated = generator.generate(1);
        for ((circle, polygon), repeat) in circles.iter().zip(&polygons).zip(repeated) {
            assert_eq!(
                (circle.lat, circle.lon, circle.radius_km, circle.color),
                (polygon.lat, polygon.lon, polygon.radius_km, polygon.color)
            );
            assert_eq!(polygon.shape, repeat.shape);
            let AoiShape::Polygon(vertices) = &polygon.shape else {
                panic!("Expected polygon")
            };
            assert!((3..=9).contains(&vertices.len()));
            assert!(vertices.iter().all(|p| p[0].hypot(p[1]) <= 1.0 + 1e-12));
            assert!(polygon.contains(polygon.lat, polygon.lon, 6371.0));
        }
        assert!(polygons.windows(2).any(|w| w[0].shape != w[1].shape));
    }

    #[test]
    fn polygon_boundaries_and_containment_agree_at_poles_and_dateline() {
        let mut areas = AoiGenerator {
            count: 30,
            randomize_shapes: true,
            ..Default::default()
        }
        .generate(1);
        for (lat, lon) in [(0.0, 0.0), (80.0, 179.9), (-89.9, -179.9), (90.0, 0.0)] {
            for area in &mut areas {
                area.lat = lat;
                area.lon = lon;
                area.radius_km = 5000.0;
                let boundary = area.boundary_lat_lon(6371.0);
                assert_eq!(boundary.first(), boundary.last());
                for (lat, lon) in boundary {
                    assert!(lat.is_finite() && (-90.0..=90.0).contains(&lat));
                    assert!(lon.is_finite() && (-180.0..180.0).contains(&lon));
                    assert!(
                        area.contains(lat, lon, 6371.0),
                        "Boundary outside at {lat}, {lon}"
                    );
                }
            }
        }
    }

    #[test]
    fn polygon_rejects_points_that_are_only_in_the_bounding_circle() {
        let mut area = AoiGenerator {
            count: 1,
            ..Default::default()
        }
        .generate(1)
        .remove(0);
        area.lat = 65.0;
        area.lon = 179.8;
        area.radius_km = 200.0;
        let outside = area.offset_lat_lon(0.7, 0.7, 6371.0);
        assert!(area.contains(outside.0, outside.1, 6371.0));
        area.shape = AoiShape::Polygon(vec![[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]);
        assert!(!area.contains(outside.0, outside.1, 6371.0));
        let inside = area.offset_lat_lon(0.4, 0.4, 6371.0);
        assert!(area.contains(inside.0, inside.1, 6371.0));
    }
}
