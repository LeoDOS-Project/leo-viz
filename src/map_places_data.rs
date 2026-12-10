use super::{Scene, Settings};
use crate::{aoi::gpu, tile::TileCoord};
use geo::{Geometry, LineString};
use mvt_reader::{
    feature::{Feature, Value},
    Reader,
};
use nalgebra::Vector3;
use std::{
    collections::{HashMap, VecDeque},
    ops::RangeInclusive,
    sync::{Arc, Mutex},
};

pub(super) struct Label {
    pub name: String,
    pub point: [f64; 2],
    pub zooms: RangeInclusive<u8>,
    pub priority: u32,
    pub park: bool,
}

struct Border {
    points: Vec<[f64; 2]>,
    level: u8,
    park: bool,
}

type GeometryKey = (i32, u8, bool, bool);

#[derive(Default)]
pub(super) struct Tile {
    pub labels: Vec<Label>,
    borders: Vec<Border>,
    points: usize,
    geometry: Mutex<VecDeque<(GeometryKey, Arc<gpu::Geometry>)>>,
}

fn string<'a>(properties: &'a HashMap<String, Value>, key: &str) -> Option<&'a str> {
    match properties.get(key)? {
        Value::String(value) => Some(value),
        _ => None,
    }
}

fn number(properties: &HashMap<String, Value>, key: &str) -> Option<f64> {
    Some(match properties.get(key)? {
        Value::Int(v) | Value::SInt(v) => *v as f64,
        Value::UInt(v) => *v as f64,
        Value::Float(v) => f64::from(*v),
        Value::Double(v) => *v,
        _ => return None,
    })
}

fn point(coord: TileCoord, extent: f64, x: f64, y: f64) -> [f64; 2] {
    let n = f64::from(1u32 << coord.z);
    [
        (f64::from(coord.x) + x / extent) / n * 360.0 - 180.0,
        (std::f64::consts::PI * (1.0 - 2.0 * (f64::from(coord.y) + y / extent) / n))
            .sinh()
            .atan()
            .to_degrees(),
    ]
}

fn label_zooms(class: &str) -> Option<RangeInclusive<u8>> {
    Some(match class {
        "country" => 0..=4,
        "state" | "province" => 5..=14,
        "city" => 6..=14,
        "island" => 7..=14,
        "town" => 8..=14,
        "village" => 10..=14,
        "suburb" => 12..=14,
        "quarter" | "neighbourhood" => 13..=14,
        "hamlet" | "isolated_dwelling" => 14..=14,
        _ => return None,
    })
}

pub(super) fn admin_level(zoom: u8) -> u8 {
    match zoom {
        0..=3 => 2,
        4..=6 => 4,
        7..=9 => 6,
        10..=11 => 8,
        _ => 10,
    }
}

// Clip the tile buffer before joining neighbouring tiles, so outlines are not drawn twice.
fn clip(a: [f64; 2], b: [f64; 2], extent: f64) -> Option<([f64; 2], [f64; 2])> {
    let mut low = 0.0_f64;
    let mut high = 1.0_f64;
    for axis in 0..2 {
        let d = b[axis] - a[axis];
        if d.abs() < f64::EPSILON {
            if a[axis] < 0.0 || a[axis] > extent {
                return None;
            }
        } else {
            let u = -a[axis] / d;
            let v = (extent - a[axis]) / d;
            low = low.max(u.min(v));
            high = high.min(u.max(v));
        }
    }
    (low <= high).then(|| {
        (
            std::array::from_fn(|i| a[i] + (b[i] - a[i]) * low),
            std::array::from_fn(|i| a[i] + (b[i] - a[i]) * high),
        )
    })
}

impl Tile {
    pub fn decode(coord: TileCoord, bytes: Vec<u8>) -> Result<Self, String> {
        if bytes.len() > 4 * 1024 * 1024 {
            return Err("Vector tile is too large".into());
        }
        let bytes = if bytes.starts_with(&[0x1f, 0x8b]) {
            use std::io::Read;
            let mut decoded = Vec::new();
            flate2::read::GzDecoder::new(bytes.as_slice())
                .take(4 * 1024 * 1024 + 1)
                .read_to_end(&mut decoded)
                .map_err(|e| e.to_string())?;
            if decoded.len() > 4 * 1024 * 1024 {
                return Err("Vector tile is too large".into());
            }
            decoded
        } else {
            bytes
        };
        let reader = Reader::new(bytes).map_err(|e| e.to_string())?;
        let mut tile = Self::default();
        for layer in reader.get_layer_metadata().map_err(|e| e.to_string())? {
            if !matches!(layer.name.as_str(), "place" | "boundary" | "park") {
                continue;
            }
            if layer.extent == 0 || layer.feature_count > 50_000 {
                return Err("Invalid vector tile layer".into());
            }
            for feature in reader
                .get_features_as::<i32>(layer.layer_index)
                .map_err(|e| e.to_string())?
            {
                tile.feature(coord, f64::from(layer.extent), &layer.name, feature);
                if tile.points > 100_000 || tile.labels.len() > 10_000 {
                    return Err("Vector tile has too much geometry".into());
                }
            }
        }
        Ok(tile)
    }

    fn feature(&mut self, coord: TileCoord, extent: f64, layer: &str, feature: Feature<i32>) {
        let properties = feature.properties.unwrap_or_default();
        let park = layer == "park";
        if layer != "boundary" {
            let name = ["name:en", "name_en", "name"]
                .iter()
                .find_map(|key| string(&properties, key).filter(|s| !s.trim().is_empty()));
            if let Some(name) = name {
                let class = string(&properties, "class").unwrap_or("");
                let Some(zooms) = (if park {
                    Some(10..=14)
                } else {
                    label_zooms(class)
                }) else {
                    return;
                };
                let rank = number(&properties, "rank")
                    .unwrap_or(100.0)
                    .clamp(0.0, 10_000.0) as u32;
                let priority = u32::from(*zooms.start()) * 100_000 + rank;
                let mut push = |x: i32, y: i32| {
                    if x >= 0 && y >= 0 && f64::from(x) < extent && f64::from(y) < extent {
                        self.labels.push(Label {
                            name: name.chars().take(120).collect(),
                            point: point(coord, extent, f64::from(x), f64::from(y)),
                            zooms: zooms.clone(),
                            priority,
                            park,
                        });
                    }
                };
                match &feature.geometry {
                    Geometry::Point(p) => push(p.x(), p.y()),
                    Geometry::MultiPoint(points) => {
                        for p in points {
                            push(p.x(), p.y());
                        }
                    }
                    _ => {}
                }
            }
        }
        let level = number(&properties, "admin_level")
            .unwrap_or(2.0)
            .clamp(0.0, 255.0) as u8;
        if layer == "place" || (!park && !(2..=10).contains(&level)) {
            return;
        }
        let mut line = |line: &LineString<i32>| {
            let mut path = Vec::new();
            for pair in line.0.windows(2) {
                if self.points > 100_000 {
                    break;
                }
                if let Some((a, b)) = clip(
                    [f64::from(pair[0].x), f64::from(pair[0].y)],
                    [f64::from(pair[1].x), f64::from(pair[1].y)],
                    extent,
                ) {
                    let a = point(coord, extent, a[0], a[1]);
                    let b = point(coord, extent, b[0], b[1]);
                    if !path.is_empty() && path.last() != Some(&a) {
                        self.borders.push(Border {
                            points: std::mem::take(&mut path),
                            level,
                            park,
                        });
                    }
                    if path.is_empty() {
                        path.push(a);
                        self.points += 1;
                    }
                    let steps = ((b[0] - a[0]).abs().max((b[1] - a[1]).abs()) / 2.0)
                        .ceil()
                        .max(1.0) as usize;
                    for step in 1..=steps {
                        let t = step as f64 / steps as f64;
                        path.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
                        self.points += 1;
                    }
                }
            }
            if path.len() >= 2 {
                self.borders.push(Border {
                    points: path,
                    level,
                    park,
                });
            }
        };
        match &feature.geometry {
            Geometry::LineString(l) => line(l),
            Geometry::MultiLineString(lines) => {
                for l in lines {
                    line(l);
                }
            }
            Geometry::Polygon(p) => {
                line(p.exterior());
                for l in p.interiors() {
                    line(l);
                }
            }
            Geometry::MultiPolygon(polygons) => {
                for p in polygons {
                    line(p.exterior());
                    for l in p.interiors() {
                        line(l);
                    }
                }
            }
            _ => {}
        }
    }

    pub fn bytes(&self) -> usize {
        self.borders
            .iter()
            .map(|b| b.points.len() * 16 + 64)
            .sum::<usize>()
            + self.labels.iter().map(|l| l.name.len() + 64).sum::<usize>()
    }

    pub fn geometry(&self, scene: &Scene, settings: Settings, zoom: u8) -> Arc<gpu::Geometry> {
        let level = admin_level(zoom);
        let parks = settings.parks && zoom >= 9;
        let key = (
            scene.projection().map_or(-1, |p| p.shader_id()),
            level,
            settings.borders,
            parks,
        );
        let mut cache = self.geometry.lock().unwrap();
        if let Some(index) = cache.iter().position(|(k, _)| *k == key) {
            let entry = cache.remove(index).unwrap();
            let geometry = Arc::clone(&entry.1);
            cache.push_back(entry);
            return geometry;
        }
        let mut segments = Vec::new();
        for border in &self.borders {
            if (border.park && !parks)
                || (!border.park && (!settings.borders || border.level > level))
            {
                continue;
            }
            let color = if border.park {
                [120, 235, 165, 220]
            } else if border.level <= 2 {
                [245, 245, 245, 235]
            } else {
                [235, 235, 235, 160]
            };
            let paths = if let Some(projection) = scene.projection() {
                crate::projection::project_path(projection.instance(), &border.points)
            } else {
                vec![border.points.clone()]
            };
            for path in paths {
                let points: Vec<_> = path
                    .iter()
                    .map(|p| {
                        if scene.projection().is_some() {
                            Vector3::new(p[0], p[1], 0.0)
                        } else {
                            let (s, c) = p[1].to_radians().sin_cos();
                            let (sl, cl) = p[0].to_radians().sin_cos();
                            Vector3::new(c * cl, s, -c * sl)
                        }
                    })
                    .collect();
                if points.len() < 2 {
                    continue;
                }
                let mut anchor =
                    points.iter().fold(Vector3::zeros(), |s, p| s + p) / points.len() as f64;
                if scene.projection().is_none() && anchor.norm_squared() > 1e-12 {
                    anchor = anchor.normalize();
                }
                let radius = points
                    .iter()
                    .map(|p| (p - anchor).norm())
                    .fold(1e-6_f64, f64::max) as f32;
                let pack = |p: Vector3<f64>| {
                    if scene.projection().is_some() {
                        gpu::split_point([p.x, p.y])
                    } else {
                        [p.x as f32, p.y as f32, p.z as f32, 0.0]
                    }
                };
                for edge in points.windows(2) {
                    segments.push(gpu::Segment {
                        start: pack(edge[0]),
                        end: pack(edge[1]),
                        anchor: pack(anchor),
                        radius,
                        color,
                        scales: [0.0, f32::MAX],
                    });
                }
            }
        }
        let geometry = Arc::new(gpu::Geometry::new(segments, Vec::new()));
        cache.push_back((key, Arc::clone(&geometry)));
        while cache.len() > 4 {
            cache.pop_front();
        }
        geometry
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use prost::Message;

    #[derive(Clone, PartialEq, Message)]
    struct TestTile {
        #[prost(message, repeated, tag = "3")]
        layers: Vec<TestLayer>,
    }
    #[derive(Clone, PartialEq, Message)]
    struct TestLayer {
        #[prost(string, tag = "1")]
        name: String,
        #[prost(message, repeated, tag = "2")]
        features: Vec<TestFeature>,
        #[prost(string, repeated, tag = "3")]
        keys: Vec<String>,
        #[prost(message, repeated, tag = "4")]
        values: Vec<TestValue>,
        #[prost(uint32, tag = "5")]
        extent: u32,
        #[prost(uint32, tag = "15")]
        version: u32,
    }
    #[derive(Clone, PartialEq, Message)]
    struct TestFeature {
        #[prost(uint32, repeated, packed = "true", tag = "2")]
        tags: Vec<u32>,
        #[prost(uint32, tag = "3")]
        kind: u32,
        #[prost(uint32, repeated, packed = "true", tag = "4")]
        geometry: Vec<u32>,
    }
    #[derive(Clone, PartialEq, Message)]
    struct TestValue {
        #[prost(string, optional, tag = "1")]
        text: Option<String>,
        #[prost(int64, optional, tag = "4")]
        number: Option<i64>,
    }

    fn fixture() -> Vec<u8> {
        let layer = |name: &str, features: Vec<TestFeature>| TestLayer {
            name: name.into(),
            features,
            keys: vec![
                "name".into(),
                "name:en".into(),
                "class".into(),
                "admin_level".into(),
            ],
            values: vec![
                TestValue {
                    text: Some("Local name".into()),
                    number: None,
                },
                TestValue {
                    text: Some("English name".into()),
                    number: None,
                },
                TestValue {
                    text: Some("country".into()),
                    number: None,
                },
                TestValue {
                    text: None,
                    number: Some(8),
                },
            ],
            extent: 4096,
            version: 2,
        };
        let label = || TestFeature {
            tags: vec![0, 0, 1, 1, 2, 2],
            kind: 1,
            geometry: vec![9, 4096, 4096],
        };
        TestTile {
            layers: vec![
                layer("place", vec![label()]),
                layer("transportation", vec![label()]),
                layer(
                    "boundary",
                    vec![TestFeature {
                        tags: vec![3, 3],
                        kind: 2,
                        geometry: vec![9, 19, 200, 18, 4116, 0, 4104, 0],
                    }],
                ),
                layer(
                    "park",
                    vec![
                        label(),
                        TestFeature {
                            tags: vec![],
                            kind: 3,
                            geometry: vec![9, 2048, 2048, 26, 2048, 0, 0, 2048, 2047, 0, 15],
                        },
                    ],
                ),
            ],
        }
        .encode_to_vec()
    }

    #[test]
    fn real_mvt_encoding_decodes_only_requested_layers_and_prefers_english() {
        let tile = Tile::decode(TileCoord { x: 0, y: 0, z: 0 }, fixture()).unwrap();
        assert_eq!(tile.labels.len(), 2);
        assert_eq!(tile.labels[0].name, "English name");
        assert_eq!(tile.labels[0].point, [0.0, 0.0]);
        assert_eq!(tile.labels[0].zooms, 0..=4);
        assert!(!tile.labels[0].park);
        assert!(tile.labels[1].park);
        assert_eq!(tile.labels[1].zooms, 10..=14);
        assert_eq!(tile.borders.len(), 2);
        assert_eq!(tile.borders[0].level, 8);
        assert!(tile.borders[0]
            .points
            .iter()
            .all(|p| (-180.0..=180.0).contains(&p[0])));
        assert!(tile.borders[1].park);
    }

    #[test]
    fn world_labels_are_countries_and_smaller_places_wait_for_closer_zoom() {
        let expected = [
            ("country", 0),
            ("state", 5),
            ("province", 5),
            ("city", 6),
            ("island", 7),
            ("town", 8),
            ("village", 10),
            ("suburb", 12),
            ("quarter", 13),
            ("neighbourhood", 13),
            ("hamlet", 14),
            ("isolated_dwelling", 14),
        ];
        let mut source = TestTile::decode(fixture().as_slice()).unwrap();
        source.layers.retain(|layer| layer.name == "place");
        let layer = &mut source.layers[0];
        layer.features.clear();
        layer.values.clear();
        for class in expected
            .iter()
            .map(|(class, _)| *class)
            .chain(["continent", "unknown", ""])
        {
            let index = layer.values.len() as u32;
            layer.values.push(TestValue {
                text: Some(class.into()),
                number: None,
            });
            layer.features.push(TestFeature {
                tags: vec![0, index, 2, index],
                kind: 1,
                geometry: vec![9, 4096, 4096],
            });
        }
        let tile = Tile::decode(TileCoord { x: 0, y: 0, z: 0 }, source.encode_to_vec()).unwrap();
        assert_eq!(tile.labels.len(), expected.len());
        for (label, (class, zoom)) in tile.labels.iter().zip(expected) {
            assert_eq!(label.name, class);
            assert_eq!(*label.zooms.start(), zoom);
        }
        for zoom in 0..=4 {
            let visible: Vec<_> = tile
                .labels
                .iter()
                .filter(|label| label.zooms.contains(&zoom))
                .map(|label| label.name.as_str())
                .collect();
            assert_eq!(visible, ["country"]);
        }
        for zoom in 5..=14 {
            assert!(tile
                .labels
                .iter()
                .filter(|label| label.zooms.contains(&zoom))
                .all(|label| label.name != "country"));
        }
    }

    #[test]
    fn compressed_tiles_decode_and_bad_payloads_are_rejected() {
        use std::io::Write;
        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gzip.write_all(&fixture()).unwrap();
        let coord = TileCoord { x: 0, y: 0, z: 0 };
        assert_eq!(
            Tile::decode(coord, gzip.finish().unwrap())
                .unwrap()
                .labels
                .len(),
            2
        );
        assert!(Tile::decode(coord, b"not a vector tile".to_vec()).is_err());
        assert!(Tile::decode(coord, vec![0; 4 * 1024 * 1024 + 1]).is_err());
    }

    #[test]
    fn boundary_detail_tracks_zoom_and_gpu_geometry_is_reused() {
        let tile = Tile::decode(TileCoord { x: 0, y: 0, z: 0 }, fixture()).unwrap();
        let scene = Scene::Globe {
            rotation: nalgebra::Matrix3::identity(),
            radius: 6371.0,
            polar_scale: 1.0,
        };
        let settings = Settings {
            names: false,
            borders: true,
            parks: false,
        };
        assert!(tile.geometry(&scene, settings, 3).segments.is_empty());
        let high = tile.geometry(&scene, settings, 11);
        assert!(!high.segments.is_empty());
        assert!(Arc::ptr_eq(&high, &tile.geometry(&scene, settings, 11)));
        let parks = tile.geometry(
            &scene,
            Settings {
                borders: false,
                parks: true,
                ..settings
            },
            11,
        );
        assert!(!parks.segments.is_empty());
        assert!(parks.segments.iter().all(|s| s.color[1] > s.color[0]));
        let map = tile.geometry(
            &Scene::Map(crate::projection::ProjectionKind::Mercator),
            settings,
            11,
        );
        assert!(!map.segments.is_empty());
        assert!(!Arc::ptr_eq(&map, &high));
    }

    #[test]
    fn tile_buffer_clipping_keeps_crossings_and_rejects_outside_segments() {
        assert_eq!(
            clip([-1.0, 5.0], [11.0, 5.0], 10.0),
            Some(([0.0, 5.0], [10.0, 5.0]))
        );
        assert!(clip([-1.0, -1.0], [-1.0, 11.0], 10.0).is_none());
        assert_eq!(
            clip([0.0, 0.0], [10.0, 10.0], 10.0),
            Some(([0.0, 0.0], [10.0, 10.0]))
        );
    }
}
