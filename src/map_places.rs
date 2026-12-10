//! On-demand geographic labels and boundaries shared by all visible Earth views.
#[path = "map_places_data.rs"]
mod data;

use crate::{globe_overlay, projection::ProjectionKind, tile::TileCoord};
use eframe::egui::{self, Color32, Rect, Shape};
use egui_plot::{PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform};
use nalgebra::{Matrix3, Vector3};
use serde::Deserialize;
use std::{
    collections::{HashMap, HashSet},
    ops::RangeInclusive,
    sync::{Arc, Mutex},
    time::Duration,
};
use web_time::Instant;

const SOURCE: &str = "https://tiles.openfreemap.org/planet";
const SETTLE: Duration = Duration::from_millis(250);
const MAX_TILES: usize = 32;
const CACHE_TILES: usize = 128;
const CACHE_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    pub names: bool,
    pub borders: bool,
    pub parks: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            names: true,
            borders: true,
            parks: true,
        }
    }
}

impl Settings {
    pub const fn disabled() -> Self {
        Self {
            names: false,
            borders: false,
            parks: false,
        }
    }
    pub fn any(self) -> bool {
        self.names || self.borders || self.parks
    }
}

#[derive(Clone)]
pub(crate) enum Scene {
    Globe {
        rotation: Matrix3<f64>,
        radius: f64,
        polar_scale: f64,
    },
    Map(ProjectionKind),
}

impl Scene {
    fn projection(&self) -> Option<ProjectionKind> {
        match self {
            Self::Map(projection) => Some(*projection),
            _ => None,
        }
    }
    fn inverse(&self, transform: &PlotTransform, pos: egui::Pos2) -> Option<[f64; 2]> {
        let p = transform.value_from_position(pos);
        match self {
            Self::Map(projection) => {
                let projection = projection.instance();
                let (xmin, xmax) = projection.x_range();
                let (ymin, ymax) = projection.y_range();
                if p.x < xmin || p.x > xmax || p.y < ymin || p.y > ymax {
                    return None;
                }
                projection.inverse(p.x, p.y).map(|(lat, lon)| [lon, lat])
            }
            Self::Globe {
                rotation,
                radius,
                polar_scale,
            } => globe_overlay::pick_surface(p.x, p.y, rotation, *radius, *polar_scale)
                .map(|(lat, lon)| [lon, lat]),
        }
    }
    fn project(&self, transform: &PlotTransform, [lon, lat]: [f64; 2]) -> Option<egui::Pos2> {
        let p = match self {
            Self::Map(projection) => {
                let (x, y) = projection.instance().project(lat, lon)?;
                PlotPoint::new(x, y)
            }
            Self::Globe {
                rotation,
                radius,
                polar_scale,
            } => {
                let (s, c) = lat.to_radians().sin_cos();
                let (sl, cl) = lon.to_radians().sin_cos();
                let (p, front) = globe_overlay::project_surface(
                    Vector3::new(c * cl, s, -c * sl),
                    rotation,
                    *radius,
                    *polar_scale,
                );
                if front <= 0.0 {
                    return None;
                }
                PlotPoint::new(p.x, p.y)
            }
        };
        let p = transform.position_from_point(&p);
        transform.frame().contains(p).then_some(p)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Selection {
    keys: Vec<TileCoord>,
    zoom: u8,
}

fn select(
    scene: &Scene,
    transform: &PlotTransform,
    minzoom: u8,
    maxzoom: u8,
    budget: usize,
) -> Selection {
    let frame = transform.frame();
    let mut samples = Vec::new();
    let mut resolutions = Vec::new();
    for row in 0..=16 {
        for col in 0..=16 {
            let pos = egui::pos2(
                frame.left() + frame.width() * col as f32 / 16.0,
                frame.top() + frame.height() * row as f32 / 16.0,
            );
            let Some(p) = scene.inverse(transform, pos) else {
                continue;
            };
            if !p.iter().all(|p| p.is_finite()) || p[1].abs() > 85.05112878 {
                continue;
            }
            samples.push(p);
            for offset in [egui::vec2(1.0, 0.0), egui::vec2(0.0, 1.0)] {
                if let Some(q) = scene
                    .inverse(transform, pos + offset)
                    .filter(|q| q[1].abs() < 85.05112878)
                {
                    let lon = ((q[0] - p[0] + 180.0).rem_euclid(360.0) - 180.0).to_radians();
                    let mercator =
                        q[1].to_radians().sin().atanh() - p[1].to_radians().sin().atanh();
                    let resolution = lon.hypot(mercator);
                    if resolution.is_finite() && resolution > 0.0 {
                        resolutions.push(resolution);
                    }
                }
            }
        }
    }
    resolutions.sort_unstable_by(f64::total_cmp);
    let resolution = resolutions
        .get(resolutions.len() / 4)
        .copied()
        .unwrap_or(f64::INFINITY);
    let z = (std::f64::consts::TAU / (512.0 * resolution))
        .log2()
        .floor();
    let mut zoom = if z.is_finite() {
        z.clamp(f64::from(minzoom), f64::from(maxzoom)) as u8
    } else {
        minzoom
    };
    loop {
        let keys: HashSet<_> = samples
            .iter()
            .map(|p| crate::tile::lon_lat_to_tile(p[0], p[1], zoom))
            .collect();
        if keys.len() <= budget || zoom == minzoom {
            let mut keys: Vec<_> = keys.into_iter().collect();
            keys.sort_unstable_by_key(|c| (c.z, c.x, c.y));
            keys.truncate(budget);
            return Selection { keys, zoom };
        }
        zoom -= 1;
    }
}

#[derive(Deserialize)]
struct Manifest {
    tiles: Vec<String>,
    #[serde(default)]
    minzoom: u8,
    #[serde(default = "max_zoom")]
    maxzoom: u8,
}
fn max_zoom() -> u8 {
    14
}

fn valid_url(url: &str) -> bool {
    url::Url::parse(url).is_ok_and(|u| {
        matches!(u.scheme(), "http" | "https")
            && u.host_str().is_some()
            && u.username().is_empty()
            && u.password().is_none()
    })
}

impl Manifest {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > 1024 * 1024 {
            return Err("Map source metadata is too large".into());
        }
        let mut manifest: Self = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        manifest.maxzoom = manifest.maxzoom.min(14);
        if manifest.minzoom > manifest.maxzoom
            || !manifest.tiles.first().is_some_and(|s| {
                valid_url(s) && ["{z}", "{x}", "{y}"].iter().all(|key| s.contains(key))
            })
        {
            return Err("Invalid vector tile source".into());
        }
        Ok(manifest)
    }
    fn tile_url(&self, c: TileCoord) -> String {
        self.tiles[0]
            .replace("{z}", &c.z.to_string())
            .replace("{x}", &c.x.to_string())
            .replace("{y}", &c.y.to_string())
    }
}

struct Demand {
    selection: Selection,
    changed: Instant,
    frame: u64,
    allow_requests: bool,
}
struct Cached {
    tile: Arc<data::Tile>,
    used: u64,
    bytes: usize,
}

struct Service {
    source: String,
    generation: u64,
    manifest: Option<Manifest>,
    views: HashMap<egui::Id, Demand>,
    cache: HashMap<TileCoord, Cached>,
    pending: HashSet<(u64, Option<TileCoord>)>,
    clock: u64,
    bytes: usize,
    failures: u32,
    retry_at: Option<Instant>,
    error: Option<String>,
}

impl Default for Service {
    fn default() -> Self {
        Self {
            source: SOURCE.into(),
            generation: 0,
            manifest: None,
            views: HashMap::new(),
            cache: HashMap::new(),
            pending: HashSet::new(),
            clock: 0,
            bytes: 0,
            failures: 0,
            retry_at: None,
            error: None,
        }
    }
}

struct Job {
    generation: u64,
    coord: Option<TileCoord>,
    url: String,
}

enum Loaded {
    Manifest(Manifest),
    Tile(data::Tile),
}

impl Service {
    fn finish(&mut self, job: &Job, loaded: Result<Loaded, String>, now: Instant) {
        self.pending.remove(&(job.generation, job.coord));
        if self.generation != job.generation {
            return;
        }
        match loaded {
            Ok(Loaded::Manifest(manifest)) => {
                self.manifest = Some(manifest);
                if self.retry_at.is_none() {
                    self.failures = 0;
                    self.error = None;
                }
            }
            Ok(Loaded::Tile(tile)) => {
                self.insert(job.coord.unwrap(), tile);
                if self.retry_at.is_none() {
                    self.failures = 0;
                    self.error = None;
                }
            }
            Err(error) => self.fail(error, now),
        }
    }
    fn source(&mut self, source: String) {
        if self.source == source {
            return;
        }
        self.source = source;
        self.generation = self.generation.wrapping_add(1);
        self.manifest = None;
        self.views.clear();
        self.cache.clear();
        self.bytes = 0;
        self.failures = 0;
        self.retry_at = None;
        self.error = None;
    }

    fn observe(
        &mut self,
        id: egui::Id,
        selection: Selection,
        allow_requests: bool,
        now: Instant,
        frame: u64,
    ) {
        let view = self.views.entry(id).or_insert_with(|| Demand {
            selection: selection.clone(),
            changed: now,
            frame,
            allow_requests,
        });
        if view.selection != selection {
            view.selection = selection;
            view.changed = now;
        }
        view.frame = frame;
        view.allow_requests = allow_requests;
    }

    fn tiles(&mut self, selection: &Selection) -> Vec<Arc<data::Tile>> {
        let mut used = HashSet::new();
        let mut tiles = Vec::new();
        for &key in &selection.keys {
            let mut current = Some(key);
            while let Some(key) = current {
                if let Some(cached) = self.cache.get_mut(&key) {
                    if used.insert(key) {
                        self.clock += 1;
                        cached.used = self.clock;
                        tiles.push(Arc::clone(&cached.tile));
                    }
                    break;
                }
                current = key.parent();
            }
        }
        tiles
    }

    fn insert(&mut self, coord: TileCoord, tile: data::Tile) {
        let bytes = tile.bytes();
        if let Some(old) = self.cache.remove(&coord) {
            self.bytes -= old.bytes;
        }
        self.clock += 1;
        self.bytes += bytes;
        self.cache.insert(
            coord,
            Cached {
                tile: Arc::new(tile),
                used: self.clock,
                bytes,
            },
        );
        self.trim();
    }

    fn trim(&mut self) {
        let protected: HashSet<_> = self
            .views
            .values()
            .flat_map(|v| v.selection.keys.iter().copied())
            .collect();
        while self.cache.len() > CACHE_TILES || self.bytes > CACHE_BYTES {
            let Some(key) = self
                .cache
                .iter()
                .filter(|(key, _)| !protected.contains(key))
                .min_by_key(|(_, t)| t.used)
                .map(|(c, _)| *c)
            else {
                break;
            };
            self.bytes -= self.cache.remove(&key).unwrap().bytes;
        }
    }

    fn fail(&mut self, error: String, now: Instant) {
        self.failures = self.failures.saturating_add(1);
        self.retry_at = Some(now + Duration::from_secs((5u64 << self.failures.min(5)).min(120)));
        self.error = Some(error);
    }

    fn jobs(&mut self, now: Instant, frame: u64) -> (Vec<Job>, Option<Duration>) {
        self.views.retain(|_, v| v.frame + 2 >= frame);
        self.trim();
        let mut keys = Vec::new();
        let mut wake = None;
        for view in self
            .views
            .values()
            .filter(|v| v.frame == frame && v.allow_requests)
        {
            let elapsed = now.duration_since(view.changed);
            if elapsed < SETTLE {
                let delay = SETTLE - elapsed;
                wake = Some(wake.map_or(delay, |old: Duration| old.min(delay)));
            } else {
                keys.extend_from_slice(&view.selection.keys);
            }
        }
        if keys.is_empty() {
            return (Vec::new(), wake);
        }
        if let Some(until) = self.retry_at.filter(|until| *until > now) {
            return (Vec::new(), Some(until.duration_since(now)));
        }
        self.retry_at = None;
        if !valid_url(&self.source) {
            self.error = Some("Map source must be an HTTP or HTTPS TileJSON URL".into());
            return (Vec::new(), None);
        }
        let mut jobs = Vec::new();
        if self.manifest.is_none() {
            if self.pending.len() < 4 && self.pending.insert((self.generation, None)) {
                jobs.push(Job {
                    generation: self.generation,
                    coord: None,
                    url: self.source.clone(),
                });
            }
        } else {
            // De-duplicate across all splits; nothing is queued beyond current visible demand.
            let mut unique = HashSet::new();
            for key in keys {
                if self.pending.len() >= 4 {
                    break;
                }
                if unique.insert(key)
                    && !self.cache.contains_key(&key)
                    && self.pending.insert((self.generation, Some(key)))
                {
                    jobs.push(Job {
                        generation: self.generation,
                        coord: Some(key),
                        url: self.manifest.as_ref().unwrap().tile_url(key),
                    });
                }
            }
        }
        (jobs, wake)
    }
}

fn service(ctx: &egui::Context) -> Arc<Mutex<Service>> {
    ctx.data_mut(|data| {
        Arc::clone(
            data.get_temp_mut_or_default::<Arc<Mutex<Service>>>(egui::Id::new(
                "map-places-service",
            )),
        )
    })
}

pub(crate) fn source_settings(ui: &mut egui::Ui) {
    egui::CollapsingHeader::new("Map source")
        .id_salt("map-places-source")
        .show(ui, |ui| {
            let shared = service(ui.ctx());
            let mut guard = shared.lock().unwrap();
            let mut source = guard.source.clone();
            if ui
                .add(egui::TextEdit::singleline(&mut source).desired_width(f32::INFINITY))
                .on_hover_text("OpenMapTiles-compatible TileJSON endpoint")
                .changed()
            {
                guard.source(source);
            }
            if let Some(error) = &guard.error {
                ui.colored_label(ui.visuals().warn_fg_color, error);
            }
        });
}

// Called after the dock has collected every visible view's demand for this frame.
pub(crate) fn poll(ctx: &egui::Context) {
    let shared =
        ctx.data(|d| d.get_temp::<Arc<Mutex<Service>>>(egui::Id::new("map-places-service")));
    let Some(shared) = shared else { return };
    let (jobs, wake) = shared
        .lock()
        .unwrap()
        .jobs(Instant::now(), ctx.cumulative_frame_nr());
    if let Some(delay) = wake {
        ctx.request_repaint_after(delay);
    }
    for job in jobs {
        let mut request = ehttp::Request::get(&job.url);
        request.timeout = Some(Duration::from_secs(12));
        #[cfg(not(target_arch = "wasm32"))]
        request.headers.insert(
            "User-Agent",
            "LEO-Viz/0.1 (https://github.com/LeoDOS-Project/leo-viz)",
        );
        let ctx = ctx.clone();
        let shared = Arc::clone(&shared);
        ehttp::fetch(request, move |result| {
            let loaded = result
                .map_err(|_| "Map data could not be reached".to_owned())
                .and_then(|r| {
                    if r.status == 404 && job.coord.is_some() {
                        return Ok(Loaded::Tile(data::Tile::default()));
                    }
                    if !r.ok {
                        return Err(format!("Map data unavailable (HTTP {})", r.status));
                    }
                    match job.coord {
                        Some(coord) => data::Tile::decode(coord, r.bytes).map(Loaded::Tile),
                        None => Manifest::parse(&r.bytes).map(Loaded::Manifest),
                    }
                });
            let mut guard = shared.lock().unwrap();
            guard.finish(&job, loaded, Instant::now());
            drop(guard);
            ctx.request_repaint();
        });
    }
}

pub(crate) struct Overlay {
    scene: Scene,
    settings: Settings,
    allow_requests: bool,
    gpu: bool,
    base: PlotItemBase,
}

impl Overlay {
    pub fn new(scene: Scene, settings: Settings, allow_requests: bool, gpu: bool) -> Self {
        Self {
            scene,
            settings,
            allow_requests,
            gpu,
            base: PlotItemBase::new("map-places".into()),
        }
    }
}

impl PlotItem for Overlay {
    fn shapes(&self, ui: &egui::Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if !self.settings.any() || !transform.frame().intersects(ui.clip_rect()) {
            return;
        }
        let shared = service(ui.ctx());
        let (selection, tiles) = {
            let mut guard = shared.lock().unwrap();
            let (min, max) = guard
                .manifest
                .as_ref()
                .map_or((0, 14), |m| (m.minzoom, m.maxzoom));
            let budget = MAX_TILES.min((CACHE_TILES / guard.views.len().max(1)).max(4));
            let selection = select(&self.scene, transform, min, max, budget);
            guard.observe(
                ui.id(),
                selection.clone(),
                self.allow_requests,
                Instant::now(),
                ui.ctx().cumulative_frame_nr(),
            );
            let tiles = guard.tiles(&selection);
            (selection, tiles)
        };
        if self.settings.borders || self.settings.parks {
            for tile in &tiles {
                let geometry = tile.geometry(&self.scene, self.settings, selection.zoom);
                if self.gpu {
                    let callback = match &self.scene {
                        Scene::Globe {
                            rotation,
                            radius,
                            polar_scale,
                        } => crate::aoi::gpu::PaintCallback::new(
                            ui.id(),
                            geometry,
                            rotation,
                            *radius,
                            *polar_scale,
                            1.0,
                            transform,
                        ),
                        Scene::Map(_) => crate::aoi::gpu::PaintCallback::projected(
                            ui.id(),
                            geometry,
                            1.0,
                            transform,
                        ),
                    };
                    shapes.push(
                        egui_wgpu::Callback::new_paint_callback(*transform.frame(), callback)
                            .into(),
                    );
                } else {
                    let mut mesh = egui::Mesh::default();
                    for edge in &geometry.segments {
                        let segment = match &self.scene {
                            Scene::Map(_) => {
                                let a = crate::aoi::gpu::join_point(edge.start);
                                let b = crate::aoi::gpu::join_point(edge.end);
                                Some((Vector3::new(a[0], a[1], 0.0), Vector3::new(b[0], b[1], 0.0)))
                            }
                            Scene::Globe {
                                rotation,
                                radius,
                                polar_scale,
                            } => {
                                let p = |a: [f32; 4]| {
                                    globe_overlay::project_surface(
                                        Vector3::new(
                                            f64::from(a[0]),
                                            f64::from(a[1]),
                                            f64::from(a[2]),
                                        ),
                                        rotation,
                                        *radius,
                                        *polar_scale,
                                    )
                                };
                                globe_overlay::front_segment(p(edge.start), p(edge.end))
                            }
                        };
                        if let Some((a, b)) = segment {
                            globe_overlay::line_quad(
                                &mut mesh,
                                transform.position_from_point(&PlotPoint::new(a.x, a.y)),
                                transform.position_from_point(&PlotPoint::new(b.x, b.y)),
                                Color32::from_rgba_unmultiplied(
                                    edge.color[0],
                                    edge.color[1],
                                    edge.color[2],
                                    edge.color[3],
                                ),
                                1.2,
                            );
                        }
                    }
                    shapes.push(Shape::mesh(mesh));
                }
            }
        }
        if !self.settings.names {
            return;
        }
        let mut labels = Vec::new();
        for tile in &tiles {
            for label in &tile.labels {
                if !label.zooms.contains(&selection.zoom) || (label.park && !self.settings.parks) {
                    continue;
                }
                if let Some(point) = self.scene.project(transform, label.point) {
                    labels.push((label, point));
                }
            }
        }
        let center = transform.frame().center();
        labels.sort_unstable_by(|(a, p), (b, q)| {
            a.priority
                .cmp(&b.priority)
                .then_with(|| p.distance_sq(center).total_cmp(&q.distance_sq(center)))
        });
        let mut seen = HashSet::new();
        let mut occupied = Vec::new();
        for (label, pos) in labels {
            if occupied.len() >= 80 {
                break;
            }
            if seen.contains(label.name.as_str()) {
                continue;
            }
            let size = if *label.zooms.start() < 4 { 13.0 } else { 11.5 };
            let galley = ui.painter().layout_no_wrap(
                label.name.clone(),
                egui::FontId::proportional(size),
                Color32::WHITE,
            );
            let rect = Rect::from_center_size(pos, galley.size()).expand2(egui::vec2(3.0, 2.0));
            let credit = Rect::from_min_max(
                transform.frame().max - egui::vec2(200.0, 40.0),
                transform.frame().max,
            );
            if !transform.frame().shrink(4.0).contains_rect(rect)
                || credit.intersects(rect)
                || occupied
                    .iter()
                    .any(|r: &Rect| r.expand(5.0).intersects(rect))
            {
                continue;
            }
            seen.insert(label.name.as_str());
            occupied.push(rect);
            shapes.push(Shape::rect_filled(
                rect,
                2.0,
                Color32::from_black_alpha(190),
            ));
            shapes.push(Shape::galley(
                rect.min + egui::vec2(3.0, 2.0),
                galley,
                Color32::WHITE,
            ));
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

pub(crate) fn attribution(ui: &egui::Ui, frame: Rect) {
    let entries = [
        ("\u{a9} OpenMapTiles", "https://openmaptiles.org/"),
        (
            "\u{a9} OpenStreetMap contributors",
            "https://www.openstreetmap.org/copyright",
        ),
    ];
    let mut y = frame.bottom() - 5.0;
    for (index, (text, url)) in entries.into_iter().enumerate().rev() {
        let galley = ui.painter().layout_no_wrap(
            text.into(),
            egui::FontId::proportional(10.0),
            Color32::WHITE,
        );
        let rect = Rect::from_min_size(
            egui::pos2(frame.right() - galley.size().x - 6.0, y - galley.size().y),
            galley.size(),
        );
        if !frame.contains_rect(rect) {
            continue;
        }
        ui.painter()
            .rect_filled(rect.expand(2.0), 1.0, Color32::from_black_alpha(190));
        ui.painter().galley(rect.min, galley, Color32::WHITE);
        if ui
            .interact(
                rect,
                ui.id().with(("map-attribution", index)),
                egui::Sense::click(),
            )
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .clicked()
        {
            ui.ctx().open_url(egui::OpenUrl::new_tab(url));
        }
        y = rect.top() - 3.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn selection() -> Selection {
        Selection {
            keys: (0..12).map(|x| TileCoord { x, y: 10, z: 8 }).collect(),
            zoom: 8,
        }
    }
    fn ready() -> Service {
        Service {
            manifest: Some(Manifest {
                tiles: vec!["https://example.com/{z}/{x}/{y}.pbf".into()],
                minzoom: 0,
                maxzoom: 14,
            }),
            ..Default::default()
        }
    }

    #[test]
    fn all_splits_share_four_requests_and_deduplicate_the_same_tiles() {
        let now = Instant::now();
        let mut service = ready();
        for index in 0..4 {
            service.observe(egui::Id::new(index), selection(), true, now, 1);
        }
        let (jobs, wake) = service.jobs(now, 1);
        assert!(jobs.is_empty() && wake.is_some());
        let (jobs, _) = service.jobs(now + SETTLE, 1);
        assert_eq!(jobs.len(), 4);
        assert_eq!(service.pending.len(), 4);
        assert!(service.jobs(now + SETTLE, 1).0.is_empty());
        let first = jobs[0].coord.unwrap();
        service.finish(
            &jobs[0],
            Ok(Loaded::Tile(data::Tile::default())),
            now + SETTLE,
        );
        let next = service.jobs(now + SETTLE, 1).0;
        assert_eq!(next.len(), 1);
        assert_ne!(next[0].coord, Some(first));
        assert_eq!(service.pending.len(), 4);
    }

    #[test]
    fn hidden_and_automatic_views_do_not_download_and_old_demand_is_not_queued() {
        let now = Instant::now();
        let mut service = ready();
        service.observe(egui::Id::new(0), selection(), false, now, 1);
        assert!(service.jobs(now + SETTLE, 1).0.is_empty());
        service.observe(egui::Id::new(0), selection(), true, now, 1);
        assert!(service.jobs(now + SETTLE, 2).0.is_empty());
        let newer = Selection {
            keys: vec![TileCoord { x: 90, y: 90, z: 8 }],
            zoom: 8,
        };
        service.observe(egui::Id::new(0), newer.clone(), true, now + SETTLE, 2);
        assert!(service.jobs(now + SETTLE, 2).0.is_empty());
        let jobs = service.jobs(now + SETTLE + SETTLE, 2).0;
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].coord, Some(newer.keys[0]));
    }

    #[test]
    fn backoff_preserves_cached_data_and_stale_source_responses_cannot_replace_it() {
        let now = Instant::now();
        let mut service = ready();
        let root = TileCoord { x: 0, y: 0, z: 0 };
        service.insert(root, data::Tile::default());
        service.observe(egui::Id::new(0), selection(), true, now, 1);
        let jobs = service.jobs(now + SETTLE, 1).0;
        service.finish(&jobs[0], Err("HTTP 429".into()), now + SETTLE);
        assert!(service
            .jobs(now + SETTLE + Duration::from_secs(1), 1)
            .0
            .is_empty());
        assert!(service.retry_at.is_some());
        assert!(service.cache.contains_key(&root));
        service.source("https://example.org/metadata.json".into());
        service.finish(
            &jobs[1],
            Ok(Loaded::Manifest(Manifest {
                tiles: vec![],
                minzoom: 0,
                maxzoom: 0,
            })),
            now,
        );
        assert!(service.manifest.is_none());
        assert_eq!(service.pending.len(), 2);
    }

    #[test]
    fn parent_cache_is_shared_and_active_tiles_are_not_evicted() {
        let mut service = ready();
        let root = TileCoord { x: 0, y: 0, z: 0 };
        service.insert(root, data::Tile::default());
        let children = Selection {
            keys: vec![
                TileCoord { x: 0, y: 0, z: 1 },
                TileCoord { x: 1, y: 0, z: 1 },
            ],
            zoom: 1,
        };
        assert_eq!(service.tiles(&children).len(), 1);
        let now = Instant::now();
        service.observe(
            egui::Id::new(0),
            Selection {
                keys: vec![root],
                zoom: 0,
            },
            true,
            now,
            1,
        );
        for x in 0..200 {
            service.insert(TileCoord { x, y: 0, z: 8 }, data::Tile::default());
        }
        assert_eq!(service.cache.len(), CACHE_TILES);
        assert!(service.cache.contains_key(&root));
    }

    #[test]
    fn only_valid_tilejson_sources_are_accepted() {
        assert!(Manifest::parse(
            br#"{"tiles":["https://example.com/{z}/{x}/{y}.pbf"],"maxzoom":23}"#
        )
        .is_ok());
        assert!(Manifest::parse(br#"{"tiles":["file:///tmp/{z}/{x}/{y}"]}"#).is_err());
        assert!(
            Manifest::parse(br#"{"tiles":["https://example.com/tiles"],"minzoom":15}"#).is_err()
        );
        assert!(!valid_url("https://user:secret@example.com/tiles"));
    }

    #[test]
    fn viewport_selection_respects_poles_dateline_and_detail_budget() {
        let frame = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1200.0, 800.0));
        let projection = ProjectionKind::Equirectangular;
        let world = PlotTransform::new(
            frame,
            PlotBounds::from_min_max([-180.0, -90.0], [180.0, 90.0]),
            [false, false],
        );
        let far = select(&Scene::Map(projection), &world, 0, 14, 32);
        assert!(far.keys.len() <= 32 && !far.keys.is_empty());
        let close = PlotTransform::new(
            frame,
            PlotBounds::from_min_max([17.99, 59.29], [18.01, 59.31]),
            [false, false],
        );
        let near = select(&Scene::Map(projection), &close, 0, 14, 16);
        assert!(near.zoom > far.zoom && near.zoom <= 14);
        assert!(near.keys.len() <= 16);
        assert!(select(&Scene::Map(projection), &world, 6, 14, 8).keys.len() <= 8);
        let empty = PlotTransform::new(
            frame,
            PlotBounds::from_min_max([200.0, -10.0], [220.0, 10.0]),
            [false, false],
        );
        assert!(select(&Scene::Map(projection), &empty, 0, 14, 32)
            .keys
            .is_empty());
        let globe = Scene::Globe {
            rotation: crate::math::lat_lon_to_matrix(0.0, 180_f64.to_radians()),
            radius: 1.0,
            polar_scale: 0.996647,
        };
        let transform = PlotTransform::new(frame, PlotBounds::new_symmetrical(1.1), [false, false]);
        let view = select(&globe, &transform, 0, 14, 32);
        assert!(!view.keys.is_empty() && view.keys.len() <= 32);
    }

    #[test]
    fn labels_are_readable_deduplicated_and_do_not_overlap() {
        let ctx = egui::Context::default();
        let shared = service(&ctx);
        let mut tile = data::Tile::default();
        for (name, point, priority) in [
            ("Alpha", [0.0, 0.0], 0),
            ("Twin", [0.0, 0.0], 1),
            ("Alpha", [90.0, 0.0], 2),
            ("Beta", [-90.0, 0.0], 3),
        ] {
            tile.labels.push(data::Label {
                name: name.into(),
                point,
                zooms: 0..=14,
                priority,
                park: false,
            });
        }
        shared
            .lock()
            .unwrap()
            .insert(TileCoord { x: 0, y: 0, z: 0 }, tile);
        let transform = PlotTransform::new(
            Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 400.0)),
            PlotBounds::from_min_max([-180.0, -90.0], [180.0, 90.0]),
            [false, false],
        );
        let mut shapes = Vec::new();
        let _ = ctx.run_ui(Default::default(), |ui| {
            Overlay::new(
                Scene::Map(ProjectionKind::Equirectangular),
                Settings {
                    names: true,
                    borders: false,
                    parks: false,
                },
                false,
                false,
            )
            .shapes(ui, &transform, &mut shapes);
        });
        let labels: Vec<_> = shapes
            .iter()
            .filter_map(|s| {
                if let Shape::Text(t) = s {
                    Some(t.galley.text())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(labels.iter().filter(|s| **s == "Alpha").count(), 1);
        assert_eq!(labels.iter().filter(|s| **s == "Beta").count(), 1);
        assert!(!labels.contains(&"Twin"));
    }

    #[test]
    fn city_labels_replace_country_labels_when_zooming_in() {
        let ctx = egui::Context::default();
        let shared = service(&ctx);
        let mut tile = data::Tile::default();
        for (name, zooms) in [("Country", 0..=4), ("City", 6..=14)] {
            tile.labels.push(data::Label {
                name: name.into(),
                point: [0.0, 0.0],
                zooms,
                priority: 0,
                park: false,
            });
        }
        shared
            .lock()
            .unwrap()
            .insert(TileCoord { x: 0, y: 0, z: 0 }, tile);
        for (bounds, expected) in [
            (
                PlotBounds::from_min_max([-180.0, -90.0], [180.0, 90.0]),
                "Country",
            ),
            (
                PlotBounds::from_min_max([-0.01, -0.005], [0.01, 0.005]),
                "City",
            ),
        ] {
            let transform = PlotTransform::new(
                Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 400.0)),
                bounds,
                [false, false],
            );
            let mut shapes = Vec::new();
            let _ = ctx.run_ui(Default::default(), |ui| {
                Overlay::new(
                    Scene::Map(ProjectionKind::Equirectangular),
                    Settings {
                        names: true,
                        borders: false,
                        parks: false,
                    },
                    false,
                    false,
                )
                .shapes(ui, &transform, &mut shapes);
            });
            let labels: Vec<_> = shapes
                .iter()
                .filter_map(|shape| match shape {
                    Shape::Text(text) => Some(text.galley.text()),
                    _ => None,
                })
                .collect();
            assert_eq!(labels, [expected]);
        }
    }
}
