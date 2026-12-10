//! Application shell and eframe integration.
//!
//! Defines the App struct, initialization, and the main update loop that
//! drives texture loading, TLE polling, tile overlay compositing, and
//! the egui dock-based tab layout.

use crate::celestial::{CelestialBody, Skin, TextureResolution};
use crate::config::TabConfig;
use crate::drawing::draw_satellite_camera;
#[cfg(not(target_arch = "wasm32"))]
use crate::geo::{dirs_cache, load_geo_overlay, GeoLoadState};
use crate::renderer::GpuResources;
use crate::texture::load_earth_texture;
use crate::texture::TextureLoadState;
#[cfg(target_arch = "wasm32")]
use crate::texture::{
    CLOUD_TEXTURE_RESULT, MILKY_WAY_TEXTURE_RESULT, NIGHT_TEXTURE_RESULT, STAR_TEXTURE_RESULT,
    TEXTURE_RESULT,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::tile::{fetch_tile, DetailAtlas, TileFetchRequest, TileFetchResult, TileQuadTree};
use crate::tile::{
    lon_lat_to_tile, stable_tile_zoom, AtlasLayout, DetailTexture, TileCacheEntry, TileCoord,
    TileOverlayState,
};
use crate::time::{body_rotation_angle, greenwich_mean_sidereal_time};
#[cfg(target_arch = "wasm32")]
use crate::tle::TLE_FETCH_RESULT;
use crate::tle::{TleLoadState, TlePreset};
use crate::viewer::ViewerState;
use chrono::{Duration, Utc};
use eframe::egui;
use egui_dock::{DockArea, DockState};
use nalgebra::{Matrix3, Vector3};
use std::collections::HashMap;
use std::collections::HashSet;
use std::f64::consts::PI;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc;
use std::sync::Arc;

fn compute_sat_heading(x: f64, y: f64, z: f64, vx: f64, vy: f64, vz: f64) -> f64 {
    let r = (x * x + y * y + z * z).sqrt();
    if r < 1e-9 {
        return 0.0;
    }
    let rx = x / r;
    let ry = y / r;
    let rz = z / r;
    // East basis: cross(north_pole=(0,1,0), r_hat) using this codebase's
    // convention that lon = atan2(-z, x), i.e. +z is west, -z is east.
    let ex = rz;
    let ez = -rx;
    let en = (ex * ex + ez * ez).sqrt();
    if en < 1e-9 {
        return 0.0;
    }
    let ex = ex / en;
    let ez = ez / en;
    // North basis: cross(r_hat, east)
    let nx = ry * ez;
    let ny = rz * ex - rx * ez;
    let nz = -ry * ex;
    // Project velocity onto tangent plane (remove radial component)
    let v_dot_r = vx * rx + vy * ry + vz * rz;
    let tvx = vx - v_dot_r * rx;
    let tvy = vy - v_dot_r * ry;
    let tvz = vz - v_dot_r * rz;
    let v_east = tvx * ex + tvz * ez;
    let v_north = tvx * nx + tvy * ny + tvz * nz;
    v_east.atan2(v_north)
}

pub(crate) struct App {
    pub(crate) dock_state: DockState<usize>,
    pub(crate) viewer: ViewerState,
    first_frame: bool,
    simulation_ui: crate::simulation_ui::SimulationUi,
    frame_profiler_enabled: bool,
    frame_profiler_threshold_ms: f64,
    last_update_instant: Option<web_time::Instant>,
    last_update_gap_ms: Option<f64>,
    max_fps: Option<f64>,
    max_animation_dt: Option<f64>,
    #[cfg(not(target_arch = "wasm32"))]
    frame_pacer: FramePacer,
    #[cfg(not(target_arch = "wasm32"))]
    tile_diagnostics: Option<crate::tile_diagnostics::Replay>,
    #[cfg(not(target_arch = "wasm32"))]
    pushbroom_images: crate::pushbroom_image::Cameras,
}

#[cfg(not(target_arch = "wasm32"))]
struct FramePacer {
    fixed_hz: Option<f64>,
    adaptive: bool,
    learned_hz: Option<f64>,
    samples_ms: Vec<f64>,
    last_frame: Option<std::time::Instant>,
}

#[cfg(not(target_arch = "wasm32"))]
impl FramePacer {
    fn new() -> Self {
        let env = std::env::var("LEO_VIZ_FRAME_PACER_HZ").ok();
        let fixed_hz = env
            .as_deref()
            .and_then(|v| v.parse::<f64>().ok())
            .and_then(|v| (v > 0.0).then_some(v));
        let adaptive =
            fixed_hz.is_none() && !matches!(env.as_deref(), Some("0" | "off" | "false" | "none"));
        Self {
            fixed_hz,
            adaptive,
            learned_hz: None,
            samples_ms: Vec::with_capacity(120),
            last_frame: None,
        }
    }

    fn wait(&mut self, interactive: bool) {
        let now = std::time::Instant::now();
        if let Some(prev) = self.last_frame {
            let elapsed_ms = now.duration_since(prev).as_secs_f64() * 1000.0;
            if self.adaptive && self.learned_hz.is_none() {
                self.record_sample(elapsed_ms);
            }

            if !interactive {
                if let Some(hz) = self.fixed_hz.or(self.learned_hz) {
                    let frame = std::time::Duration::from_secs_f64(1.0 / hz);
                    precise_sleep_until(prev + frame);
                }
            }
        }
        self.last_frame = Some(std::time::Instant::now());
    }

    fn animation_frame_dt(&self) -> Option<f64> {
        self.fixed_hz.or(self.learned_hz).map(|hz| 1.0 / hz)
    }

    fn record_sample(&mut self, elapsed_ms: f64) {
        if !(4.0..=25.0).contains(&elapsed_ms) {
            return;
        }
        self.samples_ms.push(elapsed_ms);
        if self.samples_ms.len() < 90 {
            return;
        }

        let mut samples = self.samples_ms.clone();
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median_ms = samples[samples.len() / 2];
        let observed_hz = 1000.0 / median_ms;
        self.learned_hz = Some(nearest_refresh_hz(observed_hz).min(90.0));
        self.samples_ms.clear();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn precise_sleep_until(deadline: std::time::Instant) {
    const SPIN_WINDOW: std::time::Duration = std::time::Duration::from_micros(500);
    loop {
        let now = std::time::Instant::now();
        if now >= deadline {
            break;
        }
        let remaining = deadline - now;
        if remaining > SPIN_WINDOW {
            std::thread::sleep(remaining - SPIN_WINDOW);
        } else {
            std::hint::spin_loop();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn nearest_refresh_hz(observed_hz: f64) -> f64 {
    const COMMON: [f64; 8] = [60.0, 75.0, 90.0, 100.0, 120.0, 144.0, 165.0, 240.0];
    let nearest = COMMON
        .iter()
        .copied()
        .min_by(|a, b| {
            (observed_hz - *a)
                .abs()
                .partial_cmp(&(observed_hz - *b).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(observed_hz);
    if (nearest - observed_hz).abs() / nearest < 0.15 {
        nearest
    } else {
        observed_hz.clamp(30.0, 240.0)
    }
}

#[cfg(target_arch = "wasm32")]
fn web_requested_route() -> Option<&'static str> {
    let loc = web_sys::window()?.location();
    let path = loc.pathname().ok().unwrap_or_default();
    let path = path.trim_end_matches('/');
    if path.ends_with("/demo") {
        return Some("demo");
    }
    if path.ends_with("/presentation") {
        return Some("presentation");
    }

    let search = loc.search().ok().unwrap_or_default();
    let query = search.strip_prefix('?').unwrap_or(&search);
    for part in query.split('&') {
        match part {
            "route=demo" => return Some("demo"),
            "route=presentation" => return Some("presentation"),
            _ => {}
        }
    }
    None
}

#[cfg(target_arch = "wasm32")]
fn web_route_url(route: &str) -> Option<String> {
    let loc = web_sys::window()?.location();
    let path = loc.pathname().ok().unwrap_or_default();
    let trimmed = path.trim_end_matches('/');
    let base = trimmed
        .strip_suffix("/demo")
        .or_else(|| trimmed.strip_suffix("/presentation"))
        .or_else(|| trimmed.strip_suffix("/index.html"))
        .unwrap_or(trimmed);
    let base = if base == "/" { "" } else { base };
    Some(format!("{base}/{route}"))
}

#[cfg(target_arch = "wasm32")]
fn replace_web_route(route: &str) {
    let Some(url) = web_route_url(route) else {
        return;
    };
    if let Some(window) = web_sys::window() {
        if let Ok(history) = window.history() {
            let _ = history.replace_state_with_url(&wasm_bindgen::JsValue::NULL, "", Some(&url));
        }
    }
}

impl App {
    pub(crate) fn new(cc: &eframe::CreationContext<'_>) -> Self {
        crate::slides::install(&cc.egui_ctx);

        let render_state = cc.wgpu_render_state.clone();
        let default_texture_resolution = TextureResolution::R2048;

        if let Some(ref rs) = render_state {
            let gpu = GpuResources::new(&rs.device, &rs.queue, rs.target_format);
            rs.renderer.write().callback_resources.insert(gpu);
        }

        let builtin_texture = Arc::new(load_earth_texture());
        #[cfg(not(target_arch = "wasm32"))]
        let (tle_fetch_tx, tle_fetch_rx) = mpsc::channel();

        if let Some(ref rs) = render_state {
            let builtin_key = (
                CelestialBody::Earth,
                Skin::Default,
                default_texture_resolution,
            );
            let mut wr = rs.renderer.write();
            if let Some(gpu) = wr.callback_resources.get_mut::<GpuResources>() {
                gpu.upload_texture(&rs.device, &rs.queue, builtin_key, &builtin_texture);
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        let tile_diagnostics = crate::tile_diagnostics::Replay::from_env();
        #[cfg(not(target_arch = "wasm32"))]
        let tile_trace = tile_diagnostics.as_ref().map(|run| Arc::clone(&run.trace));
        #[allow(unused_mut)]
        let mut app = Self {
            dock_state: DockState::new(vec![0]),
            viewer: ViewerState {
                revisit: crate::revisit::Panel::default(),
                earth_observation: crate::earth_observation::Panel::default(),
                aoi_generator: crate::aoi::AoiGenerator::default(),
                tabs: vec![TabConfig::new("View 1".to_string())],
                camera_id_counter: 0,
                tab_counter: 1,
                planet_textures: {
                    let mut map = HashMap::new();
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let builtin_key = (
                            CelestialBody::Earth,
                            Skin::Default,
                            default_texture_resolution,
                        );
                        map.insert(builtin_key, builtin_texture.clone());
                    }
                    map
                },
                ring_textures: HashMap::new(),
                cloud_textures: HashMap::new(),
                planet_image_handles: HashMap::new(),
                texture_resolution: default_texture_resolution,
                last_rotation: None,
                earth_resolution: 512,
                last_resolution: 0,
                texture_load_state: TextureLoadState::Loaded(builtin_texture),
                pending_body: None,
                #[cfg(target_arch = "wasm32")]
                pending_planet_texture_fetches: std::collections::HashSet::new(),
                tle_isl_cache: HashMap::new(),
                dark_mode: true,
                show_info: false,
                real_time: 0.0,
                start_timestamp: Utc::now(),
                show_side_panel: true,
                pending_add_tab: None,
                current_gmst: 0.0,
                auto_cycle_tabs: false,
                auto_hide_tab_bar: false,
                ui_visible: true,
                cycle_interval: 5.0,
                last_cycle_time: 0.0,
                slideshow_mode: false,
                show_tab_info: false,
                slideshow_fade_alpha: 1.0,
                #[cfg(not(target_arch = "wasm32"))]
                show_borders: false,
                #[cfg(not(target_arch = "wasm32"))]
                show_cities: false,
                active_tab_idx: 0,
                prev_active_tab_idx: 0,
                command_mode: false,
                command_buffer: String::new(),
                last_pointer_pos: None,
                last_pointer_move_time: 0.0,
                #[cfg(not(target_arch = "wasm32"))]
                geo_data: GeoLoadState::NotLoaded,
                #[cfg(not(target_arch = "wasm32"))]
                geo_fetch_rx: None,
                dragging_place: None,
                context_menu: None,
                editing_place: None,
                night_texture: None,
                star_texture: None,
                milky_way_texture: None,
                night_texture_loading: false,
                star_texture_loading: false,
                milky_way_texture_loading: false,
                cloud_texture_loading: false,
                render_state,
                #[cfg(not(target_arch = "wasm32"))]
                tle_fetch_tx,
                #[cfg(not(target_arch = "wasm32"))]
                tle_fetch_rx,
                #[cfg(not(target_arch = "wasm32"))]
                tile_overlay: {
                    let (fetch_tx, fetch_rx) = mpsc::channel::<TileFetchRequest>();
                    let (result_tx, result_rx) = mpsc::channel::<TileFetchResult>();
                    let disk_cache_dir = dirs_cache().join("leo-viz").join("tiles");
                    let _ = std::fs::create_dir_all(&disk_cache_dir);

                    let fetch_generation =
                        std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
                    let fetch_rx = std::sync::Arc::new(std::sync::Mutex::new(fetch_rx));
                    for _ in 0..4 {
                        let rx = fetch_rx.clone();
                        let tx = result_tx.clone();
                        let gen = fetch_generation.clone();
                        std::thread::spawn(move || {
                            let agent = ureq::AgentBuilder::new()
                                .timeout(std::time::Duration::from_secs(8))
                                .build();
                            loop {
                                let msg = {
                                    let lock = rx.lock().unwrap();
                                    lock.recv()
                                };
                                let request = match msg {
                                    Ok(m) => m,
                                    Err(_) => break,
                                };
                                let TileFetchRequest { ref trace, .. } = request;
                                if let Some(trace) = &trace {
                                    trace.started();
                                }
                                if request.is_stale(gen.load(std::sync::atomic::Ordering::Relaxed))
                                {
                                    if let Some(trace) = &trace {
                                        trace.record("cancelled", serde_json::json!({}));
                                    }
                                    let _ = tx.send(TileFetchResult::empty(&request));
                                    continue;
                                }
                                let _ = tx.send(fetch_tile(&request, &agent));
                            }
                        });
                    }

                    TileOverlayState {
                        enabled: true,
                        tile_tree: TileQuadTree::new(4096),
                        disk_cache_dir,
                        detail_texture: None,
                        fetch_tx,
                        result_rx,
                        last_zoom: 0,
                        fetch_generation: fetch_generation.clone(),
                        generation: 0,
                        tile_x_origin: 0,
                        pending_tiles: HashSet::new(),
                        missing_tiles: HashMap::new(),
                        needed_tiles: Vec::new(),
                        dirty: false,
                        base_fetched: false,
                        atlas: DetailAtlas::default(),
                        diagnostics: tile_trace,
                    }
                },
                #[cfg(target_arch = "wasm32")]
                tile_overlay: TileOverlayState::new_browser(),
                view_width: 800.0,
                view_height: 600.0,
                solar_system_handles: HashMap::new(),
                planet_sizes_handles: HashMap::new(),
                slide_textures: HashMap::new(),
                slide_texture_preloads: std::collections::HashSet::new(),
                slide_preload_started: false,
                full_presentation_preload: false,
                slide_texture_size: None,
                ss_last_render_instant: None,
                planet_sizes_t: 0.0,
                planet_sizes_auto_zoom: false,
                planet_sizes_zoom_duration: 30.0,
                planet_sizes_stay_duration: 3.0,
                planet_sizes_auto_time: 0.0,
                planet_sizes_enabled: CelestialBody::ALL.iter().copied().collect(),
                ss_auto_zoom: false,
                ss_auto_zoom_duration: 30.0,
                ss_auto_zoom_stay: 3.0,
                ss_auto_zoom_time: 0.0,
                asteroid_sprite: None,
                asteroid_state: crate::solar_system::AsteroidLoadState::NotLoaded,
                #[cfg(not(target_arch = "wasm32"))]
                asteroid_rx: None,
                hohmann: crate::solar_system::HohmannState::default(),
                conjunction_body_a: CelestialBody::Earth,
                conjunction_body_b: CelestialBody::Mars,
                opposition_body_a: CelestialBody::Earth,
                opposition_body_b: CelestialBody::Mars,
                alignment_planets: [true; 8],
                alignment_search_years: 1000.0,
                #[cfg(target_arch = "wasm32")]
                last_url_hash: String::new(),
                moon_image_handles: HashMap::new(),
                editing_tab: None,
            },
            first_frame: true,
            simulation_ui: crate::simulation_ui::SimulationUi::default(),
            frame_profiler_enabled: std::env::var_os("LEO_VIZ_FRAME_PROF").is_some(),
            frame_profiler_threshold_ms: std::env::var("LEO_VIZ_FRAME_PROF_THRESHOLD_MS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(12.0),
            last_update_instant: None,
            last_update_gap_ms: None,
            max_fps: std::env::var("LEO_VIZ_MAX_FPS")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| *v > 0.0),
            max_animation_dt: std::env::var("LEO_VIZ_MAX_ANIMATION_DT_MS")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| *v > 0.0)
                .map(|v| v / 1000.0),
            #[cfg(not(target_arch = "wasm32"))]
            frame_pacer: FramePacer::new(),
            #[cfg(not(target_arch = "wasm32"))]
            tile_diagnostics,
            #[cfg(not(target_arch = "wasm32"))]
            pushbroom_images: crate::pushbroom_image::Cameras::default(),
        };

        {
            let gmst = greenwich_mean_sidereal_time(app.viewer.start_timestamp);
            app.viewer.current_gmst = gmst;
            let body_rot = body_rotation_angle(CelestialBody::Earth, 0.0, gmst);
            app.viewer.tabs[0].settings.rotation = crate::math::lat_lon_to_matrix(0.0, body_rot);
        }

        #[cfg(target_arch = "wasm32")]
        {
            let loc = web_sys::window().and_then(|w| Some(w.location()));
            let hash = loc.as_ref().and_then(|l| l.hash().ok()).unwrap_or_default();

            if matches!(web_requested_route(), Some("demo")) {
                app.setup_demo();
                replace_web_route("demo");
            } else if matches!(web_requested_route(), Some("presentation")) {
                app.setup_presentation(crate::demo::Presentation::SpaceCoMP, &cc.egui_ctx);
                replace_web_route("presentation");
            } else if hash.starts_with("#c=") {
                use crate::config::ShareableConfig;
                if let Some(cfg) = ShareableConfig::from_url_hash(&hash) {
                    cfg.apply_to_planet(&mut app.viewer.tabs[0].planets[0]);
                }
            }
            app.viewer.last_url_hash = String::new();
        }

        app
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl App {
    fn publish_bridge_state(&mut self) {
        use crate::bridge::VisibleSat;
        const MIN_ELEVATION_DEG: f64 = 5.0;
        const MAX_VISIBLE: usize = 32;

        let dt = 1.0_f64;
        for tab in &self.viewer.tabs {
            for planet in &tab.planets {
                let body = planet.celestial_body;
                let planet_radius = body.radius_km();
                for cons in &planet.constellations {
                    let Some(cfs) = cons.cfs.as_ref() else {
                        continue;
                    };
                    let Ok(mut cfs) = cfs.lock() else { continue };
                    let wc = cons.constellation(
                        planet_radius,
                        body.mu(),
                        body.j2(),
                        body.equatorial_radius_km(),
                    );
                    let sim_time = tab.settings.time;
                    let sats = wc.satellite_positions(sim_time);
                    let sats_next = wc.satellite_positions(sim_time + dt);
                    cfs.server_mut()
                        .publish_tick(sim_time, &sats, &sats_next, dt);
                    let _events = cfs.drain_events();

                    if !cfs.launched_stations.is_empty() {
                        let sim_dt = self.viewer.start_timestamp
                            + chrono::Duration::milliseconds((sim_time * 1000.0) as i64);
                        let gmst = greenwich_mean_sidereal_time(sim_dt);
                        let body_rot = body_rotation_angle(body, sim_time, gmst);
                        let sats_per_plane = cons.sats_per_plane;
                        let stations = cfs.launched_stations.clone();
                        for station in &stations {
                            let gs_xyz = crate::pass::gs_eci_position(
                                station.lat_deg,
                                station.lon_deg,
                                planet_radius,
                                body_rot,
                            );
                            let mut visible: Vec<(f64, VisibleSat)> = Vec::new();
                            for s in sats.iter() {
                                let elev =
                                    crate::pass::elevation_from_ground(gs_xyz, [s.x, s.y, s.z]);
                                if elev >= MIN_ELEVATION_DEG {
                                    visible.push((
                                        elev,
                                        VisibleSat {
                                            orb: s.plane as u8,
                                            sat: s.sat_index as u8,
                                        },
                                    ));
                                }
                            }
                            visible.sort_by(|a, b| {
                                b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            let visible_list: Vec<VisibleSat> = visible
                                .into_iter()
                                .take(MAX_VISIBLE)
                                .map(|(_, v)| v)
                                .collect();
                            let _ = sats_per_plane;
                            // Predicted seconds until the next AOS. 0
                            // when something is visible right now;
                            // otherwise we propagate the constellation
                            // forward in coarse steps until any sat
                            // clears the elevation mask. Cap the search
                            // at one orbital period (~6000s for LEO,
                            // generous for any planet); u32::MAX means
                            // "no AOS predicted in horizon".
                            let next_aos_secs: u32 = if !visible_list.is_empty() {
                                0
                            } else {
                                const STEP_SECS: u32 = 30;
                                const HORIZON_SECS: u32 = 6000;
                                let mut found = u32::MAX;
                                let mut t_off: u32 = STEP_SECS;
                                while t_off <= HORIZON_SECS {
                                    let t_future = sim_time + t_off as f64;
                                    let sim_dt_future = self.viewer.start_timestamp
                                        + chrono::Duration::milliseconds(
                                            (t_future * 1000.0) as i64,
                                        );
                                    let gmst_f = greenwich_mean_sidereal_time(sim_dt_future);
                                    let body_rot_f = body_rotation_angle(body, t_future, gmst_f);
                                    let gs_xyz_f = crate::pass::gs_eci_position(
                                        station.lat_deg,
                                        station.lon_deg,
                                        planet_radius,
                                        body_rot_f,
                                    );
                                    let sats_f = wc.satellite_positions(t_future);
                                    let mut any_vis = false;
                                    for s in sats_f.iter() {
                                        let elev_f = crate::pass::elevation_from_ground(
                                            gs_xyz_f,
                                            [s.x, s.y, s.z],
                                        );
                                        if elev_f >= MIN_ELEVATION_DEG {
                                            any_vis = true;
                                            break;
                                        }
                                    }
                                    if any_vis {
                                        found = t_off;
                                        break;
                                    }
                                    t_off += STEP_SECS;
                                }
                                found
                            };
                            cfs.server_mut().publish_ground_tick(
                                station.station_id as u32,
                                sim_time,
                                &visible_list,
                                next_aos_secs,
                            );
                        }
                    }
                }
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, _ui: &mut egui::Ui, _frame: &mut eframe::Frame) {}

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.viewer.aoi_generator.jobs.poll_capture(ctx);
        // Fast-forward owns a frozen capture session and needs no orbital scene,
        // overlays, renderer callbacks or preview physics until it completes.
        if self.viewer.aoi_generator.jobs.capture_fast_forward_ui(ctx) {
            return;
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let interactive = ctx.input(|i| {
                i.pointer.any_down()
                    || i.pointer.delta().length_sq() > 0.0
                    || i.smooth_scroll_delta.length_sq() > 0.0
            });
            self.frame_pacer.wait(interactive);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let refresh_animation_dt = self.frame_pacer.animation_frame_dt();
        #[cfg(target_arch = "wasm32")]
        let refresh_animation_dt = None;

        let profile_frame = self.frame_profiler_enabled;
        let frame_start = web_time::Instant::now();
        if profile_frame {
            if let Some(prev) = self.last_update_instant {
                let gap_ms = frame_start.duration_since(prev).as_secs_f64() * 1000.0;
                self.last_update_gap_ms = Some(gap_ms);
            }
            self.last_update_instant = Some(frame_start);
        }
        let mut section_start = frame_start;
        let mut frame_sections: Vec<(&'static str, f64)> = Vec::new();
        macro_rules! mark_frame {
            ($name:literal) => {
                if profile_frame {
                    let now = web_time::Instant::now();
                    frame_sections.push((
                        $name,
                        now.duration_since(section_start).as_secs_f64() * 1000.0,
                    ));
                    section_start = now;
                }
            };
        }

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(run) = &mut self.tile_diagnostics {
            run.before_frame(&mut self.viewer, ctx);
        }

        self.simulation_ui.show(ctx, &self.viewer);
        self.viewer.aoi_generator.poll(ctx);
        self.viewer.revisit.show(
            ctx,
            &self.viewer.tabs[self.viewer.active_tab_idx],
            self.viewer.start_timestamp,
        );
        let v = &mut self.viewer;
        crate::location_search::handle_shortcut(ctx, &mut v.tabs, v.active_tab_idx);

        let effective_dark_mode = v
            .presentation_uses_dark_mode_for_tab(v.active_tab_idx)
            .unwrap_or(v.dark_mode);
        ctx.set_visuals(if effective_dark_mode {
            let mut vis = egui::Visuals::dark();
            let black = egui::Color32::BLACK;
            vis.window_fill = black;
            vis.panel_fill = black;
            vis.extreme_bg_color = black;
            vis.faint_bg_color = egui::Color32::from_gray(15);
            vis
        } else {
            egui::Visuals::light()
        });

        ctx.options_mut(|o| o.input_options.max_click_dist = 1.0);

        let active_tab_idx = v.active_tab_idx;
        let presentation_loaded = v
            .tabs
            .iter()
            .any(|tab| tab.slides.is_some() || tab.presentation_slide_number.is_some());
        if presentation_loaded {
            if v.slide_preload_started {
                v.preload_presentation_slides(ctx);
            } else {
                v.slide_preload_started = true;
                ctx.request_repaint();
            }
        }

        let tex_res = v.texture_resolution;
        let active_tab_has_planets = v
            .tabs
            .get(active_tab_idx)
            .is_some_and(|tab| !tab.planets.is_empty());
        // In normal use, collect from all tabs so switching views does not
        // evict/reload planet textures. In presentation mode, however, most
        // tabs are SVG slides and only one live demo is visible; loading
        // textures for every hidden demo tab creates noticeable warmup stalls.
        let bodies_needed: Vec<(CelestialBody, Skin, TextureResolution)> = {
            let mut seen = std::collections::HashSet::new();
            let tabs: Vec<_> = if presentation_loaded {
                const PRELOAD_BEHIND_TABS: usize = 4;
                const PRELOAD_AHEAD_TABS: usize = 18;
                let start = active_tab_idx.saturating_sub(PRELOAD_BEHIND_TABS);
                let end = (active_tab_idx + PRELOAD_AHEAD_TABS + 1).min(v.tabs.len());
                v.tabs[start..end].iter().collect()
            } else {
                v.tabs.iter().collect()
            };
            tabs.into_iter()
                .flat_map(|tab| {
                    tab.planets
                        .iter()
                        .map(|p| (p.celestial_body, p.skin, tex_res))
                })
                .filter(|key| seen.insert(*key))
                .collect()
        };
        for planet in v.tabs.iter_mut().flat_map(|t| t.planets.iter_mut()) {
            if planet.abstract_colors_dirty {
                planet.abstract_colors_dirty = false;
                let key = (planet.celestial_body, planet.skin, tex_res);
                v.planet_textures.remove(&key);
                v.planet_image_handles.remove(&key);
            }
        }
        for (body, skin, _) in &bodies_needed {
            v.load_texture_for_body(*body, *skin, ctx);
        }

        #[cfg(not(target_arch = "wasm32"))]
        for body in CelestialBody::ALL {
            let key = (body, Skin::Default, TextureResolution::R512);
            if v.planet_textures.contains_key(&key) {
                continue;
            }
            if let Some(filename) = Skin::Default.filename(body, TextureResolution::R512) {
                if let Ok(bytes) = std::fs::read(crate::texture::asset_path(filename)) {
                    if let Ok(tex) = crate::texture::EarthTexture::from_bytes(&bytes) {
                        let tex = tex.downscale((tex.width / 512).max(1));
                        v.planet_textures.insert(key, std::sync::Arc::new(tex));
                    }
                }
            }
        }

        {
            let mut needed_moons: std::collections::HashSet<CelestialBody> =
                std::collections::HashSet::new();
            if let Some(tab) = v.tabs.get(active_tab_idx) {
                for planet in &tab.planets {
                    for &moon_body in &planet.enabled_moons {
                        needed_moons.insert(moon_body);
                    }
                }
            }
            v.moon_image_handles.retain(|b, _| needed_moons.contains(b));
            #[cfg(not(target_arch = "wasm32"))]
            let gpu_ok = v.render_state.is_some();
            for &moon_body in &needed_moons {
                if v.moon_image_handles.contains_key(&moon_body) {
                    continue;
                }
                let key = (moon_body, Skin::Default, TextureResolution::R512);
                #[cfg(not(target_arch = "wasm32"))]
                if gpu_ok {
                    let rs = v.render_state.as_ref().unwrap();
                    let mut wr = rs.renderer.write();
                    if let Some(gpu) = wr.callback_resources.get_mut::<GpuResources>() {
                        if let Some(tex) = v.planet_textures.get(&key) {
                            gpu.upload_texture(&rs.device, &rs.queue, key, tex);
                        }
                        let rot = Matrix3::identity();
                        let reqs = [crate::renderer::RttRequest {
                            key,
                            inv_rotation: rot,
                            flattening: moon_body.flattening(),
                            size: 64,
                            skip_rings: false,
                        }];
                        let batch = gpu.render_batch_to_images(&rs.device, &rs.queue, &reqs);
                        let image = match batch.into_iter().next() {
                            Some((_, img)) => img,
                            None => continue,
                        };
                        let handle = ctx.load_texture(
                            format!("moon_{:?}", moon_body),
                            image,
                            egui::TextureOptions::LINEAR,
                        );
                        v.moon_image_handles.insert(moon_body, handle);
                        continue;
                    }
                }
                if let Some(texture) = v.planet_textures.get(&key) {
                    let rot = Matrix3::identity();
                    let image = texture.render_sphere(64, &rot, moon_body.flattening());
                    let handle = ctx.load_texture(
                        format!("moon_{:?}", moon_body),
                        image,
                        egui::TextureOptions::LINEAR,
                    );
                    v.moon_image_handles.insert(moon_body, handle);
                }
            }
        }

        let (show_clouds, show_city_lights, show_stars) = v
            .tabs
            .get(active_tab_idx)
            .map(|t| {
                (
                    t.settings.show_clouds,
                    t.settings.show_city_lights,
                    t.settings.show_stars,
                )
            })
            .unwrap_or((false, false, false));

        if show_clouds {
            v.load_cloud_texture(ctx);
        }

        if show_city_lights {
            v.load_night_texture(ctx);
        }

        if show_stars {
            v.load_star_textures(ctx);
        }
        mark_frame!("texture-load");

        if let Some(ref rs) = v.render_state {
            let mut wr = rs.renderer.write();
            if let Some(gpu) = wr.callback_resources.get_mut::<GpuResources>() {
                for (body, skin, res) in &bodies_needed {
                    if let Some(tex) = v.planet_textures.get(&(*body, *skin, *res)) {
                        gpu.upload_texture(&rs.device, &rs.queue, (*body, *skin, *res), tex);
                    }
                }
                if show_clouds {
                    if let Some(cloud_tex) = v.cloud_textures.get(&tex_res) {
                        gpu.upload_cloud_texture(&rs.device, &rs.queue, tex_res, cloud_tex);
                    }
                }
                if show_city_lights {
                    if let Some(night_tex) = &v.night_texture {
                        gpu.upload_night_texture(&rs.device, &rs.queue, night_tex);
                    }
                }
                if show_stars {
                    if let Some(star_tex) = &v.star_texture {
                        gpu.upload_star_texture(&rs.device, &rs.queue, star_tex);
                    }
                    if let Some(mw_tex) = &v.milky_way_texture {
                        gpu.upload_milky_way_texture(&rs.device, &rs.queue, mw_tex);
                    }
                }
                for (body, ring_tex) in &v.ring_textures {
                    gpu.upload_ring_texture(&rs.device, &rs.queue, *body, ring_tex);
                }
                if !presentation_loaded || active_tab_has_planets {
                    gpu.evict_unused_textures(&bodies_needed);
                }
                let needs_map_texture = v.tabs.get(active_tab_idx)
                    .map(|t| {
                        // Tab-level projection is non-orthographic, or ANY planet
                        // has a per-planet override that isn't orthographic.
                        t.settings.planet_projection != crate::projection::ProjectionKind::Orthographic
                            || t.planets.iter().any(|p| matches!(p.projection_override, Some(pk) if pk != crate::projection::ProjectionKind::Orthographic))
                    })
                    .unwrap_or(false);
                if needs_map_texture {
                    for (body, skin, res) in &bodies_needed {
                        if let Some(tex) = v.planet_textures.get(&(*body, *skin, *res)) {
                            gpu.upload_map_texture(
                                &rs.device,
                                &rs.queue,
                                (*body, *skin, *res),
                                tex,
                            );
                        }
                    }
                }
            }
        }
        mark_frame!("gpu-upload");

        let bodies_set: std::collections::HashSet<_> = bodies_needed.iter().copied().collect();
        if !presentation_loaded || active_tab_has_planets {
            v.planet_textures.retain(|k, _| {
                bodies_set.contains(k) || (k.1 == Skin::Default && k.2 == TextureResolution::R512)
            });
            v.planet_image_handles.retain(|k, _| bodies_set.contains(k));
        }
        let body_set: std::collections::HashSet<CelestialBody> =
            bodies_needed.iter().map(|k| k.0).collect();
        if !presentation_loaded || active_tab_has_planets {
            v.ring_textures.retain(|b, _| body_set.contains(b));
        }

        #[cfg(not(target_arch = "wasm32"))]
        while let Ok((preset, result)) = v.tle_fetch_rx.try_recv() {
            for tab in &mut v.tabs {
                for planet in &mut tab.planets {
                    let auto_cluster = planet.auto_cluster_tle;
                    if let Some((_, state, shells)) = planet.tle_selections.get_mut(&preset) {
                        if matches!(state, TleLoadState::Loading) {
                            *state = match result.clone() {
                                Ok(satellites) => TleLoadState::Loaded { satellites },
                                Err(e) => TleLoadState::Failed(e),
                            };
                            if auto_cluster {
                                if let TleLoadState::Loaded { satellites } = state {
                                    *shells = Some(crate::tle::cluster_tle_shells(
                                        satellites,
                                        preset.color_index(),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let need_geo = v.show_borders || v.show_cities
                || v.tabs.iter().any(|t| {
                    t.settings.planet_projection != crate::projection::ProjectionKind::Orthographic
                        || t.planets.iter().any(|p| matches!(p.projection_override, Some(pk) if pk != crate::projection::ProjectionKind::Orthographic))
                });
            if need_geo && matches!(v.geo_data, GeoLoadState::NotLoaded) {
                let (tx, rx) = mpsc::channel();
                v.geo_fetch_rx = Some(rx);
                v.geo_data = GeoLoadState::Loading;
                std::thread::spawn(move || {
                    let _ = tx.send(load_geo_overlay());
                });
            }
            if let Some(ref rx) = v.geo_fetch_rx {
                if let Ok(result) = rx.try_recv() {
                    v.geo_data = match result {
                        Ok(data) => GeoLoadState::Loaded(data),
                        Err(_) => GeoLoadState::Failed,
                    };
                    v.geo_fetch_rx = None;
                }
            }
        }

        {
            while let Ok(result) = v.tile_overlay.result_rx.try_recv() {
                v.tile_overlay.pending_tiles.remove(&result.coord);
                if result.missing {
                    v.tile_overlay.remember_missing(result.coord);
                    v.tile_overlay
                        .queue_tile_request(result.coord, result.cancel_if_stale);
                }
                if !result.pixels.is_empty() {
                    #[cfg(not(target_arch = "wasm32"))]
                    let before = v.tile_overlay.tile_tree.tile_count;
                    #[cfg(not(target_arch = "wasm32"))]
                    let added = usize::from(!v.tile_overlay.tile_tree.has_tile(&result.coord));
                    v.tile_overlay.tile_tree.insert(
                        result.coord,
                        TileCacheEntry {
                            pixels: result.pixels,
                            width: result.width,
                            height: result.height,
                        },
                    );
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some(trace) = &v.tile_overlay.diagnostics {
                        let evicted =
                            (before + added).saturating_sub(v.tile_overlay.tile_tree.tile_count);
                        trace.record("received", serde_json::json!({"tile": result.coord}));
                        if evicted > 0 {
                            trace.record("ram_evicted", serde_json::json!({"count": evicted}));
                        }
                    }
                    v.tile_overlay.dirty = true;
                }
            }
        }

        if v.tile_overlay.enabled {
            if !v.tile_overlay.base_fetched {
                v.tile_overlay.base_fetched = true;
                for bz in 0u8..=3 {
                    let n = 1u32 << bz;
                    for bx in 0..n {
                        for by in 0..n {
                            let c = TileCoord {
                                x: bx,
                                y: by,
                                z: bz,
                            };
                            if !v.tile_overlay.tile_tree.has_tile(&c) {
                                v.tile_overlay.queue_tile(c);
                            }
                        }
                    }
                }
            }

            let has_earth = v
                .tabs
                .get(active_tab_idx)
                .map(|t| {
                    t.planets
                        .iter()
                        .any(|p| p.celestial_body == CelestialBody::Earth)
                })
                .unwrap_or(false);

            if has_earth {
                let (tile_rotation, tile_time, tile_zoom, tile_earth_fixed, map_view) = v
                    .tabs
                    .get(active_tab_idx)
                    .map(|t| {
                        let earth = t
                            .planets
                            .iter()
                            .find(|p| {
                                p.celestial_body == CelestialBody::Earth
                                    && p.location_search.camera.is_some()
                            })
                            .or_else(|| {
                                t.planets
                                    .iter()
                                    .find(|p| p.celestial_body == CelestialBody::Earth)
                            });
                        let camera = earth.and_then(|p| p.location_search.camera);
                        let map_view = earth.and_then(|p| {
                            let projection = p
                                .projection_override
                                .unwrap_or(t.settings.planet_projection);
                            if projection == crate::projection::ProjectionKind::Orthographic {
                                return None;
                            }
                            Some(
                                p.map_tile_view
                                    .as_ref()
                                    .filter(|view| view.projection == projection)
                                    .cloned()
                                    .unwrap_or_else(|| {
                                        let proj = projection.instance();
                                        let (xmin, xmax) = proj.x_range();
                                        let (ymin, ymax) = proj.y_range();
                                        crate::tile::MapTileView::new(
                                            projection,
                                            [xmin, xmax, ymin, ymax],
                                            [v.view_width, v.view_height].map(|size| {
                                                (size * ctx.pixels_per_point()).max(1.0) as u32
                                            }),
                                        )
                                    }),
                            )
                        });
                        (
                            camera.map_or(t.settings.rotation, |c| c.rotation),
                            t.settings.time,
                            camera.map_or(t.settings.zoom, |c| c.zoom),
                            camera.is_some() || t.settings.earth_fixed_camera,
                            map_view,
                        )
                    })
                    .unwrap_or((Matrix3::identity(), 0.0, 1.0, false, None));
                let surface_rotation = if tile_earth_fixed {
                    tile_rotation
                } else {
                    let body_rot =
                        body_rotation_angle(CelestialBody::Earth, tile_time, v.current_gmst);
                    let (cb, sb) = (body_rot.cos(), body_rot.sin());
                    let body_mat = Matrix3::new(cb, 0.0, sb, 0.0, 1.0, 0.0, -sb, 0.0, cb);
                    tile_rotation * body_mat
                };
                let view_scale = tile_zoom / 1.15;
                let aspect = (v.view_width / v.view_height.max(1.0)) as f64;
                let inv_rot = surface_rotation.transpose();
                let b = 1.0 - CelestialBody::Earth.flattening();
                let b2 = b * b;
                let screen_to_lonlat = |sx: f64, sy: f64| -> Option<(f64, f64)> {
                    let cx = sx * aspect / view_scale;
                    let cy = sy / view_scale;
                    let o = inv_rot * nalgebra::Vector3::new(cx, cy, 0.0);
                    let d = inv_rot * nalgebra::Vector3::new(0.0, 0.0, -1.0);
                    let a_coef = d.x * d.x + d.y * d.y / b2 + d.z * d.z;
                    let b_coef = 2.0 * (o.x * d.x + o.y * d.y / b2 + o.z * d.z);
                    let c_coef = o.x * o.x + o.y * o.y / b2 + o.z * o.z - 1.0;
                    let disc = b_coef * b_coef - 4.0 * a_coef * c_coef;
                    if disc < 0.0 {
                        return None;
                    }
                    let t = (-b_coef - disc.sqrt()) / (2.0 * a_coef);
                    let wp = o + t * d;
                    let lat = (wp.y / b).clamp(-1.0, 1.0).asin();
                    let lon = (-wp.z).atan2(wp.x);
                    Some((lon.to_degrees(), lat.to_degrees()))
                };
                let mut samples: Vec<(f64, f64)> = vec![
                    (-1.0, -1.0),
                    (0.0, -1.0),
                    (1.0, -1.0),
                    (-1.0, 0.0),
                    (0.0, 0.0),
                    (1.0, 0.0),
                    (-1.0, 1.0),
                    (0.0, 1.0),
                    (1.0, 1.0),
                    (-0.7, -0.7),
                    (0.7, -0.7),
                    (-0.7, 0.7),
                    (0.7, 0.7),
                ];
                let globe_rx = view_scale / aspect;
                let globe_ry = view_scale;
                if globe_rx < 1.0 || globe_ry < 1.0 {
                    for i in 0..24 {
                        let a = i as f64 * PI * 2.0 / 24.0;
                        let sx = a.cos() * globe_rx.min(1.0) * 0.95;
                        let sy = a.sin() * globe_ry.min(1.0) * 0.95;
                        samples.push((sx, sy));
                    }
                }
                let sample_pts: Vec<(f64, f64)> = samples
                    .iter()
                    .filter_map(|&(sx, sy)| screen_to_lonlat(sx, sy))
                    .collect();
                let (sample_pts, tile_zoom) = map_view
                    .map(|view| (view.samples, view.camera_zoom))
                    .unwrap_or((sample_pts, tile_zoom));
                if !sample_pts.is_empty() {
                    let (sin_sum, cos_sum) =
                        sample_pts.iter().fold((0.0, 0.0), |(s, c), &(lon, _)| {
                            let r = lon.to_radians();
                            (s + r.sin(), c + r.cos())
                        });
                    let center_lon_avg = sin_sum.atan2(cos_sum).to_degrees();
                    let mut min_lon = f64::MAX;
                    let mut max_lon = f64::MIN;
                    let mut min_lat = f64::MAX;
                    let mut max_lat = f64::MIN;
                    for &(lon, lat) in &sample_pts {
                        let mut dlon = lon - center_lon_avg;
                        if dlon > 180.0 {
                            dlon -= 360.0;
                        }
                        if dlon < -180.0 {
                            dlon += 360.0;
                        }
                        let adjusted_lon = center_lon_avg + dlon;
                        if adjusted_lon < min_lon {
                            min_lon = adjusted_lon;
                        }
                        if adjusted_lon > max_lon {
                            max_lon = adjusted_lon;
                        }
                        if lat < min_lat {
                            min_lat = lat;
                        }
                        if lat > max_lat {
                            max_lat = lat;
                        }
                    }
                    let margin = 1.5;
                    let lon_center = (min_lon + max_lon) / 2.0;
                    let lat_center = (min_lat + max_lat) / 2.0;
                    let detail_zoom = stable_tile_zoom(tile_zoom, v.tile_overlay.last_zoom).max(2);
                    let tile_deg = 360.0 / (1u64 << detail_zoom) as f64;
                    let min_half = tile_deg * 3.0;
                    let lon_half = ((max_lon - min_lon) / 2.0 * margin).max(min_half);
                    let lat_half = ((max_lat - min_lat) / 2.0 * margin).max(min_half);
                    min_lon = lon_center - lon_half;
                    max_lon = lon_center + lon_half;
                    min_lat = (lat_center - lat_half).max(-85.0);
                    max_lat = (lat_center + lat_half).min(85.0);
                    let lon_span = max_lon - min_lon;

                    let mut tile_zoom = detail_zoom;
                    let max_dimension = v
                        .render_state
                        .as_ref()
                        .map_or(8192, |rs| rs.device.limits().max_texture_dimension_2d);
                    let (needed, x_origin) = loop {
                        let n = 1u32 << tile_zoom;
                        let tl = lon_lat_to_tile(min_lon, max_lat, tile_zoom);
                        let br = lon_lat_to_tile(max_lon, min_lat, tile_zoom);
                        let tile_width_deg = 360.0 / n as f64;
                        let full_lon = lon_span >= 360.0 - tile_width_deg;
                        let (x_count, x_org) = if full_lon {
                            (n, 0u32)
                        } else if tl.x <= br.x {
                            (br.x - tl.x + 1, tl.x)
                        } else {
                            ((n - tl.x) + br.x + 1, tl.x)
                        };
                        let y_min = tl.y.min(br.y);
                        let y_max = tl.y.max(br.y);
                        let y_count = y_max - y_min + 1;
                        let total = x_count as usize * y_count as usize;
                        if (total <= 256
                            && x_count * crate::tile::TILE_SIZE <= max_dimension
                            && y_count * crate::tile::TILE_SIZE <= max_dimension)
                            || tile_zoom <= 2
                        {
                            let x_range_v: Vec<u32> =
                                (0..x_count).map(|offset| (x_org + offset) % n).collect();
                            let mut tiles = Vec::with_capacity(total);
                            for &tx in &x_range_v {
                                for ty in y_min..=y_max {
                                    tiles.push(TileCoord {
                                        x: tx,
                                        y: ty,
                                        z: tile_zoom,
                                    });
                                }
                            }
                            let cx = x_range_v.iter().map(|&x| x as f64).sum::<f64>()
                                / x_range_v.len() as f64;
                            let cy = (y_min as f64 + y_max as f64) / 2.0;
                            tiles.sort_by(|a, b| {
                                let da = (a.x as f64 - cx).powi(2) + (a.y as f64 - cy).powi(2);
                                let db = (b.x as f64 - cx).powi(2) + (b.y as f64 - cy).powi(2);
                                da.partial_cmp(&db).unwrap()
                            });
                            break (tiles, x_org);
                        }
                        tile_zoom -= 1;
                    };

                    let bounds_changed = v.tile_overlay.last_zoom != tile_zoom
                        || v.tile_overlay.needed_tiles != needed;

                    if bounds_changed && !needed.is_empty() {
                        #[cfg(not(target_arch = "wasm32"))]
                        if let Some(trace) = &v.tile_overlay.diagnostics {
                            trace.record("selection", serde_json::json!({
                                "layout": AtlasLayout::new(&needed, x_origin),
                                "needed": needed.len(),
                                "ram_hits": needed.iter().filter(|c| v.tile_overlay.tile_tree.has_tile(c)).count(),
                                "pending_hits": needed.iter().filter(|c| v.tile_overlay.pending_tiles.contains(c)).count(),
                            }));
                        }
                        let mut keep_set: HashSet<TileCoord> = needed.iter().copied().collect();
                        for coord in &needed {
                            keep_set.extend(std::iter::successors(coord.parent(), |c| c.parent()));
                        }
                        let stale_count = v
                            .tile_overlay
                            .pending_tiles
                            .iter()
                            .filter(|c| !keep_set.contains(c))
                            .count();
                        if stale_count > 8 {
                            v.tile_overlay.generation = v.tile_overlay.generation.wrapping_add(1);
                            v.tile_overlay.fetch_generation.store(
                                v.tile_overlay.generation,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                        }
                        v.tile_overlay.last_zoom = tile_zoom;
                        v.tile_overlay.tile_x_origin = x_origin;
                        v.tile_overlay.needed_tiles = needed.clone();
                        v.tile_overlay.dirty = true;
                        v.tile_overlay
                            .pending_tiles
                            .retain(|c| keep_set.contains(c));

                        for coord in &needed {
                            if !v.tile_overlay.tile_tree.has_tile(coord)
                                && !v.tile_overlay.pending_tiles.contains(coord)
                            {
                                v.tile_overlay.queue_tile(*coord);
                            }
                            for step in &[2u8, 4] {
                                if coord.z > *step + 3 {
                                    let az = coord.z - step;
                                    let ac = TileCoord {
                                        x: coord.x >> step,
                                        y: coord.y >> step,
                                        z: az,
                                    };
                                    if !v.tile_overlay.tile_tree.has_tile(&ac)
                                        && !v.tile_overlay.pending_tiles.contains(&ac)
                                    {
                                        v.tile_overlay.queue_tile(ac);
                                    }
                                }
                            }
                        }
                    }

                    let fading = v
                        .tile_overlay
                        .detail_texture
                        .as_ref()
                        .is_some_and(|detail| detail.blend() < 1.0);
                    if fading {
                        ctx.request_repaint();
                    }
                    if v.tile_overlay.dirty && !v.tile_overlay.needed_tiles.is_empty() && !fading {
                        if let Some(ref rs) = v.render_state {
                            let mut wr = rs.renderer.write();
                            if let Some(gpu) = wr.callback_resources.get_mut::<GpuResources>() {
                                let overlay = &mut v.tile_overlay;
                                let layout =
                                    AtlasLayout::new(&overlay.needed_tiles, overlay.tile_x_origin);
                                let published = overlay.detail_texture.as_ref().map(|t| t.layout);
                                let layout_changed = overlay.atlas.layout != Some(layout);
                                let updating_current = published == Some(layout)
                                    && !gpu.detail_atlas_pending()
                                    && overlay.atlas.needs_updates(
                                        &mut overlay.tile_tree,
                                        &overlay.needed_tiles,
                                    );
                                // Preserve the displayed texture while preparing its replacement.
                                if layout_changed || updating_current {
                                    #[cfg(not(target_arch = "wasm32"))]
                                    let started = overlay
                                        .diagnostics
                                        .as_ref()
                                        .map(|_| std::time::Instant::now());
                                    gpu.move_detail_atlas(
                                        &rs.device,
                                        &rs.queue,
                                        overlay.atlas.layout,
                                        layout,
                                    );
                                    overlay.atlas.set_layout(layout);
                                    #[cfg(not(target_arch = "wasm32"))]
                                    if let Some(trace) = &overlay.diagnostics {
                                        trace.record("atlas_move", serde_json::json!({
                                            "layout": layout, "updating_current": updating_current,
                                            "elapsed_ms": started.unwrap().elapsed().as_secs_f64() * 1000.0,
                                        }));
                                    }
                                }
                                #[cfg(not(target_arch = "wasm32"))]
                                let upload_started = overlay
                                    .diagnostics
                                    .as_ref()
                                    .map(|_| std::time::Instant::now());
                                let mut writer = gpu.detail_atlas_writer(
                                    &rs.device,
                                    &rs.queue,
                                    &overlay.needed_tiles,
                                );
                                overlay.dirty = overlay.atlas.update_tiles(
                                    &mut overlay.tile_tree,
                                    &overlay.needed_tiles,
                                    &mut writer,
                                );
                                let _stats = writer.finish();
                                #[cfg(not(target_arch = "wasm32"))]
                                if let Some(trace) = &overlay.diagnostics {
                                    trace.record("atlas_upload", serde_json::json!({
                                        "tiles": _stats.uploaded_tiles,
                                        "bytes": _stats.uploaded_tiles * (crate::tile::TILE_SIZE as usize).pow(2) * 4,
                                        "gpu_reused_tiles": _stats.reused_tiles,
                                        "gpu_resampled_tiles": _stats.resampled_tiles,
                                        "gpu_evicted_tiles": _stats.evicted_tiles,
                                        "gpu_cached_tiles": _stats.cached_tiles,
                                        "elapsed_ms": upload_started.unwrap().elapsed().as_secs_f64() * 1000.0,
                                        "more_uploads": overlay.dirty, "covered": overlay.atlas.covers(&overlay.needed_tiles),
                                    }));
                                }
                                // Finish the staged refinement before starting another fade.
                                if gpu.detail_atlas_pending()
                                    && !overlay.dirty
                                    && overlay.atlas.covers(&overlay.needed_tiles)
                                {
                                    gpu.publish_detail_atlas();
                                    #[cfg(not(target_arch = "wasm32"))]
                                    if let Some(trace) = &overlay.diagnostics {
                                        trace.record(
                                            "published",
                                            serde_json::json!({"layout": layout}),
                                        );
                                    }
                                    let previous_bounds =
                                        overlay.detail_texture.as_ref().map(|t| t.bounds.clone());
                                    overlay.detail_texture = Some(DetailTexture {
                                        bounds: layout.bounds(),
                                        layout,
                                        previous_bounds,
                                        fade_started: web_time::Instant::now(),
                                    });
                                    ctx.request_repaint();
                                }
                                if overlay.dirty {
                                    ctx.request_repaint();
                                }
                            }
                        }
                    }
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        v.tile_overlay.start_browser_fetches(ctx);
        mark_frame!("tile-overlay");

        let real_dt = ctx.input(|i| i.stable_dt) as f64;
        let max_animation_dt = self
            .max_animation_dt
            .or(refresh_animation_dt)
            .unwrap_or(1.0 / 60.0);
        let animation_dt = real_dt.min(max_animation_dt);
        v.real_time += real_dt;
        if let Some(pos) = ctx.input(|i| i.pointer.hover_pos()) {
            let moved = v
                .last_pointer_pos
                .map_or(true, |last| last.distance(pos) > 1.0);
            if moved {
                v.last_pointer_pos = Some(pos);
                v.last_pointer_move_time = v.real_time;
            }
        }

        if let Some(max_fps) = self.max_fps {
            ctx.request_repaint_after(std::time::Duration::from_secs_f64(1.0 / max_fps));
        } else {
            ctx.request_repaint();
        }

        let dt = animation_dt;
        for (tab_idx, tab) in v.tabs.iter_mut().enumerate() {
            if presentation_loaded && tab_idx != active_tab_idx {
                continue;
            }
            if tab.settings.animate && tab.settings.auto_rotate {
                let angle = -tab.settings.auto_rotate_speed.to_radians() * dt;
                let lat = tab.settings.auto_rotate_axis_lat.to_radians();
                let lon = tab.settings.auto_rotate_axis_lon.to_radians();
                let ax = lat.sin() * lon.cos();
                let ay = lat.cos();
                let az = lat.sin() * lon.sin();
                let c = angle.cos();
                let s = angle.sin();
                let t = 1.0 - c;
                let rot = nalgebra::Matrix3::new(
                    t * ax * ax + c,
                    t * ax * ay - s * az,
                    t * ax * az + s * ay,
                    t * ax * ay + s * az,
                    t * ay * ay + c,
                    t * ay * az - s * ax,
                    t * ax * az - s * ay,
                    t * ay * az + s * ax,
                    t * az * az + c,
                );
                tab.settings.rotation = tab.settings.rotation * rot;
            }
            if tab.settings.auto_zoom {
                tab.settings.auto_zoom_time += dt;
                let dur = tab.settings.auto_zoom_duration;
                let cycle = dur * 2.0;
                let t_raw = (tab.settings.auto_zoom_time % cycle) / dur;
                let t = if t_raw <= 1.0 { t_raw } else { 2.0 - t_raw };
                let t_smooth = t.powf(3.0) / (t.powf(3.0) + (1.0 - t).clamp(1e-9, 1.0).powf(3.0));
                let min_zoom = 10000.0 / tab.settings.auto_zoom_max_alt;
                let max_zoom = 10000.0 / tab.settings.auto_zoom_min_alt;
                let log_min = min_zoom.ln();
                let log_max = max_zoom.ln();
                tab.settings.zoom = (log_max + (log_min - log_max) * t_smooth).exp();
            }
            let sim_seconds = if tab.settings.animate {
                tab.settings.time += dt * tab.settings.speed;
                dt * tab.settings.speed
            } else {
                0.0
            };
            if sim_seconds.abs() < 1e-9 {
                continue;
            }
            for planet in &mut tab.planets {
                let mu = planet.celestial_body.mu();
                let r_planet = planet.celestial_body.radius_km();
                for cons in &mut planet.constellations {
                    if cons.drag_enabled && cons.altitude_km > 0.0 {
                        let h = cons.altitude_km;
                        let r = r_planet + h;
                        let scale_height = 60.0;
                        let rho_ref = 2.8e-12;
                        let h_ref = 400.0;
                        let rho = rho_ref * ((h_ref - h) / scale_height).exp().min(1e6);
                        let v_ms = (mu / r).sqrt() * 1000.0;
                        let a_m = r * 1000.0;
                        let dh_ms = -rho * v_ms * a_m / cons.ballistic_coeff;
                        let dh_km = (dh_ms * sim_seconds / 1000.0).max(-h);
                        cons.altitude_km = (h + dh_km).max(50.0);
                    }
                    if cons.propagator == crate::config::Propagator::Numerical {
                        let j2_val = planet.celestial_body.j2();
                        let re = planet.celestial_body.equatorial_radius_km();
                        let current_time = tab.settings.time;
                        let config_hash = cons.orbital_config_hash();
                        let need_init = match &cons.numerical {
                            Some(ns) => {
                                ns.config_hash != config_hash
                                    || ns.sats.len() != cons.sats_per_plane * cons.num_planes
                            }
                            None => true,
                        };
                        if need_init {
                            let wc = cons.constellation(r_planet, mu, j2_val, re);
                            cons.numerical =
                                Some(wc.initialize_numerical_state(current_time, config_hash));
                        } else {
                            let ns = cons.numerical.as_mut().unwrap();
                            if !crate::walker::step_numerical_state(ns, sim_seconds, mu, j2_val, re)
                            {
                                let wc = cons.constellation(r_planet, mu, j2_val, re);
                                cons.numerical =
                                    Some(wc.initialize_numerical_state(current_time, config_hash));
                            }
                        }
                    } else if cons.numerical.is_some() {
                        cons.numerical = None;
                    }
                }
            }
        }
        mark_frame!("advance-tabs");

        if v.auto_cycle_tabs && v.tabs.len() > 1 {
            v.last_cycle_time += real_dt;
            let mut advance_tab = false;
            if v.slideshow_mode {
                const FADE_DUR: f64 = 0.5;
                let t = v.last_cycle_time;
                let interval = v.cycle_interval;
                if t < FADE_DUR {
                    v.slideshow_fade_alpha = (t / FADE_DUR) as f32;
                } else if t < interval {
                    v.slideshow_fade_alpha = 1.0;
                } else if t < interval + FADE_DUR {
                    v.slideshow_fade_alpha = (1.0 - (t - interval) / FADE_DUR) as f32;
                } else {
                    v.slideshow_fade_alpha = 0.0;
                    v.last_cycle_time = 0.0;
                    advance_tab = true;
                }
            } else if v.last_cycle_time >= v.cycle_interval {
                v.last_cycle_time = 0.0;
                advance_tab = true;
            }
            if advance_tab {
                let tab_data: Vec<(egui_dock::SurfaceIndex, egui_dock::NodeIndex, usize)> = self
                    .dock_state
                    .iter_all_tabs()
                    .map(|((s, n), &idx)| (s, n, idx))
                    .collect();
                if let Some(current_pos) = tab_data
                    .iter()
                    .position(|(_, _, idx)| *idx == active_tab_idx)
                {
                    let next_pos = (current_pos + 1) % tab_data.len();
                    let (surface, node, next_tab_idx) = tab_data[next_pos];
                    self.dock_state
                        .set_active_tab((surface, node, egui_dock::TabIndex(next_pos)));
                    if let Some(tab) = v.tabs.get_mut(next_tab_idx) {
                        tab.settings.auto_zoom_time = 0.0;
                        if let Some(rot) = tab.settings.initial_rotation {
                            tab.settings.rotation = rot;
                        }
                        for planet in &mut tab.planets {
                            if planet.kessler.enabled {
                                planet.kessler.debris.clear();
                                planet.kessler.collision_count = 0;
                                planet.kessler.collided_pairs.clear();
                            }
                        }
                    }
                    v.ss_auto_zoom_time = 0.0;
                    v.planet_sizes_auto_time = 0.0;
                }
            }
        }

        let tab_time = v
            .tabs
            .get(active_tab_idx)
            .map(|t| t.settings.time)
            .unwrap_or(0.0);
        let sim_time = v.start_timestamp + Duration::milliseconds((tab_time * 1000.0) as i64);
        let gmst = greenwich_mean_sidereal_time(sim_time);
        v.current_gmst = gmst;

        let new_follow_rotation: Option<Matrix3<f64>> = 'follow: {
            use crate::config::CameraMode;
            let Some(tab) = v.tabs.get(active_tab_idx) else {
                break 'follow None;
            };
            match tab.settings.camera_mode {
                CameraMode::Unlocked => break 'follow None,
                CameraMode::TrackSatellite => {
                    let Some(planet) = tab.planets.first() else {
                        break 'follow None;
                    };
                    let Some(cam) = planet.satellite_cameras.last() else {
                        break 'follow None;
                    };

                    let set_follow_rotation = |radial: Vector3<f64>, velocity_dir: Vector3<f64>| {
                        let z_axis = radial;
                        let vel_proj = velocity_dir - radial * velocity_dir.dot(&radial);
                        let y_axis = vel_proj.normalize();
                        let x_axis = y_axis.cross(&z_axis).normalize();
                        Matrix3::new(
                            x_axis.x, x_axis.y, x_axis.z, y_axis.x, y_axis.y, y_axis.z, z_axis.x,
                            z_axis.y, z_axis.z,
                        )
                    };

                    if cam.constellation_idx == usize::MAX {
                        let propagation_minutes =
                            v.start_timestamp.timestamp() as f64 / 60.0 + tab_time / 60.0;
                        for preset in TlePreset::ALL.iter() {
                            let Some((selected, state, _)) = planet.tle_selections.get(preset)
                            else {
                                continue;
                            };
                            if !*selected {
                                continue;
                            }
                            let TleLoadState::Loaded { satellites, .. } = state else {
                                continue;
                            };
                            let Some(sat) = satellites.get(cam.sat_index) else {
                                continue;
                            };
                            let minutes_since_epoch = propagation_minutes - sat.epoch_minutes;
                            let Ok(prediction) = sat
                                .constants
                                .propagate(sgp4::MinutesSinceEpoch(minutes_since_epoch))
                            else {
                                continue;
                            };
                            let radial = Vector3::new(
                                prediction.position[0],
                                prediction.position[2],
                                -prediction.position[1],
                            )
                            .normalize();
                            let velocity_dir = Vector3::new(
                                prediction.velocity[0],
                                prediction.velocity[2],
                                -prediction.velocity[1],
                            )
                            .normalize();
                            break 'follow Some(set_follow_rotation(radial, velocity_dir));
                        }
                        None
                    } else {
                        let Some(cons) = planet.constellations.get(cam.constellation_idx) else {
                            break 'follow None;
                        };
                        let wc = cons.constellation(
                            planet.celestial_body.radius_km(),
                            planet.celestial_body.mu(),
                            planet.celestial_body.j2(),
                            planet.celestial_body.equatorial_radius_km(),
                        );
                        let pos_now = wc.satellite_positions(tab_time);
                        let pos_next = wc.satellite_positions(tab_time + 0.1);
                        let Some(sat) = pos_now
                            .iter()
                            .find(|s| s.plane == cam.plane && s.sat_index == cam.sat_index)
                        else {
                            break 'follow None;
                        };
                        let Some(sat2) = pos_next
                            .iter()
                            .find(|s| s.plane == cam.plane && s.sat_index == cam.sat_index)
                        else {
                            break 'follow None;
                        };
                        let radial = Vector3::new(sat.x, sat.y, sat.z).normalize();
                        let velocity_dir =
                            Vector3::new(sat2.x - sat.x, sat2.y - sat.y, sat2.z - sat.z)
                                .normalize();
                        Some(set_follow_rotation(radial, velocity_dir))
                    }
                }
            }
        };
        if let Some(new_rot) = new_follow_rotation {
            if let Some(tab) = v.tabs.get_mut(active_tab_idx) {
                tab.settings.rotation = new_rot;
            }
        }
        mark_frame!("camera-follow");

        #[cfg(target_arch = "wasm32")]
        TEXTURE_RESULT.with(|cell| {
            let results: Vec<_> = cell.borrow_mut().drain(..).collect();
            for (key, result) in results {
                v.pending_planet_texture_fetches.remove(&key);
                match result {
                    Ok(mut texture) => {
                        if let Some(ref rs) = v.render_state {
                            let mut wr = rs.renderer.write();
                            if let Some(gpu) = wr.callback_resources.get_mut::<GpuResources>() {
                                gpu.invalidate_texture(key);
                                gpu.invalidate_map_texture(key);
                            }
                        }
                        let factor = key.2.downscale_factor(key.0, key.1);
                        if factor > 1 {
                            texture = texture.downscale(factor);
                        }
                        let texture = Arc::new(texture);
                        v.planet_textures.insert(key, texture.clone());
                        v.texture_load_state = TextureLoadState::Loaded(texture);
                        v.planet_image_handles.remove(&key);
                    }
                    Err(e) => {
                        v.texture_load_state = TextureLoadState::Failed(e);
                    }
                }
            }
        });

        #[cfg(target_arch = "wasm32")]
        {
            CLOUD_TEXTURE_RESULT.with(|cell| {
                if let Some((res, result)) = cell.borrow_mut().take() {
                    if let Ok(mut texture) = result {
                        let factor = res.downscale_factor(CelestialBody::Earth, Skin::Default);
                        if factor > 1 {
                            texture = texture.downscale(factor);
                        }
                        v.cloud_textures.insert(res, Arc::new(texture));
                    }
                    v.cloud_texture_loading = false;
                }
            });
            STAR_TEXTURE_RESULT.with(|cell| {
                if let Some(result) = cell.borrow_mut().take() {
                    if let Ok(texture) = result {
                        v.star_texture = Some(Arc::new(texture));
                    }
                    v.star_texture_loading = false;
                }
            });
            MILKY_WAY_TEXTURE_RESULT.with(|cell| {
                if let Some(result) = cell.borrow_mut().take() {
                    if let Ok(texture) = result {
                        v.milky_way_texture = Some(Arc::new(texture));
                    }
                    v.milky_way_texture_loading = false;
                }
            });
            NIGHT_TEXTURE_RESULT.with(|cell| {
                if let Some(result) = cell.borrow_mut().take() {
                    if let Ok(texture) = result {
                        v.night_texture = Some(Arc::new(texture));
                    }
                    v.night_texture_loading = false;
                }
            });
            TLE_FETCH_RESULT.with(|cell| {
                for (preset, result) in cell.borrow_mut().drain(..) {
                    for tab in &mut v.tabs {
                        for planet in &mut tab.planets {
                            let auto_cluster = planet.auto_cluster_tle;
                            if let Some((_, state, shells)) = planet.tle_selections.get_mut(&preset)
                            {
                                if matches!(state, TleLoadState::Loading) {
                                    *state = match result.clone() {
                                        Ok(satellites) => TleLoadState::Loaded { satellites },
                                        Err(e) => TleLoadState::Failed(e),
                                    };
                                    if auto_cluster {
                                        if let TleLoadState::Loaded { satellites } = state {
                                            *shells = Some(crate::tle::cluster_tle_shells(
                                                satellites,
                                                preset.color_index(),
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }

        if v.render_state.is_none() {
            let (tab_rotation, tab_time, tab_animate, tab_earth_fixed) = v
                .tabs
                .get(active_tab_idx)
                .map(|t| {
                    (
                        t.settings.rotation,
                        t.settings.time,
                        t.settings.animate,
                        t.settings.earth_fixed_camera,
                    )
                })
                .unwrap_or((Matrix3::identity(), 0.0, false, false));

            let rotation_changed = v.last_rotation.is_none_or(|r| r != tab_rotation);
            let resolution_changed = v.last_resolution != v.earth_resolution;
            let time_changed = tab_animate;

            for key in &bodies_needed {
                let texture_missing = !v.planet_image_handles.contains_key(key);
                let need_rerender =
                    rotation_changed || resolution_changed || texture_missing || time_changed;
                if need_rerender {
                    if let Some(texture) = v.planet_textures.get(key) {
                        let body_rotation = body_rotation_angle(key.0, tab_time, v.current_gmst);
                        let cos_a = body_rotation.cos();
                        let sin_a = body_rotation.sin();
                        let body_y_rotation =
                            Matrix3::new(cos_a, 0.0, sin_a, 0.0, 1.0, 0.0, -sin_a, 0.0, cos_a);
                        let body_combined = if tab_earth_fixed {
                            tab_rotation
                        } else {
                            tab_rotation * body_y_rotation
                        };
                        let flattening = key.0.flattening();
                        let render_size = key.2.cpu_render_size();
                        let image = texture.render_sphere(render_size, &body_combined, flattening);
                        let handle = ctx.load_texture(
                            format!("planet_{:?}_{:?}", key.0, key.1),
                            image,
                            egui::TextureOptions::LINEAR,
                        );
                        v.planet_image_handles.insert(*key, handle);
                    }
                }
            }
            if rotation_changed {
                v.last_rotation = Some(tab_rotation);
            }
            if resolution_changed {
                v.last_resolution = v.earth_resolution;
            }
        }
        mark_frame!("cpu-render");

        {
            let vm = v
                .tabs
                .get(active_tab_idx)
                .map(|t| t.settings.view_mode)
                .unwrap_or(crate::config::ViewMode::Planet);
            let show_ss = vm == crate::config::ViewMode::SolarSystem;
            let show_planet_sizes = vm == crate::config::ViewMode::PlanetSizes;
            if show_ss || show_planet_sizes {
                #[cfg(not(target_arch = "wasm32"))]
                for &body in &CelestialBody::ALL {
                    let key = (body, Skin::Default, TextureResolution::R512);
                    if !v.planet_textures.contains_key(&key) {
                        if let Some(filename) =
                            Skin::Default.filename(body, TextureResolution::R512)
                        {
                            if let Ok(bytes) = std::fs::read(crate::texture::asset_path(filename)) {
                                if let Ok(tex) = crate::texture::EarthTexture::from_bytes(&bytes) {
                                    v.planet_textures.insert(key, Arc::new(tex));
                                }
                            }
                        }
                    }
                    if body.ring_params().is_some() && !v.ring_textures.contains_key(&body) {
                        if let Some((ring_path, _, _)) = body.ring_params() {
                            if let Ok(ring_bytes) =
                                std::fs::read(crate::texture::asset_path(ring_path))
                            {
                                if let Ok(ring_tex) =
                                    crate::texture::RingTexture::from_bytes(&ring_bytes)
                                {
                                    v.ring_textures.insert(body, Arc::new(ring_tex));
                                }
                            }
                        }
                    }
                }

                #[cfg(target_arch = "wasm32")]
                for &body in &CelestialBody::ALL {
                    let key = (body, Skin::Default, TextureResolution::R512);
                    if v.planet_textures.contains_key(&key) {
                        continue;
                    }
                    if !v.pending_planet_texture_fetches.insert(key) {
                        continue;
                    }
                    let Some(filename) = Skin::Default.filename(body, TextureResolution::R512)
                    else {
                        continue;
                    };
                    let filename = filename.to_string();
                    let ctx = ctx.clone();
                    wasm_bindgen_futures::spawn_local(async move {
                        let result = crate::texture::fetch_texture(&filename).await;
                        crate::texture::TEXTURE_RESULT.with(|cell| {
                            cell.borrow_mut().push((key, result));
                        });
                        ctx.request_repaint();
                    });
                }

                if v.asteroid_sprite.is_none() {
                    let size = 16usize;
                    let center = size as f64 / 2.0;
                    let radius = center - 1.0;
                    let mut pixels = vec![egui::Color32::TRANSPARENT; size * size];
                    for py in 0..size {
                        for px in 0..size {
                            let dx = px as f64 - center;
                            let dy = py as f64 - center;
                            let dist = (dx * dx + dy * dy).sqrt();
                            if dist < radius {
                                let z = (radius * radius - dist * dist).sqrt() / radius;
                                let noise = ((px * 7 + py * 13) % 17) as f64 / 34.0;
                                let shade = (0.25 + 0.55 * z + noise * 0.2).clamp(0.0, 1.0);
                                let base = (140.0 * shade) as u8;
                                let r = base.saturating_add(((px * 3 + py * 5) % 11) as u8);
                                let g = base.saturating_add(((px * 5 + py * 3) % 9) as u8);
                                let b = base;
                                let edge = ((radius - dist) / 1.5).clamp(0.0, 1.0);
                                let alpha = (edge * 255.0) as u8;
                                pixels[py * size + px] =
                                    egui::Color32::from_rgba_unmultiplied(r, g, b, alpha);
                            }
                        }
                    }
                    let image = egui::ColorImage {
                        size: [size, size],
                        pixels,
                        source_size: egui::Vec2::ZERO,
                    };
                    v.asteroid_sprite = Some(ctx.load_texture(
                        "asteroid_sprite",
                        image,
                        egui::TextureOptions::LINEAR,
                    ));
                }

                let pending_bodies: Vec<CelestialBody> = {
                    let handles = if show_planet_sizes {
                        &v.planet_sizes_handles
                    } else {
                        &v.solar_system_handles
                    };
                    CelestialBody::ALL
                        .iter()
                        .copied()
                        .filter(|b| !handles.contains_key(b))
                        .collect()
                };
                let needs_render = !pending_bodies.is_empty();
                // Amortize the initial render burst across frames: each frame
                // renders at most one body, so the 14-body population cost is
                // spread over ~14 frames instead of producing a single spike.
                // Solar System and Planet Sizes don't rotate bodies, so the
                // cached image never needs re-rendering after first creation.
                let per_frame_cap: usize = 1;
                if needs_render {
                    ctx.request_repaint();
                    v.ss_last_render_instant = Some(web_time::Instant::now());
                    // For Planet Sizes, eagerly load the 2K source texture for every
                    // body so smaller planets (Haumea, Pluto, Makemake, etc.) don't
                    // render from the 512-px default, which is visibly pixelated
                    // once the body is stretched to the focused on-screen size.
                    // Load high-res source textures only for the bodies we
                    // are about to render this frame to avoid a large disk
                    // I/O burst on initial entry.
                    #[cfg(not(target_arch = "wasm32"))]
                    if show_planet_sizes {
                        for body in pending_bodies.iter().take(per_frame_cap).copied() {
                            let key = (body, Skin::Default, TextureResolution::R2048);
                            if v.planet_textures.contains_key(&key) {
                                continue;
                            }
                            if let Some(path) =
                                Skin::Default.filename(body, TextureResolution::R2048)
                            {
                                if let Ok(bytes) = std::fs::read(crate::texture::asset_path(path)) {
                                    if let Ok(tex) =
                                        crate::texture::EarthTexture::from_bytes(&bytes)
                                    {
                                        v.planet_textures.insert(key, std::sync::Arc::new(tex));
                                    }
                                }
                            }
                        }
                    }
                    let tilt = 30.0_f64.to_radians();
                    let cos_t = tilt.cos();
                    let sin_t = tilt.sin();
                    let tilt_mat =
                        Matrix3::new(1.0, 0.0, 0.0, 0.0, cos_t, -sin_t, 0.0, sin_t, cos_t);

                    let mut sorted_bodies: Vec<CelestialBody> = CelestialBody::ALL.to_vec();
                    sorted_bodies
                        .sort_by(|a, b| b.radius_km().partial_cmp(&a.radius_km()).unwrap());
                    let focus_idx =
                        (v.planet_sizes_t as usize).min(sorted_bodies.len().saturating_sub(1));
                    let focus_radius = sorted_bodies[focus_idx].radius_km();
                    // Planet Sizes view stretches planets to large on-screen sizes when
                    // zoomed in, so we need a higher render resolution than the solar
                    // system overview. The old 256-px cap produced a visibly pixelated
                    // Jupiter/Sun when focused on small bodies like Mercury.
                    let max_render = if show_planet_sizes { 1024 } else { 128 };

                    let gpu_ok = cfg!(not(target_arch = "wasm32")) && v.render_state.is_some();
                    if gpu_ok {
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let rs = v.render_state.as_ref().unwrap();
                            let mut wr = rs.renderer.write();
                            let gpu = wr.callback_resources.get_mut::<GpuResources>().unwrap();
                            // Prefer a higher-resolution source texture for the Planet
                            // Sizes view since the rendered sphere can fill much of
                            // the screen when zoomed in on the largest bodies.
                            let source_res = if show_planet_sizes {
                                let r2 = (
                                    CelestialBody::Earth,
                                    Skin::Default,
                                    TextureResolution::R2048,
                                );
                                if v.planet_textures.contains_key(&r2) {
                                    TextureResolution::R2048
                                } else {
                                    let r1 = (
                                        CelestialBody::Earth,
                                        Skin::Default,
                                        TextureResolution::R1024,
                                    );
                                    if v.planet_textures.contains_key(&r1) {
                                        TextureResolution::R1024
                                    } else {
                                        TextureResolution::R512
                                    }
                                }
                            } else {
                                TextureResolution::R512
                            };
                            for body in CelestialBody::ALL {
                                let key = (body, Skin::Default, source_res);
                                if let Some(tex) = v.planet_textures.get(&key) {
                                    gpu.upload_texture(&rs.device, &rs.queue, key, tex);
                                } else {
                                    // Fall back to 512 for bodies that haven't loaded at higher res yet.
                                    let fb_key = (body, Skin::Default, TextureResolution::R512);
                                    if let Some(tex) = v.planet_textures.get(&fb_key) {
                                        gpu.upload_texture(&rs.device, &rs.queue, fb_key, tex);
                                    }
                                }
                                if let Some(ring_tex) = v.ring_textures.get(&body) {
                                    gpu.upload_ring_texture(&rs.device, &rs.queue, body, ring_tex);
                                }
                            }
                            let mut requests = Vec::new();
                            for body in pending_bodies.iter().take(per_frame_cap).copied() {
                                let body_key_hi = (body, Skin::Default, source_res);
                                let key = if v.planet_textures.contains_key(&body_key_hi) {
                                    body_key_hi
                                } else {
                                    (body, Skin::Default, TextureResolution::R512)
                                };
                                let ratio = (body.radius_km() / focus_radius).min(1.0);
                                let body_max = if body == CelestialBody::Sun {
                                    max_render * 2
                                } else {
                                    max_render
                                };
                                // For Planet Sizes always render at full body_max so
                                // any body can be focused at high resolution. The
                                // ratio-based downsizing is only applied in the
                                // Solar System overview where bodies stay small on
                                // screen at all times.
                                let body_render_size = if show_planet_sizes {
                                    body_max
                                } else if ratio > 0.1 {
                                    body_max
                                } else {
                                    ((body_max as f64 * ratio * 10.0) as usize).clamp(64, body_max)
                                };
                                // Static rotation: 0 rotation + 30° tilt, so the
                                // cached image never depends on time and is rendered
                                // exactly once per body.
                                let body_rot = 30.0_f64.to_radians();
                                let cos_a = body_rot.cos();
                                let sin_a = body_rot.sin();
                                let y_rot = Matrix3::new(
                                    cos_a, 0.0, sin_a, 0.0, 1.0, 0.0, -sin_a, 0.0, cos_a,
                                );
                                let combined = tilt_mat * y_rot;
                                let inv_rotation = combined.transpose();
                                requests.push(crate::renderer::RttRequest {
                                    key,
                                    inv_rotation,
                                    flattening: body.flattening(),
                                    size: body_render_size,
                                    skip_rings: show_planet_sizes,
                                });
                            }
                            let images =
                                gpu.render_batch_to_images(&rs.device, &rs.queue, &requests);
                            for (body, image) in images {
                                let handles = if show_planet_sizes {
                                    &mut v.planet_sizes_handles
                                } else {
                                    &mut v.solar_system_handles
                                };
                                if let Some(handle) = handles.get_mut(&body) {
                                    handle.set(image, egui::TextureOptions::LINEAR);
                                } else {
                                    let label = if show_planet_sizes { "ps" } else { "ss" };
                                    let handle = ctx.load_texture(
                                        format!("{}_{:?}", label, body),
                                        image,
                                        egui::TextureOptions::LINEAR,
                                    );
                                    handles.insert(body, handle);
                                }
                            }
                        }
                    } else {
                        for body in pending_bodies.iter().take(per_frame_cap).copied() {
                            let key = (body, Skin::Default, TextureResolution::R512);
                            if let Some(texture) = v.planet_textures.get(&key) {
                                let ratio = (body.radius_km() / focus_radius).min(1.0);
                                let body_render_size = if show_planet_sizes {
                                    max_render
                                } else {
                                    ((max_render as f64 * ratio) as usize).clamp(32, max_render)
                                };
                                let body_rot = 30.0_f64.to_radians();
                                let cos_a = body_rot.cos();
                                let sin_a = body_rot.sin();
                                let y_rot = Matrix3::new(
                                    cos_a, 0.0, sin_a, 0.0, 1.0, 0.0, -sin_a, 0.0, cos_a,
                                );
                                let combined = tilt_mat * y_rot;
                                let ring_tex = if show_planet_sizes {
                                    None
                                } else {
                                    v.ring_textures.get(&body).map(|r| r.as_ref())
                                };
                                let image = texture.render_sphere_with_rings(
                                    body_render_size,
                                    &combined,
                                    body.flattening(),
                                    body,
                                    ring_tex,
                                );
                                let handles = if show_planet_sizes {
                                    &mut v.planet_sizes_handles
                                } else {
                                    &mut v.solar_system_handles
                                };
                                if let Some(handle) = handles.get_mut(&body) {
                                    handle.set(image, egui::TextureOptions::LINEAR);
                                } else {
                                    let label = if show_planet_sizes { "ps" } else { "ss" };
                                    let handle = ctx.load_texture(
                                        format!("{}_{:?}", label, body),
                                        image,
                                        egui::TextureOptions::LINEAR,
                                    );
                                    handles.insert(body, handle);
                                }
                            }
                        }
                    }
                }
            }
        }
        mark_frame!("view-assets");

        #[cfg(not(target_arch = "wasm32"))]
        {
            if matches!(
                v.asteroid_state,
                crate::solar_system::AsteroidLoadState::NotLoaded
            ) {
                v.asteroid_state = crate::solar_system::AsteroidLoadState::Loading;
                let (tx, rx) = mpsc::channel();
                v.asteroid_rx = Some(rx);
                std::thread::spawn(move || {
                    let _ = tx.send(crate::solar_system::fetch_asteroids());
                });
            }
            if let Some(rx) = &v.asteroid_rx {
                if let Ok(result) = rx.try_recv() {
                    match result {
                        Ok(data) => {
                            v.asteroid_state = crate::solar_system::AsteroidLoadState::Loaded(data)
                        }
                        Err(e) => {
                            v.asteroid_state = crate::solar_system::AsteroidLoadState::Failed(e)
                        }
                    }
                    v.asteroid_rx = None;
                }
            }
        }

        if self.viewer.show_info {
            egui::Window::new("Info")
                .order(egui::Order::Foreground)
                .open(&mut self.viewer.show_info)
                .default_width(1000.0)
                .show(ctx, |ui| {
                    crate::location_search::sources_ui(ui);
                    ui.separator();
                    egui::ScrollArea::both()
                        .id_salt("info_tables")
                        .max_height((ctx.content_rect().height() - 150.0).max(100.0))
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_min_width(1400.0);
                            ui.columns(3, |cols| {
                                cols[0].heading("Celestial Bodies");
                                let mut bodies: Vec<_> = CelestialBody::ALL.iter().collect();
                                bodies.sort_by(|a, b| {
                                    b.radius_km().partial_cmp(&a.radius_km()).unwrap()
                                });
                                egui::Grid::new("bodies_grid").striped(true).show(
                                    &mut cols[0],
                                    |ui| {
                                        ui.strong("Body");
                                        ui.strong("Radius (km)");
                                        ui.strong("mu (km\u{00b3}/s\u{00b2})");
                                        ui.strong("J2 (x10\u{207b}\u{00b3})");
                                        ui.strong("Rotation (h)");
                                        ui.end_row();
                                        for body in bodies {
                                            ui.label(body.label());
                                            ui.label(format!("{:.0}", body.radius_km()));
                                            ui.label(format!("{:.0}", body.mu()));
                                            ui.label(format!("{:.4}", body.j2() * 1000.0));
                                            let rot = body.rotation_period_hours();
                                            if rot.abs() > 100.0 {
                                                ui.label(format!("{:.0}", rot));
                                            } else {
                                                ui.label(format!("{:.1}", rot));
                                            }
                                            ui.end_row();
                                        }
                                    },
                                );

                                cols[0].add_space(10.0);
                                cols[0].heading("Walker Constellation");
                                cols[0].label("Notation: i:T/P/F");
                                egui::Grid::new("walker_grid").show(&mut cols[0], |ui| {
                                    ui.monospace("i");
                                    ui.label("Inclination (degrees from equator)");
                                    ui.end_row();
                                    ui.monospace("T");
                                    ui.label("Total number of satellites");
                                    ui.end_row();
                                    ui.monospace("P");
                                    ui.label("Number of orbital planes");
                                    ui.end_row();
                                    ui.monospace("F");
                                    ui.label("Phasing factor (0 to P-1)");
                                    ui.end_row();
                                });
                                cols[0].add_space(5.0);
                                cols[0].label("Types:");
                                cols[0].label("  Delta: 360\u{00b0} RAAN spread (co-rotating)");
                                cols[0].label("  Star: 180\u{00b0} RAAN spread (counter-rotating)");
                                cols[0].label("Phasing offset per plane:");
                                cols[0].monospace("  d = F x 360 / T");

                                cols[0].add_space(10.0);
                                cols[0].heading("Orbital Parameters");
                                egui::Grid::new("params_grid").show(&mut cols[0], |ui| {
                                    ui.monospace("RAAN0");
                                    ui.label("Right ascension of first plane");
                                    ui.end_row();
                                    ui.monospace("Delta");
                                    ui.label("RAAN spacing between planes");
                                    ui.end_row();
                                    ui.monospace("Ecc");
                                    ui.label("Eccentricity (0 = circular)");
                                    ui.end_row();
                                    ui.monospace("Omega");
                                    ui.label("Argument of periapsis");
                                    ui.end_row();
                                    ui.monospace("Drag");
                                    ui.label("Atmospheric drag coefficient");
                                    ui.end_row();
                                });

                                cols[1].heading("Orbital Mechanics");
                                cols[1].label("Orbital velocity:");
                                cols[1].monospace("  v = sqrt(mu / r)");
                                cols[1].label("Orbital period:");
                                cols[1].monospace("  T = 2pi sqrt(r^3 / mu)");
                                cols[1].label("One-way latency:");
                                cols[1].monospace("  t = distance / c");
                                cols[1].label("J2 RAAN precession:");
                                cols[1].monospace("  dO/dt = -1.5 J2 (Re/a)^2 n cos(i)");
                                cols[1].label("where Re = equatorial radius, a = semi-major axis,");
                                cols[1].label("n = mean motion, i = inclination.");

                                cols[1].add_space(10.0);
                                cols[1].heading("Satellite Constellations");
                                egui::Grid::new("constellations_grid").striped(true).show(
                                    &mut cols[1],
                                    |ui| {
                                        ui.strong("Name");
                                        ui.strong("Config");
                                        ui.strong("Alt");
                                        ui.strong("Inc");
                                        ui.end_row();
                                        ui.label("Starlink");
                                        ui.label("22x72");
                                        ui.label("550km");
                                        ui.label("53\u{00b0}");
                                        ui.end_row();
                                        ui.label("OneWeb");
                                        ui.label("49x36");
                                        ui.label("1200km");
                                        ui.label("87.9\u{00b0}");
                                        ui.end_row();
                                        ui.label("Iridium");
                                        ui.label("11x6");
                                        ui.label("780km");
                                        ui.label("86.4\u{00b0}");
                                        ui.end_row();
                                        ui.label("Kuiper");
                                        ui.label("34x34");
                                        ui.label("630km");
                                        ui.label("51.9\u{00b0}");
                                        ui.end_row();
                                        ui.label("Telesat");
                                        ui.label("13x6");
                                        ui.label("1015km");
                                        ui.label("99\u{00b0}");
                                        ui.end_row();
                                    },
                                );

                                cols[1].add_space(10.0);
                                cols[1].heading("Constants");
                                egui::Grid::new("constants_grid").show(&mut cols[1], |ui| {
                                    ui.monospace("mu");
                                    ui.label("Gravitational parameter = G x M");
                                    ui.end_row();
                                    ui.monospace("J2");
                                    ui.label("Oblateness coefficient");
                                    ui.end_row();
                                    ui.monospace("c");
                                    ui.label("Speed of light (299,792 km/s)");
                                    ui.end_row();
                                    ui.monospace("kB");
                                    ui.label("Boltzmann constant (1.381e-23 J/K)");
                                    ui.end_row();
                                });

                                cols[1].add_space(10.0);
                                cols[1].heading("ISL Link Budget");
                                cols[1].label(
                                    "Optical inter-satellite laser links. The hover tooltip",
                                );
                                cols[1].label(
                                    "shows the Shannon-Hartley capacity at the current link",
                                );
                                cols[1].label("distance using the parameters in the ISLs panel.");
                                cols[1].add_space(4.0);
                                cols[1].label("Shannon-Hartley capacity (bits/s):");
                                cols[1].monospace("  C = B log2(1 + SNR(d))");
                                cols[1].label("Signal-to-noise ratio at distance d:");
                                cols[1].monospace("  SNR(d) = P Gt Gr / (N FSPL(d))");
                                cols[1].label("Free-space path loss:");
                                cols[1].monospace("  FSPL(d) = (4 pi d / lambda)^2");
                                cols[1].label("Thermal noise power:");
                                cols[1].monospace("  N = kB Nt B");
                                cols[1].add_space(4.0);
                                egui::Grid::new("isl_params_grid").show(&mut cols[1], |ui| {
                                    ui.monospace("B");
                                    ui.label("Channel bandwidth (Hz) - hardware spectrum width");
                                    ui.end_row();
                                    ui.monospace("P");
                                    ui.label("Transmit power at the laser aperture (W)");
                                    ui.end_row();
                                    ui.monospace("Gt, Gr");
                                    ui.label("Tx/Rx antenna gain (linear from dBi)");
                                    ui.end_row();
                                    ui.monospace("Nt");
                                    ui.label("Receiver noise temperature (K)");
                                    ui.end_row();
                                    ui.monospace("lambda");
                                    ui.label("Laser wavelength (m)");
                                    ui.end_row();
                                    ui.monospace("d");
                                    ui.label("Link distance (m)");
                                    ui.end_row();
                                    ui.monospace("C");
                                    ui.label("Throughput - the actual bits/s, falls with d");
                                    ui.end_row();
                                });
                                cols[1]
                                    .label("B is constant per terminal; C is what falls off with");
                                cols[1].label(
                                    "distance via FSPL. Defaults reproduce SpaceCoMP Table II.",
                                );

                                cols[2].heading("Live TLE Data (CelesTrak)");
                                egui::ScrollArea::vertical().max_height(500.0).show(
                                    &mut cols[2],
                                    |ui| {
                                        for (cat, entries) in [
                                            (
                                                "Comms",
                                                vec![
                                                    (
                                                        "Starlink",
                                                        "SpaceX LEO broadband",
                                                        "Operational",
                                                    ),
                                                    ("OneWeb", "LEO broadband", "Operational"),
                                                    ("Kuiper", "Amazon LEO broadband", "Deploying"),
                                                    (
                                                        "GEO",
                                                        "Geostationary satellites",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Intelsat",
                                                        "GEO comms operator",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "SES",
                                                        "GEO/MEO comms operator",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Iridium",
                                                        "Original voice/data",
                                                        "Decommissioned",
                                                    ),
                                                    (
                                                        "Iridium NEXT",
                                                        "2nd-gen Iridium",
                                                        "Operational",
                                                    ),
                                                    ("Globalstar", "LEO voice/data", "Operational"),
                                                    (
                                                        "Orbcomm",
                                                        "LEO IoT/M2M messaging",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Molniya",
                                                        "Russian HEO comms",
                                                        "Decommissioned",
                                                    ),
                                                    ("Swarm", "SpaceX IoT CubeSats", "Operational"),
                                                    (
                                                        "Amateur",
                                                        "Amateur radio satellites",
                                                        "Operational",
                                                    ),
                                                    ("X-Comm", "Experimental comms", "Operational"),
                                                    (
                                                        "Other Comm",
                                                        "Miscellaneous comms",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "SatNOGS",
                                                        "Open-source ground stn network",
                                                        "Operational",
                                                    ),
                                                ],
                                            ),
                                            (
                                                "Navigation",
                                                vec![
                                                    ("GPS", "US navigation (MEO)", "Operational"),
                                                    (
                                                        "Galileo",
                                                        "EU navigation (MEO)",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "GLONASS",
                                                        "Russian navigation (MEO)",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Beidou",
                                                        "Chinese navigation (MEO/GEO)",
                                                        "Operational",
                                                    ),
                                                    ("GNSS", "All GNSS combined", "Operational"),
                                                    (
                                                        "SBAS",
                                                        "Augmentation systems (GEO)",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "NNSS",
                                                        "Navy navigation (legacy)",
                                                        "Decommissioned",
                                                    ),
                                                    (
                                                        "Musson",
                                                        "Russian geodetic/nav",
                                                        "Operational",
                                                    ),
                                                ],
                                            ),
                                            (
                                                "Observation",
                                                vec![
                                                    (
                                                        "Weather",
                                                        "Weather satellites",
                                                        "Operational",
                                                    ),
                                                    ("NOAA", "US weather (polar)", "Operational"),
                                                    ("GOES", "US weather (GEO)", "Operational"),
                                                    (
                                                        "Earth Res.",
                                                        "Earth resource imaging",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "SARSAT",
                                                        "Search & rescue beacons",
                                                        "Operational",
                                                    ),
                                                    ("DMC", "Disaster monitoring", "Operational"),
                                                    (
                                                        "TDRSS",
                                                        "NASA tracking & data relay",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "ARGOS",
                                                        "Environmental data collection",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Planet",
                                                        "Earth-imaging CubeSats",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Spire",
                                                        "Weather/AIS CubeSats",
                                                        "Operational",
                                                    ),
                                                ],
                                            ),
                                            (
                                                "Other",
                                                vec![
                                                    (
                                                        "Stations",
                                                        "ISS & space stations",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Last 30 Days",
                                                        "Recently launched",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "100 Brightest",
                                                        "Visually brightest",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Active",
                                                        "All active satellites",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Analyst",
                                                        "Analyst-tracked objects",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Science",
                                                        "Scientific satellites",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Geodetic",
                                                        "Geodetic satellites",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Engineering",
                                                        "Engineering satellites",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Education",
                                                        "Educational satellites",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Military",
                                                        "Military satellites",
                                                        "Operational",
                                                    ),
                                                    (
                                                        "Radar Cal.",
                                                        "Radar calibration",
                                                        "Operational",
                                                    ),
                                                    ("CubeSats", "CubeSat catalog", "Operational"),
                                                    (
                                                        "Misc",
                                                        "Uncategorized objects",
                                                        "Operational",
                                                    ),
                                                ],
                                            ),
                                            (
                                                "Debris",
                                                vec![
                                                    ("Fengyun 1C", "2007 ASAT test (~1800)", ""),
                                                    ("Cosmos 2251", "2009 collision (~580)", ""),
                                                    ("Iridium 33", "2009 collision (~110)", ""),
                                                    ("Cosmos 1408", "2021 ASAT test", ""),
                                                ],
                                            ),
                                        ] {
                                            ui.strong(cat);
                                            egui::Grid::new(format!("tle_{}_grid", cat))
                                                .striped(true)
                                                .show(ui, |ui| {
                                                    for (name, desc, status) in &entries {
                                                        ui.label(*name);
                                                        ui.label(*desc);
                                                        if !status.is_empty() {
                                                            let color = match *status {
                                                                "Operational" => {
                                                                    egui::Color32::from_rgb(
                                                                        80, 200, 80,
                                                                    )
                                                                }
                                                                "Deploying" => {
                                                                    egui::Color32::from_rgb(
                                                                        200, 200, 80,
                                                                    )
                                                                }
                                                                _ => egui::Color32::from_rgb(
                                                                    200, 80, 80,
                                                                ),
                                                            };
                                                            ui.colored_label(color, *status);
                                                        }
                                                        ui.end_row();
                                                    }
                                                });
                                            ui.add_space(4.0);
                                        }
                                    },
                                );
                            });
                        });
                });
        }

        let settings_panel_visible = self.viewer.show_side_panel;
        if settings_panel_visible {
            #[allow(deprecated)]
            egui::Panel::left("settings_panel")
                .resizable(true)
                .default_size(200.0)
                .show_separator_line(false)
                .frame(
                    egui::Frame::side_top_panel(ctx.global_style().as_ref())
                        .inner_margin(4.0)
                        .stroke(egui::Stroke::NONE),
                )
                .show(ctx, |ui| {
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.add_space(4.0);
                        if ui
                            .button("?")
                            .on_hover_text(concat!("Help\n", env!("GIT_HASH")))
                            .clicked()
                        {
                            self.viewer.show_info = !self.viewer.show_info;
                        }
                        self.viewer.theme_toggle(ui);
                        {
                            let active = self.viewer.active_tab_idx;
                            let current_name = self
                                .viewer
                                .tabs
                                .get(active)
                                .map(|t| t.name.as_str())
                                .unwrap_or("?");
                            let max_chars = 12;
                            let truncated: String = if current_name.chars().count() > max_chars {
                                let mut s: String = current_name.chars().take(max_chars).collect();
                                s.push('…');
                                s
                            } else {
                                current_name.to_string()
                            };
                            let tab_data: Vec<(
                                egui_dock::SurfaceIndex,
                                egui_dock::NodeIndex,
                                usize,
                            )> = self
                                .dock_state
                                .iter_all_tabs()
                                .map(|((s, n), &idx)| (s, n, idx))
                                .collect();
                            let popup_id = ui.make_persistent_id("tab_dropdown_popup");
                            let button = ui.add(
                                egui::Button::new(egui::RichText::new(&truncated).small())
                                    .wrap_mode(egui::TextWrapMode::Truncate),
                            );
                            if button.clicked() {
                                ui.memory_mut(|m| m.toggle_popup(popup_id));
                            }
                            if ui.button("⏭").on_hover_text("Next tab").clicked() {
                                // Advance to the next tab in dock order, wrapping around.
                                let active_pos = tab_data.iter().position(|&(_, _, i)| i == active);
                                if let Some(pos) = active_pos {
                                    let next_pos = (pos + 1) % tab_data.len().max(1);
                                    if let Some(&(s, n, next_idx)) = tab_data.get(next_pos) {
                                        self.dock_state.set_active_tab((
                                            s,
                                            n,
                                            egui_dock::TabIndex(next_pos),
                                        ));
                                        self.viewer.active_tab_idx = next_idx;
                                    }
                                }
                            }
                            let mut selected: Option<(
                                egui_dock::SurfaceIndex,
                                egui_dock::NodeIndex,
                                usize,
                                usize,
                            )> = None;
                            let mut demo_requested = false;
                            let mut remove_tab: Option<usize> = None;
                            let mut add_tab = false;
                            let mut add_satellite_view = false;
                            let mut add_satellite_table = false;
                            let mut add_ground_terminals = false;
                            let mut presentation_requested: Option<crate::demo::Presentation> =
                                None;
                            egui::popup_below_widget(
                                ui,
                                popup_id,
                                &button,
                                egui::PopupCloseBehavior::CloseOnClickOutside,
                                |ui| {
                                    ui.set_min_width(200.0);
                                    let row_height = ui.spacing().interact_size.y;
                                    let max_rows = 20.0;
                                    egui::ScrollArea::vertical()
                                        .auto_shrink([false, true])
                                        .max_height(row_height * max_rows)
                                        .show(ui, |ui| {
                                            for (pos, &(surface, node, tab_idx)) in
                                                tab_data.iter().enumerate()
                                            {
                                                let name = self
                                                    .viewer
                                                    .tabs
                                                    .get(tab_idx)
                                                    .map(|t| t.name.as_str())
                                                    .unwrap_or("?");
                                                ui.horizontal(|ui| {
                                                    if ui
                                                        .selectable_label(tab_idx == active, name)
                                                        .clicked()
                                                    {
                                                        selected =
                                                            Some((surface, node, pos, tab_idx));
                                                    }
                                                    if self.viewer.tabs.len() > 1 {
                                                        if ui.small_button("×").clicked() {
                                                            remove_tab = Some(tab_idx);
                                                        }
                                                    }
                                                });
                                            }
                                        });
                                    ui.separator();
                                    if ui.button("+ Add new tab").clicked() {
                                        add_tab = true;
                                    }
                                    if ui.button("Add satellite view").clicked() {
                                        add_satellite_view = true;
                                    }
                                    if ui.button("Add satellite table").clicked() {
                                        add_satellite_table = true;
                                    }
                                    if ui.button("Add ground terminals").clicked() {
                                        add_ground_terminals = true;
                                    }
                                    ui.separator();
                                    ui.checkbox(
                                        &mut self.viewer.auto_cycle_tabs,
                                        "Auto cycle tabs",
                                    );
                                    ui.horizontal(|ui| {
                                        ui.label("Cycle interval:");
                                        ui.add(
                                            egui::DragValue::new(&mut self.viewer.cycle_interval)
                                                .range(1.0..=120.0)
                                                .speed(0.5)
                                                .suffix("s"),
                                        );
                                    });
                                    ui.separator();
                                    if ui.button("Load Demo").clicked() {
                                        demo_requested = true;
                                    }
                                    ui.menu_button("Load Presentation", |ui| {
                                        for presentation in crate::demo::Presentation::ALL {
                                            if ui.button(presentation.label()).clicked() {
                                                presentation_requested = Some(*presentation);
                                                ui.close_menu();
                                            }
                                        }
                                    });
                                },
                            );
                            if let Some((surface, node, pos, tab_idx)) = selected {
                                self.dock_state.set_active_tab((
                                    surface,
                                    node,
                                    egui_dock::TabIndex(pos),
                                ));
                                if let Some(tab) = self.viewer.tabs.get_mut(tab_idx) {
                                    tab.settings.auto_zoom_time = 0.0;
                                    if let Some(rot) = tab.settings.initial_rotation {
                                        tab.settings.rotation = rot;
                                    }
                                    for planet in &mut tab.planets {
                                        if planet.kessler.enabled {
                                            planet.kessler.debris.clear();
                                            planet.kessler.collision_count = 0;
                                            planet.kessler.collided_pairs.clear();
                                        }
                                    }
                                }
                                self.viewer.ss_auto_zoom_time = 0.0;
                                self.viewer.planet_sizes_auto_time = 0.0;
                            }
                            if let Some(idx) = remove_tab {
                                if self.viewer.tabs.len() > 1 && idx < self.viewer.tabs.len() {
                                    self.viewer.tabs.remove(idx);
                                    let new_active = self
                                        .viewer
                                        .active_tab_idx
                                        .min(self.viewer.tabs.len().saturating_sub(1));
                                    self.viewer.active_tab_idx = new_active;
                                    self.dock_state = egui_dock::DockState::new(vec![0]);
                                    for i in 1..self.viewer.tabs.len() {
                                        self.dock_state.push_to_focused_leaf(i);
                                    }
                                    self.dock_state.set_active_tab((
                                        egui_dock::SurfaceIndex::main(),
                                        egui_dock::NodeIndex::root(),
                                        egui_dock::TabIndex(new_active),
                                    ));
                                }
                            }
                            if add_tab {
                                self.viewer.tab_counter += 1;
                                let mut tab = crate::config::TabConfig::new(format!(
                                    "View {}",
                                    self.viewer.tab_counter
                                ));
                                if let Some(last_tab) = self.viewer.tabs.last() {
                                    tab.planets = last_tab.planets.clone();
                                    tab.planet_counter = last_tab.planet_counter;
                                }
                                self.viewer.tabs.push(tab);
                                let new_idx = self.viewer.tabs.len() - 1;
                                self.viewer.pending_add_tab = Some(new_idx);
                            }
                            if add_satellite_view || add_satellite_table || add_ground_terminals {
                                self.viewer.tab_counter += 1;
                                let mut tab = crate::config::TabConfig::new_empty(format!(
                                    "{} {}",
                                    if add_ground_terminals {
                                        "Ground Terminals"
                                    } else if add_satellite_table {
                                        "Satellite Table"
                                    } else {
                                        "Satellite"
                                    },
                                    self.viewer.tab_counter
                                ));
                                tab.settings.view_mode = if add_ground_terminals {
                                    crate::config::ViewMode::GroundTerminals
                                } else if add_satellite_table {
                                    crate::config::ViewMode::SatelliteTable
                                } else {
                                    crate::config::ViewMode::Satellite
                                };
                                tab.settings.animate = false;
                                let new_idx = self.viewer.tabs.len();
                                self.viewer.tabs.push(tab);
                                self.viewer.pending_add_tab = Some(new_idx);
                            }
                            if demo_requested {
                                self.setup_demo();
                                #[cfg(target_arch = "wasm32")]
                                replace_web_route("demo");
                            }
                            if let Some(presentation) = presentation_requested {
                                self.setup_presentation(presentation, ctx);
                                #[cfg(target_arch = "wasm32")]
                                replace_web_route("presentation");
                            }
                        }
                        self.viewer.presentation_toggle(ui);
                        self.viewer.sidebar_toggle(ui);
                    });
                    ui.separator();
                    if self.viewer.show_tab_info {
                        let active = self.viewer.active_tab_idx;
                        if let Some(tab) = self.viewer.tabs.get(active) {
                            if !tab.title.is_empty() {
                                ui.add_space(8.0);
                                ui.label(egui::RichText::new(&tab.title).strong().size(22.0));
                            }
                            if !tab.description.is_empty() {
                                ui.add_space(6.0);
                                let job = crate::config::description_layout_job(
                                    &tab.description,
                                    16.0,
                                    egui::Color32::from_rgb(200, 200, 200),
                                );
                                ui.label(job);
                            }
                        }
                    } else {
                        let mut scroll = egui::ScrollArea::vertical().id_salt("settings_scroll");
                        if self.first_frame {
                            scroll = scroll.vertical_scroll_offset(0.0);
                        }
                        scroll.show(ui, |ui| {
                            self.viewer.show_settings(ui);
                        });
                    }
                });
        }
        let active = self.viewer.active_tab_idx;
        if let Some(request) = self.viewer.earth_observation.sidebar(
            ctx,
            &mut self.viewer.aoi_generator,
            &mut self.viewer.tabs[active],
            active,
            self.viewer.start_timestamp,
            &mut self.simulation_ui.open,
        ) {
            self.viewer
                .revisit
                .open_for(request.planet, request.cycle_s);
        }
        mark_frame!("side-panel");

        let mut dock_style = egui_dock::Style::from_egui(ctx.global_style().as_ref());
        dock_style.main_surface_border_stroke = egui::Stroke::NONE;
        let full_tab_bar_height = dock_style.tab_bar.height;
        let ui_visible = if self.viewer.auto_hide_tab_bar {
            let hover_zone = full_tab_bar_height + 50.0;
            ctx.input(|i| i.pointer.hover_pos().map_or(false, |p| p.y < hover_zone))
        } else {
            true
        };
        self.viewer.ui_visible = ui_visible;
        let presentation_loaded = self
            .viewer
            .tabs
            .iter()
            .any(|tab| tab.slides.is_some() || tab.presentation_slide_number.is_some());
        let sidebar_toggle =
            (!settings_panel_visible && (ui_visible || presentation_loaded)).then(|| {
                egui::Rect::from_min_size(
                    ctx.content_rect().min + egui::vec2(4.0, 4.0),
                    egui::vec2(24.0, ctx.global_style().spacing.interact_size.y),
                )
            });
        crate::settings::set_sidebar_toggle_rect(ctx, sidebar_toggle);
        dock_style.tab_bar.height = 0.0;
        dock_style.tab_bar.hline_color = egui::Color32::TRANSPARENT;
        dock_style.tab_bar.show_scroll_bar_on_overflow = false;
        let dock = DockArea::new(&mut self.dock_state).style(dock_style);
        if !self.viewer.aoi_generator.jobs.capture_scene(ctx) {
            dock.show(ctx, &mut self.viewer);
            crate::map_places::poll(ctx);
        }
        if let Some(rect) = sidebar_toggle {
            egui::Area::new(egui::Id::new("settings_btn"))
                .fixed_pos(rect.min)
                .order(egui::Order::Foreground)
                .fade_in(false)
                .show(ctx, |ui| {
                    self.viewer.sidebar_toggle(ui);
                });
        }
        mark_frame!("dock");

        #[allow(deprecated)]
        let editing_text = ctx.wants_keyboard_input();
        if !self.viewer.command_mode && !editing_text {
            let (colon, j_key, k_key, space_key, s_key, zoom_in_key, zoom_out_key) =
                ctx.input(|i| {
                    let mut c = false;
                    let mut j = false;
                    let mut k = false;
                    let mut s = false;
                    let mut zoom_in = false;
                    let mut zoom_out = false;
                    for e in &i.events {
                        if let egui::Event::Text(t) = e {
                            match t.as_str() {
                                ":" => c = true,
                                "j" => j = true,
                                "k" => k = true,
                                "s" | "S" => s = true,
                                "+" | "=" => zoom_in = true,
                                "-" | "_" => zoom_out = true,
                                _ => {}
                            }
                        }
                    }
                    (
                        c,
                        j || i.key_pressed(egui::Key::ArrowRight)
                            || i.key_pressed(egui::Key::ArrowDown)
                            || i.key_pressed(egui::Key::PageDown),
                        k || i.key_pressed(egui::Key::ArrowLeft)
                            || i.key_pressed(egui::Key::ArrowUp)
                            || i.key_pressed(egui::Key::PageUp),
                        i.key_pressed(egui::Key::Space),
                        s || i.key_pressed(egui::Key::S),
                        zoom_in
                            || i.key_pressed(egui::Key::Plus)
                            || i.key_pressed(egui::Key::Equals),
                        zoom_out || i.key_pressed(egui::Key::Minus),
                    )
                });
            if colon {
                self.viewer.command_mode = true;
                self.viewer.command_buffer.clear();
            } else if space_key {
                let idx = self.viewer.active_tab_idx;
                if let Some(tab) = self.viewer.tabs.get_mut(idx) {
                    if tab.settings.view_mode.is_satellite() {
                        tab.satellite_view.toggle_auto_rotate();
                    } else if !tab.settings.view_mode.is_reference_view() {
                        tab.settings.animate = !tab.settings.animate;
                    }
                }
            } else if s_key {
                let idx = self.viewer.active_tab_idx;
                if let Some(tab) = self.viewer.tabs.get_mut(idx) {
                    tab.settings.auto_rotate = !tab.settings.auto_rotate;
                }
            } else if zoom_in_key || zoom_out_key {
                let idx = self.viewer.active_tab_idx;
                if let Some(tab) = self.viewer.tabs.get_mut(idx) {
                    let factor = if zoom_in_key { 1.2 } else { 1.0 / 1.2 };
                    tab.settings.zoom =
                        (tab.settings.zoom * factor).clamp(0.01, crate::math::MAX_CAMERA_ZOOM);
                }
            } else if j_key || k_key {
                let tab_data: Vec<(egui_dock::SurfaceIndex, egui_dock::NodeIndex, usize)> = self
                    .dock_state
                    .iter_all_tabs()
                    .map(|((s, n), &idx)| (s, n, idx))
                    .collect();
                if !tab_data.is_empty() {
                    let active = self.viewer.active_tab_idx;
                    if let Some(pos) = tab_data.iter().position(|&(_, _, i)| i == active) {
                        let next_pos = if j_key {
                            pos.checked_add(1).filter(|&p| p < tab_data.len())
                        } else {
                            pos.checked_sub(1)
                        };
                        if let Some(next_pos) = next_pos {
                            if let Some(&(s, n, next_idx)) = tab_data.get(next_pos) {
                                self.dock_state.set_active_tab((
                                    s,
                                    n,
                                    egui_dock::TabIndex(next_pos),
                                ));
                                self.viewer.active_tab_idx = next_idx;
                            }
                        }
                    }
                }
            }
        }

        if self.viewer.command_mode {
            egui::Area::new(egui::Id::new("vim_cmdbar"))
                .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(8.0, -8.0))
                .order(egui::Order::Tooltip)
                .show(ctx, |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(":");
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut self.viewer.command_buffer)
                                    .desired_width(120.0)
                                    .id(egui::Id::new("vim_cmdbar_input")),
                            );
                            resp.request_focus();
                            let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                            let escape = ui.input(|i| i.key_pressed(egui::Key::Escape));
                            if enter {
                                let command = self.viewer.command_buffer.trim();
                                if command.eq_ignore_ascii_case("load") {
                                    self.viewer.full_presentation_preload = true;
                                    self.viewer.slide_preload_started = true;
                                    let presentation_bodies: Vec<_> = self
                                        .viewer
                                        .tabs
                                        .iter()
                                        .flat_map(|tab| {
                                            tab.planets
                                                .iter()
                                                .map(|planet| (planet.celestial_body, planet.skin))
                                        })
                                        .collect();
                                    for (body, skin) in presentation_bodies {
                                        self.viewer.load_texture_for_body(body, skin, ctx);
                                    }
                                    ctx.request_repaint();
                                } else if let Ok(n) = command.parse::<f64>() {
                                    let idx = self.viewer.active_tab_idx;
                                    if let Some(tab) = self.viewer.tabs.get_mut(idx) {
                                        tab.settings.speed = n;
                                    }
                                }
                                self.viewer.command_buffer.clear();
                                self.viewer.command_mode = false;
                            } else if escape {
                                self.viewer.command_buffer.clear();
                                self.viewer.command_mode = false;
                            }
                        });
                    });
                });
        }

        if let Some(new_idx) = self.viewer.pending_add_tab.take() {
            self.dock_state.push_to_focused_leaf(new_idx);
        }
        mark_frame!("keyboard-ui");

        if let Some(idx) = self.viewer.editing_tab {
            if idx < self.viewer.tabs.len() {
                let mut open = true;
                egui::Window::new("Edit Tab")
                    .id(egui::Id::new("edit_tab_window"))
                    .open(&mut open)
                    .collapsible(false)
                    .resizable(true)
                    .default_width(300.0)
                    .show(ctx, |ui| {
                        let t = &mut self.viewer.tabs[idx];
                        ui.horizontal(|ui| {
                            ui.label("Name:");
                            ui.text_edit_singleline(&mut t.name);
                        });
                        ui.horizontal(|ui| {
                            ui.label("Title:");
                            ui.text_edit_singleline(&mut t.title);
                        });
                        ui.label("Description:");
                        ui.text_edit_multiline(&mut t.description);
                    });
                if !open {
                    self.viewer.editing_tab = None;
                }
            } else {
                self.viewer.editing_tab = None;
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        self.pushbroom_images.show(&mut self.viewer, ctx);

        let active_idx = self.viewer.active_tab_idx;
        for (ti, tab) in self.viewer.tabs.iter().enumerate() {
            if ti != active_idx {
                continue;
            }
            if !tab.settings.show_camera_windows {
                continue;
            }
            let tab_time = tab.settings.time;
            let coverage_angle = tab.settings.coverage_angle;
            for planet in &tab.planets {
                let pr = planet.celestial_body.radius_km();
                let pm = planet.celestial_body.mu();
                let pj2 = planet.celestial_body.j2();
                let peq = planet.celestial_body.equatorial_radius_km();
                let texture = self.viewer.planet_textures.get(&(
                    planet.celestial_body,
                    planet.skin,
                    self.viewer.texture_resolution,
                ));

                let body_rot =
                    body_rotation_angle(planet.celestial_body, tab_time, self.viewer.current_gmst);
                let cos_a = body_rot.cos();
                let sin_a = body_rot.sin();
                for camera in &planet.satellite_cameras {
                    let sat_data = if camera.constellation_idx == usize::MAX {
                        let propagation_minutes =
                            self.viewer.start_timestamp.timestamp() as f64 / 60.0 + tab_time / 60.0;
                        let mut found = None;
                        for preset in TlePreset::ALL.iter() {
                            let Some((selected, state, _)) = planet.tle_selections.get(preset)
                            else {
                                continue;
                            };
                            if !*selected {
                                continue;
                            }
                            let TleLoadState::Loaded { satellites, .. } = state else {
                                continue;
                            };
                            let Some(sat) = satellites.get(camera.sat_index) else {
                                continue;
                            };
                            let minutes_since_epoch = propagation_minutes - sat.epoch_minutes;
                            let Ok(prediction) = sat
                                .constants
                                .propagate(sgp4::MinutesSinceEpoch(minutes_since_epoch))
                            else {
                                continue;
                            };
                            let x = prediction.position[0];
                            let y = prediction.position[2];
                            let z = -prediction.position[1];
                            let vx = prediction.velocity[0];
                            let vy = prediction.velocity[2];
                            let vz = -prediction.velocity[1];
                            let r = (x * x + y * y + z * z).sqrt();
                            let lat = (y / r).asin().to_degrees();
                            let bx = x * cos_a - z * sin_a;
                            let bz = x * sin_a + z * cos_a;
                            let ground_lon = (-bz).atan2(bx).to_degrees();
                            let altitude_km = r - pr;
                            let heading = compute_sat_heading(x, y, z, vx, vy, vz);
                            found = Some((lat, ground_lon, altitude_km, texture, pr, heading));
                            break;
                        }
                        found
                    } else {
                        planet
                            .constellations
                            .get(camera.constellation_idx)
                            .and_then(|cons| {
                                let wc = cons.constellation(pr, pm, pj2, peq);
                                let positions = wc.satellite_positions(tab_time);
                                let positions_next = wc.satellite_positions(tab_time + 1.0);
                                positions
                                    .iter()
                                    .find(|s| {
                                        s.plane == camera.plane && s.sat_index == camera.sat_index
                                    })
                                    .map(|s| {
                                        let bx = s.x * cos_a - s.z * sin_a;
                                        let bz = s.x * sin_a + s.z * cos_a;
                                        let ground_lon = (-bz).atan2(bx).to_degrees();
                                        let heading = positions_next
                                            .iter()
                                            .find(|s2| {
                                                s2.plane == camera.plane
                                                    && s2.sat_index == camera.sat_index
                                            })
                                            .map(|s2| {
                                                compute_sat_heading(
                                                    s.x,
                                                    s.y,
                                                    s.z,
                                                    s2.x - s.x,
                                                    s2.y - s.y,
                                                    s2.z - s.z,
                                                )
                                            })
                                            .unwrap_or(0.0);
                                        (s.lat, ground_lon, cons.altitude_km, texture, pr, heading)
                                    })
                            })
                    };

                    if let Some((lat, lon, altitude_km, texture, planet_radius, heading)) = sat_data
                    {
                        let follow_pos = if let Some(screen_pos) = camera.screen_pos {
                            egui::pos2(
                                (screen_pos.x - 280.0).max(20.0),
                                (screen_pos.y - 240.0).max(20.0),
                            )
                        } else {
                            egui::pos2(20.0, ctx.content_rect().center().y - 110.0)
                        };
                        let win_response =
                            egui::Window::new(format!("{}: {}", planet.name, camera.label))
                                .id(egui::Id::new(format!(
                                    "sat_cam_{}_{}",
                                    planet.name, camera.id
                                )))
                                .title_bar(true)
                                .collapsible(false)
                                .default_size([200.0, 220.0])
                                // `current_pos` overrides the egui-persisted window position each
                                // frame, so the camera window follows the satellite across the
                                // screen rather than freezing wherever it first appeared.
                                .current_pos(follow_pos)
                                .show(ctx, |ui| {
                                    if let Some(tex) = texture {
                                        draw_satellite_camera(
                                            ui,
                                            camera.id,
                                            lat,
                                            lon,
                                            altitude_km,
                                            coverage_angle,
                                            tex,
                                            planet_radius,
                                            heading,
                                        );
                                    }
                                });

                        if let (Some(screen_pos), Some(win_resp)) =
                            (camera.screen_pos, win_response)
                        {
                            let win_rect = win_resp.response.rect;
                            let win_center = win_rect.right_bottom();
                            ctx.layer_painter(egui::LayerId::new(
                                egui::Order::Middle,
                                egui::Id::new("sat_lines"),
                            ))
                            .line_segment(
                                [screen_pos, win_center],
                                egui::Stroke::new(1.5_f32, egui::Color32::WHITE),
                            );
                        }
                    }
                }
            }
        }
        mark_frame!("camera-windows");
        #[cfg(target_arch = "wasm32")]
        {
            use crate::config::ShareableConfig;
            if matches!(web_requested_route(), Some("demo" | "presentation")) {
                return;
            }
            let active = self.viewer.active_tab_idx;
            if let Some(planet) = self.viewer.tabs.get(active).and_then(|t| t.planets.first()) {
                let hash = if planet.constellations.is_empty() {
                    String::new()
                } else {
                    ShareableConfig::from_planet(planet).to_url_hash()
                };
                if hash != self.viewer.last_url_hash {
                    self.viewer.last_url_hash = hash.clone();
                    if let Some(window) = web_sys::window() {
                        if let Ok(history) = window.history() {
                            let _ = history.replace_state_with_url(
                                &wasm_bindgen::JsValue::NULL,
                                "",
                                Some(if hash.is_empty() { "." } else { &hash }),
                            );
                        }
                    }
                }
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        self.publish_bridge_state();

        #[cfg(not(target_arch = "wasm32"))]
        for tab in self.viewer.tabs.iter_mut() {
            for planet in tab.planets.iter_mut() {
                for cons in planet.constellations.iter_mut() {
                    crate::cfs::render_cfs_log_window(ctx, cons);
                    crate::cfs::render_cfs_send_window(ctx, cons);
                }
            }
        }
        mark_frame!("cfs");
        let _ = section_start;

        if profile_frame {
            let total_ms = frame_start.elapsed().as_secs_f64() * 1000.0;
            let gap_ms = self.last_update_gap_ms.unwrap_or(0.0);
            if total_ms > self.frame_profiler_threshold_ms
                || gap_ms > self.frame_profiler_threshold_ms
            {
                let mut msg = format!(
                    "leo-viz frame gap={gap_ms:.1} ms update={total_ms:.1} ms raw-dt={:.1} ms anim-dt={:.1} ms",
                    real_dt * 1000.0,
                    animation_dt * 1000.0,
                );
                for (name, ms) in frame_sections {
                    msg.push_str(&format!(", {name}={ms:.1}"));
                }
                eprintln!("{msg}");
            }
        }

        self.first_frame = false;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(run) = &mut self.tile_diagnostics {
            run.after_frame(&self.viewer, ctx);
        }
    }

    fn on_exit(&mut self) {}
}
