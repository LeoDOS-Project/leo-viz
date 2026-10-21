//! Reusable LeoViz library surface.
//!
//! The standalone application and embedded users share the same simulation,
//! configuration, and renderer. `SpaceCompPresenter` is deliberately a thin
//! adapter around the existing LeoViz application rather than a second model.

mod aep8;
mod aoi;
mod app;
#[cfg(not(target_arch = "wasm32"))]
mod bridge;
#[cfg(not(target_arch = "wasm32"))]
mod bridge_server;
mod celestial;
#[cfg(not(target_arch = "wasm32"))]
mod cfs;
mod config;
mod conjunction;
mod demo;
mod drawing;
mod geo;
mod igrf;
mod kessler;
mod math;
mod pass;
mod physics;
mod projection;
mod pushbroom;
mod radiation;
mod renderer;
mod settings;
mod slides;
mod solar_system;
mod spacecomp;
mod texture;
mod tile;
mod time;
mod tle;
mod viewer;
mod walker;

pub(crate) use app::App;
pub use eframe::egui;
pub(crate) use viewer::ViewerState;

pub const EARTH_VISUAL_SCALE: f64 = 0.95;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceCompView {
    Inclination,
    Walker,
    InterSatelliteLinks,
    Torus,
    Routing,
    SpaceComp,
}

impl SpaceCompView {
    const fn tab_index(self) -> usize {
        match self {
            Self::Inclination => 0,
            Self::Walker => 1,
            Self::InterSatelliteLinks => 2,
            Self::Torus => 3,
            Self::Routing => 4,
            Self::SpaceComp => 5,
        }
    }
}

/// The real LeoViz SpaceCoMP presentation renderer, embeddable in another
/// egui application using the same `eframe::CreationContext`.
pub struct SpaceCompPresenter {
    app: App,
}

impl SpaceCompPresenter {
    pub fn new(creation_context: &eframe::CreationContext<'_>) -> Self {
        let mut app = App::new(creation_context);
        app.setup_tabs(crate::demo::embedded_spacecomp_tabs);
        app.viewer.show_side_panel = false;
        app.viewer.dark_mode = false;
        app.embedded_mode = true;
        Self { app }
    }

    pub fn ui(&mut self, view: SpaceCompView, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let tab_index = view.tab_index();
        if self.app.viewer.active_tab_idx != tab_index {
            self.app.viewer.active_tab_idx = tab_index;
            let _ = self.app.dock_state.set_active_tab(egui_dock::TabPath::new(
                egui_dock::SurfaceIndex::main(),
                egui_dock::NodeIndex::root(),
                egui_dock::TabIndex(tab_index),
            ));
        }
        eframe::App::ui(&mut self.app, ui, frame);
    }
}
