//! Shared color stops for the atmospheric overlays and their sidebar legend.
use eframe::egui::{self, Color32};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    #[default]
    Off,
    Temperature,
    Humidity,
    Wind,
    Precipitation,
    Rain,
    Snow,
    VapourTransport,
    OpticalDepth,
    CloudAltitude,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Temperature => "Temperature",
            Self::Humidity => "Relative humidity",
            Self::Wind => "Wind speed",
            Self::Precipitation => "Precipitation",
            Self::Rain => "Rain",
            Self::Snow => "Snow",
            Self::VapourTransport => "Vapour transport",
            Self::OpticalDepth => "Cloud optical depth",
            Self::CloudAltitude => "Cloud altitude",
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Heatmap {
    pub mode: Mode,
    pub upper: bool,
}

pub(crate) struct Probe {
    pub heatmap: Heatmap,
    pub scenario: super::generated::Scenario,
}

impl Probe {
    pub fn reading(&self, lon: f64, lat: f64) -> String {
        let map = self.heatmap;
        let mode = map.mode;
        let Some(value) = map.value(&self.scenario, lon, lat) else {
            return "Clear sky".into();
        };
        let precision = match mode {
            Mode::VapourTransport => 0,
            Mode::Temperature | Mode::Humidity | Mode::Wind | Mode::CloudAltitude => 1,
            _ => 2,
        };
        let unit = map.scale().1;
        let label = mode.label();
        if unit.is_empty() {
            format!("{label} {value:.precision$}")
        } else {
            format!("{label} {value:.precision$} {unit}")
        }
    }
}

impl Heatmap {
    pub(crate) fn value(
        self,
        scenario: &super::generated::Scenario,
        lon: f64,
        lat: f64,
    ) -> Option<f32> {
        if self.mode == Mode::CloudAltitude {
            return scenario.cloud_altitude(lon, lat);
        }
        if self.mode == Mode::OpticalDepth {
            return Some(scenario.optical_depth(lon, lat));
        }
        let (lon, lat) = (lon.to_radians() as f32, lat.to_radians() as f32);
        Some(match self.mode {
            Mode::Temperature => scenario.air(lon, lat)[if self.upper { 10 } else { 8 }],
            Mode::Humidity => scenario.air(lon, lat)[if self.upper { 11 } else { 9 }],
            Mode::Wind => {
                let [u, v] = scenario.wind(lon, lat);
                u.hypot(v)
            }
            Mode::Precipitation => {
                let [rain, snow, ..] = scenario.water(lon, lat);
                rain + snow
            }
            Mode::Rain => scenario.water(lon, lat)[0],
            Mode::Snow => scenario.water(lon, lat)[1],
            Mode::VapourTransport => {
                let [_, _, east, north] = scenario.water(lon, lat);
                east.hypot(north)
            }
            Mode::Off | Mode::OpticalDepth | Mode::CloudAltitude => unreachable!(),
        })
    }

    pub fn enabled(self) -> bool {
        self.mode != Mode::Off
    }

    // Only one set of four diagnostics needs to be interpolated at a time.
    pub fn diagnostic_layer(self) -> usize {
        match self.mode {
            Mode::Precipitation | Mode::Rain | Mode::Snow | Mode::VapourTransport => 3,
            Mode::CloudAltitude => 4,
            _ => 2,
        }
    }

    // Shared with draw_atmosphere in generated_clouds.wgsl.
    pub fn channel(self) -> u32 {
        match self.mode {
            Mode::Off => 0,
            Mode::Temperature => {
                if self.upper {
                    3
                } else {
                    1
                }
            }
            Mode::Humidity => {
                if self.upper {
                    4
                } else {
                    2
                }
            }
            Mode::Wind => 5,
            Mode::Precipitation => 6,
            Mode::Rain => 7,
            Mode::Snow => 8,
            Mode::VapourTransport => 9,
            Mode::OpticalDepth => 10,
            Mode::CloudAltitude => 11,
        }
    }

    // Values at each colour stop. Nonlinear scales distinguish light rain
    // and optically thin clouds without clipping most strong events.
    pub fn scale(self) -> ([f32; 5], &'static str) {
        match self.mode {
            Mode::Temperature if self.upper => ([-60., -40., -20., 0., 20.], "°C"),
            Mode::Temperature => ([-40., -20., 0., 20., 40.], "°C"),
            Mode::Humidity => ([0., 25., 50., 75., 100.], "%"),
            Mode::Wind => ([0., 10., 20., 30., 40.], "m/s"),
            Mode::Precipitation | Mode::Rain | Mode::Snow => ([0., 0.05, 0.2, 0.8, 3.], "mm/h"),
            Mode::VapourTransport => ([0., 150., 300., 500., 800.], "kg/(m·s)"),
            Mode::OpticalDepth => ([0., 0.3, 1., 5., 25.], ""),
            Mode::CloudAltitude => ([0., 2., 4., 7., 11.], "km"),
            Mode::Off => ([0.; 5], ""),
        }
    }

    pub fn colors(self) -> [[u8; 3]; 5] {
        match self.mode {
            Mode::Temperature => [
                [66, 39, 135],
                [39, 118, 204],
                [111, 225, 222],
                [255, 198, 75],
                [191, 32, 63],
            ],
            Mode::Humidity => [
                [114, 56, 35],
                [223, 147, 73],
                [247, 232, 174],
                [56, 194, 179],
                [29, 68, 156],
            ],
            Mode::Wind => [
                [33, 19, 82],
                [39, 79, 161],
                [10, 177, 152],
                [170, 230, 87],
                [255, 225, 81],
            ],
            Mode::Precipitation | Mode::Rain => [
                [9, 22, 47],
                [34, 111, 200],
                [16, 211, 172],
                [255, 222, 90],
                [255, 66, 83],
            ],
            Mode::Snow => [
                [15, 20, 52],
                [79, 63, 168],
                [93, 150, 254],
                [128, 233, 255],
                [255, 255, 255],
            ],
            Mode::VapourTransport => [
                [23, 18, 53],
                [49, 67, 144],
                [12, 176, 171],
                [234, 224, 105],
                [255, 92, 63],
            ],
            Mode::OpticalDepth => [
                [10, 23, 51],
                [34, 101, 145],
                [62, 201, 188],
                [255, 199, 98],
                [219, 54, 91],
            ],
            Mode::CloudAltitude => [
                [30, 114, 191],
                [48, 212, 218],
                [252, 227, 119],
                [250, 116, 77],
                [207, 85, 206],
            ],
            Mode::Off => [[0; 3]; 5],
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        ui.strong("Heatmap");
        ui.indent("atmosphere_heatmap", |ui| {
            egui::ComboBox::from_id_salt("field")
                .selected_text(self.mode.label())
                .width(164.)
                .show_ui(ui, |ui| {
                    for mode in [
                        Mode::Off,
                        Mode::Temperature,
                        Mode::Humidity,
                        Mode::Wind,
                        Mode::Precipitation,
                        Mode::Rain,
                        Mode::Snow,
                        Mode::VapourTransport,
                        Mode::OpticalDepth,
                        Mode::CloudAltitude,
                    ] {
                        ui.selectable_value(&mut self.mode, mode, mode.label());
                    }
                });
            if !self.enabled() {
                return;
            }
            if matches!(self.mode, Mode::Temperature | Mode::Humidity) {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.upper, false, "950 hPa")
                        .on_hover_text(
                            "Lower air in the simulation. This level can be below high terrain.",
                        );
                    ui.selectable_value(&mut self.upper, true, "550 hPa")
                        .on_hover_text(
                            "Higher air in the simulation. Pressure levels vary in altitude.",
                        );
                });
            }
            let note = match self.mode {
                Mode::Wind => "Cloud transport wind",
                Mode::Precipitation => "Rain and snow · mm/h",
                Mode::Rain => "Surface rain · mm/h",
                Mode::Snow => "Water equivalent · mm/h",
                Mode::VapourTransport => "All levels · kg/(m·s)",
                Mode::OpticalDepth => "Vertical optical depth · τ",
                Mode::CloudAltitude => "Mean altitude · km above sea level",
                _ => "",
            };
            if !note.is_empty() {
                let label = ui.small(note);
                if self.mode == Mode::CloudAltitude {
                    label.on_hover_text("Estimated mean altitude weighted by cloud optical depth. Clear areas show the terrain.");
                }
            }
            self.legend(ui);
        });
    }

    fn legend(self, ui: &mut egui::Ui) {
        let (ticks, unit) = self.scale();
        let width = ui.available_width().clamp(120., 195.);
        let (rect, response) = ui.allocate_exact_size(egui::vec2(width, 28.), egui::Sense::hover());
        let mut mesh = egui::Mesh::default();
        for (i, [r, g, b]) in self.colors().into_iter().enumerate() {
            let x = rect.left() + i as f32 * rect.width() / 4.;
            let color = Color32::from_rgb(r, g, b);
            mesh.colored_vertex(egui::pos2(x, rect.top()), color);
            mesh.colored_vertex(egui::pos2(x, rect.top() + 9.), color);
            if i > 0 {
                let j = 2 * i as u32;
                mesh.add_triangle(j - 2, j - 1, j);
                mesh.add_triangle(j, j - 1, j + 1);
            }
        }
        ui.painter().add(mesh);
        let detailed = !matches!(self.mode, Mode::Temperature | Mode::Humidity | Mode::Wind);
        for (i, tick) in ticks.into_iter().enumerate() {
            if !detailed && i % 2 == 1 {
                continue;
            }
            let align = match i {
                0 => egui::Align2::LEFT_BOTTOM,
                4 => egui::Align2::RIGHT_BOTTOM,
                _ => egui::Align2::CENTER_BOTTOM,
            };
            let label = if detailed {
                format!("{tick}")
            } else {
                format!("{tick} {unit}")
            };
            ui.painter().text(
                egui::pos2(rect.left() + i as f32 * rect.width() / 4., rect.bottom()),
                align,
                label,
                egui::TextStyle::Small.resolve(ui.style()),
                ui.visuals().text_color(),
            );
        }
        response.on_hover_text("Simulated values at the current Clock time. Colors stop changing beyond the ends of the scale.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weather::{
        atmosphere::{Column, CELLS},
        generated::Scenario,
    };
    use std::sync::Arc;

    #[test]
    fn altitude_reports_clear_sky_and_the_height_of_a_single_cloud_band() {
        let probe = |column| {
            let field = Arc::new(vec![column; CELLS]);
            Probe {
                heatmap: Heatmap {
                    mode: Mode::CloudAltitude,
                    upper: false,
                },
                scenario: Scenario::from_fields(900., [field.clone(), field]),
            }
        };
        assert_eq!(probe(Column::default()).reading(0., 0.), "Clear sky");
        let mut wet = Column::default();
        wet[3] = 0.5;
        wet[5] = wet[3];
        wet[18] = 8.5 * wet[5];
        let high = probe(wet);
        let mut cloudy = 0;
        for lon in -180..180 {
            if high.scenario.optical_depth(lon as f64, 0.) >= crate::weather::CLOUD_THRESHOLD {
                assert_eq!(high.reading(lon as f64, 0.), "Cloud altitude 8.5 km");
                cloudy += 1;
            }
        }
        assert!(cloudy > 50);
    }

    #[test]
    fn hovering_reads_interpolated_values_beyond_the_colour_scale() {
        let dry = Arc::new(vec![Column::default(); CELLS]);
        let mut wet = Column::default();
        wet[12..16].copy_from_slice(&[8., 1., 600., 800.]);
        let wet = Arc::new(vec![wet; CELLS]);
        let scenario = Scenario::from_fields(900., [dry, wet]);
        let mut probe = Probe {
            heatmap: Heatmap::default(),
            scenario,
        };
        for (mode, expected) in [
            (Mode::Precipitation, "Precipitation 4.50 mm/h"),
            (Mode::Rain, "Rain 4.00 mm/h"),
            (Mode::Snow, "Snow 0.50 mm/h"),
            (Mode::VapourTransport, "Vapour transport 500 kg/(m·s)"),
            (Mode::OpticalDepth, "Cloud optical depth 0.00"),
        ] {
            probe.heatmap.mode = mode;
            assert_eq!(probe.reading(179.99, -32.), expected);
        }
    }
}
