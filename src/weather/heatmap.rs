//! Shared color stops for the atmospheric overlays and their sidebar legend.
use eframe::egui::{self, Color32};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    #[default]
    Off,
    Temperature,
    Humidity,
    Wind,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Temperature => "Temperature",
            Self::Humidity => "Relative humidity",
            Self::Wind => "Wind speed",
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Heatmap {
    pub mode: Mode,
    pub upper: bool,
}

impl Heatmap {
    pub fn enabled(self) -> bool {
        self.mode != Mode::Off
    }

    // Channels 1–4 correspond to the final four values in atmosphere::Column.
    // Channel 5 uses the same horizontal velocity as the wind streaks.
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
        }
    }

    pub fn range(self) -> (f32, f32, &'static str) {
        match self.mode {
            Mode::Temperature if self.upper => (-60., 20., "°C"),
            Mode::Temperature => (-40., 40., "°C"),
            Mode::Humidity => (0., 100., "%"),
            Mode::Wind => (0., 40., "m/s"),
            Mode::Off => (0., 1., ""),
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
            Mode::Off => [[0; 3]; 5],
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        ui.strong("Heatmap");
        ui.indent("atmosphere_heatmap", |ui| {
            egui::ComboBox::from_id_salt("field")
                .selected_text(self.mode.label())
                .width(148.)
                .show_ui(ui, |ui| {
                    for mode in [Mode::Off, Mode::Temperature, Mode::Humidity, Mode::Wind] {
                        ui.selectable_value(&mut self.mode, mode, mode.label());
                    }
                });
            if !self.enabled() {
                return;
            }
            if self.mode == Mode::Wind {
                ui.small("Cloud transport wind");
            } else {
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
            self.legend(ui);
        });
    }

    fn legend(self, ui: &mut egui::Ui) {
        let (min, max, unit) = self.range();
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
        for (align, x, value) in [
            (egui::Align2::LEFT_BOTTOM, rect.left(), min),
            (
                egui::Align2::CENTER_BOTTOM,
                rect.center().x,
                (min + max) * 0.5,
            ),
            (egui::Align2::RIGHT_BOTTOM, rect.right(), max),
        ] {
            ui.painter().text(
                egui::pos2(x, rect.bottom()),
                align,
                format!("{value} {unit}"),
                egui::TextStyle::Small.resolve(ui.style()),
                ui.visuals().text_color(),
            );
        }
        response.on_hover_text("Simulated values at the current Clock time. Colors stop changing beyond the ends of the scale.");
    }
}
