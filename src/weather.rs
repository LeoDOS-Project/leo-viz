//! Coverage and optical imaging estimates for generated weather.

mod atmosphere;
pub(crate) mod generated;
pub(crate) mod gpu;
mod scheduler;
mod thermodynamics;
pub(crate) mod wind;

const COVERAGE_INTERVAL_SECONDS: f64 = 300.0;

pub(crate) fn clock_seconds(start: chrono::DateTime<chrono::Utc>, elapsed: f64) -> f64 {
    start.timestamp() as f64 + f64::from(start.timestamp_subsec_nanos()) * 1.0e-9 + elapsed
}

#[derive(Default)]
pub(crate) struct Weather {
    scheduler: scheduler::Scheduler,
    coverage: Option<(i64, f64)>,
    pub footprint: Option<FootprintCloudCover>,
}

pub(crate) struct FootprintCloudCover {
    pub tab: usize,
    pub name: String,
    pub blocked: f64,
}

impl Weather {
    pub(crate) fn scenario(
        &mut self,
        ctx: &eframe::egui::Context,
        time: f64,
    ) -> Option<generated::Scenario> {
        let step = (time / atmosphere::STEP).floor() as i64;
        let fields = self.scheduler.fields(ctx, step)?;
        Some(generated::Scenario::from_fields(time, fields))
    }

    pub(crate) fn coverage(&mut self, ctx: &eframe::egui::Context, time: f64) -> Option<f64> {
        let step = (time / COVERAGE_INTERVAL_SECONDS).floor() as i64;
        if let Some((cached_key, coverage)) = self.coverage {
            if cached_key == step {
                return Some(coverage);
            }
        }

        const LATITUDE_BANDS: u32 = 45;
        const LONGITUDES: u32 = 90;
        let scenario = self.scenario(ctx, step as f64 * COVERAGE_INTERVAL_SECONDS)?;
        let mut cloudy = 0.0;
        // Uniform spacing in sin(latitude) gives each sample the same area.
        for row in 0..LATITUDE_BANDS {
            let y = (f64::from(row) + 0.5) / f64::from(LATITUDE_BANDS);
            let lat = (2.0 * y - 1.0).asin().to_degrees();
            let offset = if row % 2 == 0 { 0.25 } else { 0.75 };
            for col in 0..LONGITUDES {
                let lon = (f64::from(col) + offset) * 360.0 / f64::from(LONGITUDES) - 180.0;
                cloudy += f64::from(scenario.optical_depth(lon, lat) >= 0.3);
            }
        }
        let coverage = cloudy / f64::from(LATITUDE_BANDS * LONGITUDES);
        self.coverage = Some((step, coverage));
        Some(coverage)
    }

    pub(crate) fn measure_footprint(
        &mut self,
        tab: usize,
        name: String,
        strip: &crate::pushbroom::ImageStrip,
        width_km: f64,
        scenario: &generated::Scenario,
    ) {
        let mut blocked = 0.0;
        let mut count = 0;
        strip.surface_samples(width_km, |lon, lat| {
            let depth = scenario.optical_depth(lon, lat);
            blocked += f64::from(-(-depth).exp_m1());
            count += 1;
        });
        self.footprint = (count > 0).then(|| FootprintCloudCover {
            tab,
            name,
            blocked: blocked / f64::from(count),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_tracks_the_clock_and_reuses_the_current_interval() {
        let mut weather = Weather::default();
        let ctx = eframe::egui::Context::default();
        let mut coverage = |time| {
            let start = std::time::Instant::now();
            loop {
                if let Some(v) = weather.coverage(&ctx, time) {
                    break v;
                }
                assert!(start.elapsed().as_secs() < 60);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        };
        let observations = [0.0, 2.0, 4.0, 7.0, 168.0].map(|hours| coverage(hours * 3_600.0));
        let low = observations.into_iter().fold(1.0_f64, f64::min);
        let high = observations.into_iter().fold(0.0_f64, f64::max);
        assert!(
            low > 0.35 && high < 0.90 && high - low > 0.01,
            "{observations:?}"
        );
        let mean = observations.iter().sum::<f64>() / observations.len() as f64;
        assert!((mean - 0.67).abs() < 0.05, "{observations:?}");
        assert_eq!(coverage(299.), observations[0]);
        assert_eq!(coverage(0.), observations[0]);
    }
}
