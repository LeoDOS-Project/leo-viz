//! Coverage and optical imaging estimates for generated weather.

pub(crate) mod generated;
pub(crate) mod wind;

const COVERAGE_INTERVAL_SECONDS: f64 = 300.0;

pub(crate) fn clock_seconds(start: chrono::DateTime<chrono::Utc>, elapsed: f64) -> f64 {
    start.timestamp() as f64 + f64::from(start.timestamp_subsec_nanos()) * 1.0e-9 + elapsed
}

#[derive(Default)]
pub(crate) struct Weather {
    coverage: Option<((i64, usize, f32), f64)>,
    pub footprint: Option<FootprintCloudCover>,
}

pub(crate) struct FootprintCloudCover {
    pub tab: usize,
    pub name: String,
    pub blocked: f64,
}

impl Weather {
    pub(crate) fn coverage(&mut self, time: f64, amount: f32, size: f32) -> f64 {
        let step = (time / COVERAGE_INTERVAL_SECONDS).floor() as i64;
        let key = (step, generated::formation_count(amount), size);
        if let Some((cached_key, coverage)) = self.coverage {
            if cached_key == key {
                return coverage;
            }
        }

        const LATITUDE_BANDS: u32 = 45;
        const LONGITUDES: u32 = 90;
        let scenario =
            generated::Scenario::new(step as f64 * COVERAGE_INTERVAL_SECONDS, amount, size);
        let mut cloudy = 0.0;
        // Uniform spacing in sin(latitude) gives each sample the same area.
        for row in 0..LATITUDE_BANDS {
            let y = (f64::from(row) + 0.5) / f64::from(LATITUDE_BANDS);
            let lat = (2.0 * y - 1.0).asin().to_degrees();
            let offset = if row % 2 == 0 { 0.25 } else { 0.75 };
            for col in 0..LONGITUDES {
                let lon = (f64::from(col) + offset) * 360.0 / f64::from(LONGITUDES) - 180.0;
                cloudy += f64::from(scenario.coverage_at(lon, lat));
            }
        }
        let coverage = cloudy / f64::from(LATITUDE_BANDS * LONGITUDES);
        self.coverage = Some((key, coverage));
        coverage
    }

    pub(crate) fn measure_footprint(
        &mut self,
        tab: usize,
        name: String,
        strip: &crate::pushbroom::ImageStrip,
        width_km: f64,
        scenario: &generated::Scenario,
        density: f32,
    ) {
        let mut blocked = 0.0;
        let mut count = 0;
        strip.surface_samples(width_km, |lon, lat| {
            let depth = scenario.optical_depth(lon, lat) * density;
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
    fn coverage_changes_over_time_and_increases_with_cloud_amount() {
        let mut weather = Weather::default();
        let observations =
            [0.0, 24.0, 48.0, 96.0, 168.0].map(|hours| weather.coverage(hours * 3_600.0, 0.5, 1.0));
        let low = observations.into_iter().fold(1.0_f64, f64::min);
        let high = observations.into_iter().fold(0.0_f64, f64::max);
        assert!(
            low > 0.0 && high < 1.0 && high - low > 0.035,
            "{observations:?}"
        );
        let maximum_count = weather.coverage(0.0, 1.0, 1.0);
        assert!(maximum_count > observations[0] && maximum_count < 0.90);
        assert!(weather.coverage(0.0, 0.5, 1.25) > observations[0]);
    }
}
