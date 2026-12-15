//! Moist processes in eight equal-mass slabs. Water species are kg/kg,
//! temperature is °C and pressure is hPa. Rates are per half-hour step.

pub(super) const N: usize = 8;
pub(super) const PRESSURE: [f32; N] = [950., 850., 750., 650., 550., 450., 350., 250.];
// Latent heats divided by the specific heat of air, in kelvin.
const VAPORIZATION: f32 = 2490.;
const FUSION: f32 = 333.;

#[derive(Clone, Copy, Default)]
pub(super) struct Layer {
    pub temperature: f32,
    pub vapour: f32,
    pub liquid: f32,
    pub ice: f32,
    pub rain: f32,
    pub snow: f32,
}

fn frozen(t: f32) -> f32 {
    (-t / 30.).clamp(0., 1.)
}

pub(super) fn saturation(t: f32, pressure: f32) -> f32 {
    // Interpolate the water and ice saturation curves in mixed-phase air.
    let ice = frozen(t);
    let e = 6.112 * ((17.67 + 4.79 * ice) * t / (t + 243.5 + 29.12 * ice)).exp();
    0.622 * e / (pressure - 0.378 * e)
}

// Mean of the positive part of a uniformly distributed saturation excess.
fn condensate(excess: f32, width: f32) -> f32 {
    if excess >= width {
        excess
    } else if excess <= -width {
        0.
    } else {
        (excess + width).powi(2) / (4. * width)
    }
}

// A small fraction of a grid cell has more variable humidity. This lets
// moist pockets condense in otherwise clear air. Both distributions have
// the same mean. Narrow the core to preserve the original total variance.
fn subgrid_condensate(excess: f32, width: f32) -> f32 {
    const FRACTION: f32 = 0.055;
    const SCALE: f32 = 1.75;
    let core_scale = ((1. - FRACTION * SCALE * SCALE) / (1. - FRACTION)).sqrt();
    let core = condensate(excess, width * core_scale);
    let pockets = condensate(excess, width * SCALE);
    core + FRACTION * (pockets - core)
}

impl Layer {
    pub fn adjust(&mut self, pressure: f32, spread: f32) -> f32 {
        // Linearized saturation adjustment includes heating from freezing
        // existing drops.
        let t = self.temperature;
        let q = saturation(t, pressure);
        let fraction = frozen(t);
        let b = 243.5 + 29.12 * fraction;
        let slope = q * (17.67 + 4.79 * fraction) * b / (t + b).powi(2) * (1. + 0.378 / 0.622 * q);
        let response = 1. / (1. + (VAPORIZATION + FUSION * fraction) * slope);
        let cloud = self.liquid + self.ice;
        let freeze = FUSION * (cloud * fraction - self.ice);
        let excess = cloud + (self.vapour - q - slope * freeze) * response;
        let width = spread * q * response;
        let amount = subgrid_condensate(excess, width).min(cloud + self.vapour);
        let new_ice = amount * fraction;
        let warming = VAPORIZATION * (amount - cloud) + FUSION * (new_ice - self.ice);
        self.vapour = (self.vapour + cloud - amount).max(0.);
        self.liquid = amount - new_ice;
        self.ice = new_ice;
        self.temperature += warming;
        warming
    }

    // Equivalent liquid path for visible extinction. Effective radii of
    // 12 µm for drops and 25 µm for ice, independent of the layer index.
    pub fn optical_water(&self) -> f32 {
        self.liquid + 0.48 * self.ice
    }
}

// Exchange equal masses between neighbouring layers. A parcel cools on
// ascent while the compensating descending air warms by the same amount.
// Bound the exchanged fraction to avoid overturning a slab in one step.
pub(super) fn overturn(layers: &mut [Layer; N], lift: f32) {
    // Dry adiabatic temperature differences from the hypsometric thickness
    // of each pair of 100 hPa slabs at typical tropospheric temperatures.
    const DRY: [f32; N - 1] = [9.2, 10.1, 11.3, 12.8, 14.8, 17.7, 22.4];
    for (k, drop) in DRY.into_iter().enumerate() {
        let (below, above) = layers.split_at_mut(k + 1);
        let (lo, hi) = (&mut below[k], &mut above[0]);
        // Compare ascending parcel temperature after condensation with the
        // environment. Unsaturated parcels must first reach saturation.
        let parcel = lo.temperature - drop;
        let qs = saturation(parcel, PRESSURE[k + 1]);
        let latent = VAPORIZATION * (lo.vapour - qs).max(0.) / (1. + VAPORIZATION * 0.07 * qs);
        let buoyancy = (parcel + latent - hi.temperature).max(0.);
        let fraction = (0.055 * buoyancy + lift.max(0.) * (1. - 0.09 * k as f32)).min(0.35);
        if fraction <= 0. {
            continue;
        }
        let heat = fraction * (parcel - hi.temperature);
        lo.temperature -= heat;
        hi.temperature += heat;
        let transfer = |a: &mut f32, b: &mut f32| {
            let flux = fraction * (*a - *b);
            *a -= flux;
            *b += flux;
        };
        transfer(&mut lo.vapour, &mut hi.vapour);
        transfer(&mut lo.liquid, &mut hi.liquid);
        transfer(&mut lo.ice, &mut hi.ice);
    }
}

// Convert cloud condensate to falling water. Sweep downwards so precipitation
// can traverse multiple levels, evaporate in dry air and reach the surface.
// Equal pressure thickness means no mass conversion at internal interfaces.
pub(super) fn precipitate(layers: &mut [Layer; N]) -> [f32; 2] {
    let (mut rain, mut snow) = (0., 0.);
    for (k, l) in layers.iter_mut().enumerate().rev() {
        let drops = 0.46 * (l.liquid - 0.000012).max(0.);
        let crystals = 0.31 * (l.ice - 0.000008).max(0.);
        l.liquid -= drops;
        l.ice -= crystals;
        l.rain += rain + drops;
        l.snow += snow + crystals;
        if l.rain + l.snow == 0. {
            continue;
        }
        // Melting/freezing cannot carry the air past the freezing point.
        let melt = (l.temperature / FUSION).clamp(-l.rain, l.snow);
        l.rain += melt;
        l.snow -= melt;
        l.temperature -= FUSION * melt;
        let deficit = (saturation(l.temperature, PRESSURE[k]) - l.vapour).max(0.);
        let evaporation = l.rain.min(0.14 * deficit);
        let sublimation = l.snow.min(0.09 * (deficit - evaporation));
        l.rain -= evaporation;
        l.snow -= sublimation;
        l.vapour += evaporation + sublimation;
        l.temperature -= VAPORIZATION * (evaporation + sublimation) + FUSION * sublimation;
        rain = 0.90 * l.rain;
        snow = 0.61 * l.snow;
        l.rain -= rain;
        l.snow -= snow;
    }
    [rain, snow]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn water(l: &Layer) -> f32 {
        l.vapour + l.liquid + l.ice + l.rain + l.snow
    }
    fn energy(l: &Layer) -> f32 {
        l.temperature + VAPORIZATION * l.vapour - FUSION * (l.ice + l.snow)
    }

    #[test]
    fn humidity_variability_adds_thin_cloud_at_the_margins() {
        let thin = subgrid_condensate(-1.5, 1.);
        assert!(thin > 0. && thin < 0.01);
        assert_eq!(subgrid_condensate(-3., 1.), 0.);
        assert_eq!(subgrid_condensate(3., 1.), 3.);
        assert_eq!(subgrid_condensate(0., 0.), 0.);
    }

    #[test]
    fn freezing_and_sublimation_conserve_water_and_enthalpy() {
        for t in [-38., -14., 6.] {
            let mut l = Layer {
                temperature: t,
                vapour: saturation(t, 550.),
                liquid: 0.0007,
                ice: 0.0001,
                ..Layer::default()
            };
            let before = l;
            l.adjust(550., 0.12);
            assert!((water(&l) - water(&before)).abs() < 1e-8);
            assert!((energy(&l) - energy(&before)).abs() < 1e-5);
            assert_eq!(l.ice > 0., t < 0.);
            assert_eq!(l.liquid > 0., t > -30.);
        }
    }

    #[test]
    fn buoyant_parcels_transport_water_upwards() {
        let mut layers = [Layer::default(); N];
        layers[0].temperature = 24.;
        layers[0].vapour = 0.017;
        layers[1].temperature = 14.;
        let total: f32 = layers.iter().map(energy).sum();
        overturn(&mut layers, 0.);
        assert!(layers[1].vapour > 0.);
        assert!((layers.iter().map(water).sum::<f32>() - 0.017).abs() < 1e-8);
        assert!((layers.iter().map(energy).sum::<f32>() - total).abs() < 1e-4);
        let mut stable = [Layer::default(); N];
        stable[0].vapour = 0.002;
        overturn(&mut stable, 0.);
        assert_eq!(stable[1].vapour, 0.);
    }

    #[test]
    fn precipitation_melts_and_evaporates_before_leaving_the_column() {
        let mut layers = [Layer::default(); N];
        layers[2].temperature = -12.;
        layers[2].snow = 0.002;
        layers[1].temperature = 5.;
        layers[0].temperature = 8.;
        // In a completely dry column the entire shower evaporates.
        let mut dry = layers;
        assert_eq!(precipitate(&mut dry), [0., 0.]);
        assert!((dry.iter().map(water).sum::<f32>() - 0.002).abs() < 1e-8);
        // Repeat with humid low layers so some rain reaches the surface.
        for k in 0..2 {
            layers[k].vapour = 0.8 * saturation(layers[k].temperature, PRESSURE[k]);
        }
        let initial_water: f32 = layers.iter().map(water).sum();
        let initial: f32 = layers.iter().map(energy).sum();
        let [rain, snow] = precipitate(&mut layers);
        assert!(rain > 0. && snow == 0.);
        assert!(layers[1].temperature < 5. && layers[1].vapour > 0.);
        assert!((layers.iter().map(water).sum::<f32>() + rain + snow - initial_water).abs() < 1e-8);
        assert!((layers.iter().map(energy).sum::<f32>() - initial).abs() < 1e-5);
    }
}
