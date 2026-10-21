# LEO Constellation Visualizer

A satellite constellation visualization tool built with Rust and egui.

## Features

- Walker Delta and Star constellation configurations
- Real-time TLE satellite tracking (Starlink, OneWeb, Iridium, GPS, etc.)
- Multi-planet support (Earth, Mars, Moon, and other solar system bodies)
- 3D globe view with GPU-accelerated rendering
- Torus topology view for constellation analysis
- Ground track visualization
- Inter-satellite link routing visualization
- Coverage analysis
- Fading pushbroom imaging swaths, with duration and width under Display > Constellations
- GDP- and forest-weighted AOIs with circular or randomized polygon shapes, imported from Ground

## Building

```bash
cargo build --release
```

Pushbroom durations use simulation seconds. In Ground, expand "GDP AOI" or
"Forest AOI" to set the count, radius range, random seed, and "Randomize shapes".
Imports default to 1,000 circles, with a limit of 50,000 per group. Randomized
shapes are convex polygons with varied vertex counts, proportions, and orientation.
Regenerating replaces only that dataset's group, preserving the other group
and manually added AOIs. Routing, SpaceCoMP, and pass predictions use the shape
boundaries. "Show AOI labels" toggles labels independently of the areas.
"Same color" and its swatch override all AOI colors immediately; disabling it
restores their individual colors.

Both datasets work offline on Earth: GDP uses a 2024 total-GDP grid, and forests
use a 2023 MODIS forest-cover grid. Forest AOIs are synthetic monitoring regions,
not mapped forest boundaries or active-fire detections. Dataset attribution and
regeneration instructions are in [assets/data/README.md](assets/data/README.md).

## TODO

### Features

- Ability to see other planets around the one currently being viewed. When
zoomed out, we should be able to see the solar system.
- Clicking another planet should make that planet be focused instead.
- Camera tilt (Ctrl+drag) with perspective projection for viewing satellites from the side
- Lambert solver for orbit transfer visualization (satellite maneuvers between orbits)
- Two-impulse rendezvous planning (engine burns to move a satellite to meet another)

### Realism

- Euler-Hill relative motion for formation flying (drift modeling within tight clusters)
- WGS84 ellipsoid model for precise ground track lat/lon
- Per-satellite NRLMSISE-00 atmosphere drag (varies by position, time, solar activity) via leodos-lib42
- EGM96 spherical harmonic gravity model via leodos-lib42
- NASA 42 numerical integration propagator via leodos-lib42 (full force models: drag, solar pressure, higher-order gravity)
- Lunar gravitational perturbations on satellite orbits
- Precession/nutation frame transforms for long-term coordinate accuracy
- Lagrange point visualization for cislunar orbits

## Image Credits

Planet textures are from:

**[Solar System Scope](https://www.solarsystemscope.com/textures/)** (CC BY 4.0)
- Earth, Moon, Mars, Mercury, Venus, Jupiter, Saturn, Sun (2K, 8K)
- Stars, Stars + Milky Way (2K, 8K)

**[Solar System in 16K Texture Pack](https://www.artstation.com/marketplace/p/5oNl/solar-system-in-16k-texture-pack)** by Textures for Planets
- Earth (21K diffuse, 16K clouds, normal, specular, cities)
- Mercury (16K diffuse, normal, specular, roughness, displacement)
- Venus (16K diffuse, normal, roughness, displacement)

**[Steve Albers' Planetary Maps](https://stevealbers.net/albers/sos/sos.html)**
- Ganymede (4K, Bjorn Jonsson modified)
- Io (2K, Voyager + Galileo composite)
- Europa (4K, Juno data)
- Charon (8K)
- Enceladus (8K, Cassini)

**[Askaniy on DeviantArt](https://www.deviantart.com/askaniy)** (CC BY 3.0)
- Titan True Color Map (2K, Cassini infrared + Huygens data)
- Triton Texture Map (2K, Voyager 2 calibrated color)
- Phobos Texture Map (2K, Mars Express)

**[Oleg-Pluton on DeviantArt](https://www.deviantart.com/oleg-pluton)**
- Mimas Texture Map (2K, Cassini)

**[FarGetaNik on DeviantArt](https://www.deviantart.com/fargetanik)**
- Iapetus Truecolor Texture Map (2K, Cassini)

**[Bjorn Jonsson's Planetary Maps](https://bjj.mmedia.is/)**
- Callisto (4K)

**[Celestia Project](https://github.com/CelestiaProject/CelestiaContent)** (GPL)
- Vesta (4K, Dawn mission mosaic)

**[NASA Science Assets](https://assets.science.nasa.gov/)**
- Additional planetary imagery

## TLE Data

Real-time satellite tracking data is fetched from
[CelesTrak](https://celestrak.org/) maintained by Dr. T.S. Kelso.
- ISS, Starlink, OneWeb, Kuiper
- Iridium, Iridium NEXT, Globalstar, Orbcomm
- GPS, Galileo, GLONASS, Beidou
- Molniya, Planet
- ...
