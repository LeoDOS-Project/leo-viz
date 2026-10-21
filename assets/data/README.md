# AOI Sampling Grids

## GDP

`gdp-2024.bin` contains normalized total GDP weights for the positive cells
of the 2024 band of `rast_gdpTot_1990_2024_30arcmin.tif`. The global WGS84
grid has 720 columns and 360 rows, starting at longitude -180 and latitude
90, with 0.5-degree cells. AOI locations are sampled in proportion to total
GDP per cell; radii and colors are sampled independently.

Source: Matti Kummu, Maria Kosonen and Sina Masoumzadeh Sayyar (2026),
*Data for: Downscaled gridded global dataset for Gross Domestic Product
(GDP) per capita at purchasing power parity (PPP) over 1990-2022
(updated to 1990-2024)*, version 4.
https://doi.org/10.5281/zenodo.18429133

License: Creative Commons Attribution 4.0 International (CC BY 4.0).
https://creativecommons.org/licenses/by/4.0/

Related publication: Kummu et al. (2025), *Downscaled gridded global dataset
for gross domestic product (GDP) per capita PPP over 1990-2022*, Scientific
Data 12, 178. https://doi.org/10.1038/s41597-025-04487-x

The original raster stores total GDP in 2021 international dollars at
purchasing power parity. This derived asset keeps only relative sampling
weights, without monetary units. Source MD5: b15267a8dd0f06e2de46859c15afb8d4.

To regenerate after downloading the source GeoTIFF:

```sh
uv run scripts/prepare-gdp-grid.py /path/to/rast_gdpTot_1990_2024_30arcmin.tif assets/data/gdp-2024.bin
```

Binary layout: `GDP1`, little-endian u16 width and height, then records of
little-endian u32 row-major cell index and f32 normalized GDP weight.

## Forests

`forest-2023.bin` is derived from Stefan Kern (2025), *MODIS Collection 6.1
global yearly Forest and Vegetation Cover Fraction Extension 02*, ICDC,
University of Hamburg, version 2024_fv0.01.
https://doi.org/10.25592/uhhfdm.16656

License: Creative Commons Attribution 4.0 International (CC BY 4.0).
https://creativecommons.org/licenses/by/4.0/

The source is the 2023 annual MODIS/Terra forest-cover fraction, covering
March 2023 to March 2024, aggregated from MOD44B.061 to 0.5-degree cells.
Original product: DiMiceli, C., Sohlberg, R., Townsend, J. (2024),
*MODIS/Terra Vegetation Continuous Fields Yearly L3 Global 250m SIN Grid V061*,
NASA EOSDIS Land Processes DAAC. https://doi.org/10.5067/MODIS/MOD44B.061

The derived grid retains 29,120 cells with at least 10% forest cover and
mean quality flag below 4 (excluding predominantly poor/doubtful retrievals).
Weights are proportional to forest fraction times spherical cell area, so
equal-angle cells near the poles are not overrepresented. Sampling is within
these coarse cells; AOIs are synthetic, not actual forest outlines or fire
detections. Radii, polygon shapes, and colors are generated independently.

Source file: `MODIS-TERRA_C6.1__MOD44B__ForestCoverFraction__LPDAAC__GLOBAL__0.5degree__UHAM-ICDC__20230306__fv0.01.nc`.
Source MD5: `4ecc0493b0f9a86cf3cc01fdd97effb6`.

```sh
uv run scripts/prepare-forest-grid.py /path/to/source.nc assets/data/forest-2023.bin
```

Binary layout matches the GDP grid, with magic `FOR1` instead of `GDP1`.
The generated asset is 232,968 bytes. Both grids are embedded in native and
WebAssembly builds; importing AOIs does not require network access.
