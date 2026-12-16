"""Resample GMT's pixel-registered SRTM15+ v2.7 grid to the weather grid.

Download https://oceania.generic-mapping-tools.org/server/earth/earth_relief/earth_relief_30m_p.grd
and run uv run --with h5py scripts/weather-relief.py earth_relief_30m_p.grd
Tozer et al. (2019), https://doi.org/10.1029/2019EA000658
"""
from pathlib import Path
import sys

import h5py
import numpy as np


def weights(count, size):
    # Fractional overlap of source pixels with each destination cell.
    edges = np.linspace(0, count, size + 1)
    return np.diff(np.clip(edges[:, None] - np.arange(count), 0, 1), axis=0)


with h5py.File(sys.argv[1]) as source:
    lat, lon, z = source["lat"][:], source["lon"][:], source["z"]
    assert z.shape == (360, 720) and lat[0] == -89.75 and lon[0] == -179.75
    height = np.maximum(0, z[:] * z.attrs["scale_factor"])

rows = weights(len(lat), 144) * np.cos(np.radians(lat))
columns = weights(len(lon), 288)
mean = (rows @ height @ columns.T) / (rows.sum(1)[:, None] * columns.sum(1))
# Store from north to south in units of 25 metres.
path = Path(__file__).resolve().parents[1] / "src/weather/relief.bin"
path.write_bytes(np.rint(mean[::-1] / 25).clip(0, 255).astype("u1").tobytes())
