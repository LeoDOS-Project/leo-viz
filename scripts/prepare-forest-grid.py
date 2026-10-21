# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Extract forest-area sampling weights from ICDC's 2023 MODIS CMG grid."""

import argparse
import hashlib
import struct
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file


SOURCE_MD5 = "4ecc0493b0f9a86cf3cc01fdd97effb6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if hashlib.md5(args.input.read_bytes()).hexdigest() != SOURCE_MD5:
        raise ValueError("Expected the unmodified ICDC 2023 MODIS source file")
    with netcdf_file(args.input, mmap=False) as src:
        lat = src.variables["lat"][:].astype(np.float64)
        lon = src.variables["lon"][:].astype(np.float64)
        cover = src.variables["forestcoverfraction"][0].astype(np.float64)
        quality_var = src.variables["qualityflag"]
        if not np.isclose(quality_var.scale_factor, 0.01):
            raise ValueError("Unexpected quality flag scale")
        quality = quality_var[0].astype(np.int32)
    rows = np.argsort(-lat)
    cols = np.argsort(lon)
    lat, lon = lat[rows], lon[cols]
    if not np.allclose(lat, np.arange(89.75, -90, -0.5)):
        raise ValueError("Expected a global 0.5-degree latitude grid")
    if not np.allclose(lon, np.arange(-179.75, 180, 0.5)):
        raise ValueError("Expected a global 0.5-degree longitude grid")
    cover = cover[np.ix_(rows, cols)]
    quality = quality[np.ix_(rows, cols)]
    valid = (cover >= 10) & (cover <= 100) & (quality >= 100) & (quality < 400)
    # Equal-angle cells shrink towards the poles; weight by forest area.
    weights = np.where(valid, cover * np.cos(np.deg2rad(lat[:, None])), 0).ravel()
    indices = np.flatnonzero(weights > 0)
    weights = weights[indices] / weights.sum()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as out:
        out.write(b"FOR1")
        out.write(struct.pack("<HH", 720, 360))
        for index, weight in zip(indices, weights):
            out.write(struct.pack("<If", int(index), float(weight)))
    print(f"Wrote {len(indices)} forest cells ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
