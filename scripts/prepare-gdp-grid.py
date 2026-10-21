# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "rasterio"]
# ///
"""Extract the 2024 GDP sampling weights from Kummu et al.'s 0.5-degree grid."""

import argparse
import struct
from pathlib import Path

import numpy as np
import rasterio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with rasterio.open(args.input) as src:
        if (src.width, src.height, src.crs.to_epsg()) != (720, 360, 4326):
            raise ValueError("Expected the global 720 x 360 WGS84 grid")
        if not np.allclose(tuple(src.transform)[:6], (0.5, 0, -180, 0, -0.5, 90)):
            raise ValueError("Unexpected grid transform")
        if src.count != 35:
            raise ValueError("Expected annual bands 1990-2024")
        grid = src.read(35, masked=True).filled(0).astype(np.float64).ravel()
    valid = np.isfinite(grid) & (grid > 0)
    indices = np.flatnonzero(valid)
    weights = grid[valid] / grid[valid].sum()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as out:
        out.write(b"GDP1")
        out.write(struct.pack("<HH", 720, 360))
        for index, weight in zip(indices, weights):
            out.write(struct.pack("<If", int(index), float(weight)))
    print(f"Wrote {len(indices)} positive GDP cells ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
