"""Generate surface land fractions from the bundled Natural Earth 1:10m coast network."""
import base64
import gzip
import json
import struct
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with gzip.open(root / "assets/aois/coast.aoi-data.json.gz") as source:
    network = json.load(source)["network"]
points = list(struct.iter_unpack("<ff", base64.b64decode(network["points"])))
offsets = [x for x, in struct.iter_unpack("<Q", base64.b64decode(network["offsets"]))]

# Scan south along each meridian starting in the Arctic Ocean. Coastlines
# are split at the antimeridian and inland lakes are excluded by the source.
width, height, samples = 288, 144, 8
cuts = [[] for _ in range(width * samples)]
for start, end in zip(offsets, offsets[1:]):
    for (x, y), (u, v) in zip(points[start:end-1], points[start+1:end]):
        a, b = [(lon + 180) * len(cuts) / 360 for lon in (x, u)]
        for col in range(round(min(a, b)), round(max(a, b))):
            lat = y + (v - y) * (col + 0.5 - a) / (b - a)
            cuts[col].append(round((90 - lat) * height * samples / 180))
land = [0] * (width * height)
for col, edges in enumerate(cuts):
    edges.sort()
    edges.append(height * samples)
    for start, end in zip(edges[::2], edges[1::2]):
        for row in range(start, end):
            land[(row // samples) * width + col // samples] += 1
(root / "src/weather/land.bin").write_bytes(bytes(round(255 * v / samples**2) for v in land))
