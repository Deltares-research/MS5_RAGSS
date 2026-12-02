"""Land (AHN DTM) and water-bed (Rijkswaterstaat bathymetry) elevation along a cross-section line.

The section line in RD (EPSG:28992) is rebuilt from the CPT positions: each CPT has an RD (x, y) and a pixel x in the
figure, so pixel x -> RD is a piecewise-linear interpolation through the CPTs (linearly extrapolated to the frame).
Both services are WCS 2.0.1 coverages that return float GeoTIFFs in m NAP; results are cached on disk.
"""
import hashlib
import os
import re
from pathlib import Path

import numpy as np
import requests

AHN_URL = "https://service.pdok.nl/rws/ahn/wcs/v1_0"
AHN_COVERAGE = "dtm_05m"
BATHY_URL = "https://geo.rijkswaterstaat.nl/services/ogc/gdr/bodemhoogte_1mtr_historie/ows"
BATHY_PREFIX = "bodemhoogte_1mtr_historie__bodemhoogte_1mtr_"
NODATA = 1e30
CELL_M = 5.0           # requested resolution; the sections are km long and the model grid is 128 columns
MAX_PIXELS = 1500


def cache_dir():
    d = Path(os.environ.get("MS5_ELEVATION_CACHE", Path(os.environ.get("MS5_DATA_ROOT", ".")) / "elevation_cache"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def section_line(cpt_pos, frame, n=128):
    """cpt_pos: [(pixel_x, rd_x, rd_y)] -> (n, 2) RD coordinates at the n model columns of the plot frame."""
    L, _, R, _ = frame
    pos = {}
    for px, x, y in cpt_pos:
        pos.setdefault(round(float(px)), (px, x, y))
    p = np.array(sorted(pos.values()), dtype=float)
    if len(p) < 2:
        return None
    cols = L + (np.arange(n) / (n - 1)) * (R - L)
    out = []
    for k in (1, 2):
        v = np.interp(cols, p[:, 0], p[:, k])
        lo = (p[1, k] - p[0, k]) / (p[1, 0] - p[0, 0])
        hi = (p[-1, k] - p[-2, k]) / (p[-1, 0] - p[-2, 0])
        v = np.where(cols < p[0, 0], p[0, k] + lo * (cols - p[0, 0]), v)
        v = np.where(cols > p[-1, 0], p[-1, k] + hi * (cols - p[-1, 0]), v)
        out.append(v)
    return np.stack(out, 1)


def get_coverage(url, coverage_id, bbox, axes=("x", "y"), scale_axes=("x", "y")):
    """GeoTIFF of one coverage over bbox=(xmin, ymin, xmax, ymax) in RD -> (array with NaN nodata, bbox) or None."""
    from rasterio.io import MemoryFile

    xmin, ymin, xmax, ymax = bbox
    nx = int(np.clip((xmax - xmin) / CELL_M, 4, MAX_PIXELS))
    ny = int(np.clip((ymax - ymin) / CELL_M, 4, MAX_PIXELS))
    key = hashlib.md5(f"{url}|{coverage_id}|{bbox}|{nx}|{ny}".encode()).hexdigest()
    cached = cache_dir() / f"{key}.npy"
    if cached.exists():
        a = np.load(cached)
        return a
    params = [("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"), ("coverageid", coverage_id),
              ("subset", f"{axes[0]}({xmin},{xmax})"), ("subset", f"{axes[1]}({ymin},{ymax})"),
              ("format", "image/tiff"), ("scalesize", f"{scale_axes[0]}({nx}),{scale_axes[1]}({ny})")]
    try:
        r = requests.get(url, params=params, timeout=180)
        ok = r.status_code == 200 and "xml" not in r.headers.get("content-type", "")
    except requests.RequestException as e:
        print("elevation request failed:", coverage_id, e)
        return None            # transient: do not cache
    if not ok:
        print("elevation request rejected:", coverage_id, re.sub(r"\s+", " ", r.text)[-200:])
        return None
    with MemoryFile(r.content) as m, m.open() as d:
        a = d.read(1).astype(np.float32)
    a[(a > NODATA) | ~np.isfinite(a)] = np.nan
    np.save(cached, a)
    return a


def sample(grid, bbox, xy):
    """Nearest-cell values of a north-up grid covering bbox at the RD points xy (n, 2)."""
    xmin, ymin, xmax, ymax = bbox
    h, w = grid.shape
    c = np.clip(((xy[:, 0] - xmin) / (xmax - xmin) * w).astype(int), 0, w - 1)
    r = np.clip(((ymax - xy[:, 1]) / (ymax - ymin) * h).astype(int), 0, h - 1)
    return grid[r, c]


def bathymetry_layers(n_latest=6):
    """Newest monthly bathymetry coverage ids (each mosaic only holds what was surveyed up to that month)."""
    cache = cache_dir() / "bathy_layers.txt"
    if not cache.exists():
        r = requests.get(BATHY_URL, params=dict(service="WCS", request="GetCapabilities"), timeout=120)
        r.raise_for_status()
        cache.write_text("\n".join(sorted(set(re.findall(rf"{BATHY_PREFIX}\d{{6}}", r.text)))), encoding="utf-8")
    return sorted(cache.read_text(encoding="utf-8").split(), reverse=True)[:n_latest]


def surfaces_along(xy, n_bathy=6, pad=100.0):
    """(dtm, bathy): elevation (m NAP) at each line point; NaN where there is no data. Bathy: newest survey wins."""
    bbox = (float(xy[:, 0].min() - pad), float(xy[:, 1].min() - pad),
            float(xy[:, 0].max() + pad), float(xy[:, 1].max() + pad))
    g = get_coverage(AHN_URL, AHN_COVERAGE, bbox)
    dtm = sample(g, bbox, xy) if g is not None else np.full(len(xy), np.nan, np.float32)
    bathy = np.full(len(xy), np.nan, np.float32)
    for cov in bathymetry_layers(n_bathy):
        g = get_coverage(BATHY_URL, cov, bbox, axes=("X", "Y"), scale_axes=("i", "j"))
        if g is not None:
            v = sample(g, bbox, xy)
            bathy = np.where(np.isnan(bathy), v, bathy)
        if not np.isnan(bathy).any():
            break
    return dtm.astype(np.float32), bathy.astype(np.float32)


def surface_raster(surfaces, z_range, h=64, w=128):
    """surfaces (2, w) elevations -> (2, h, w): 1 where the pixel lies at/below the DTM resp. the water bed."""
    zt, zb = z_range
    z = zt + (np.arange(h) / (h - 1)) * (zb - zt)
    out = np.zeros((2, h, w), dtype=np.float32)
    for k in range(2):
        e = surfaces[k]
        ok = np.isfinite(e)
        out[k][:, ok] = (z[:, None] <= e[None, ok]).astype(np.float32)
    return out
