"""Raw section figures -> (plot-area image, well conditioning raster, text tokens) for the figure generator.

Deliberately simple: the plot frame is found from long dark lines, the elevation axis is calibrated from
detected tick marks plus a small hand-filled table (AXES), and CPT x-positions come from the label boxes
already stored in map_alignments.json.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cpt_lithology import N_LITH, cpt_to_profile, load_cpt
from section_images import find_plot_frame, source_to_preview

IMG_H, IMG_W = 64, 128
IMAGE_DIR = "linked_section_cpt_images"


def local_path(p, root=None):
    """Re-root a stored (Windows/UNC) path: keep the part from linked_section_cpt_images onwards, under root."""
    import os

    parts = str(p).replace("\\", "/").split("/")
    if IMAGE_DIR in parts:
        root = Path(root or os.environ.get("MS5_DATA_ROOT", "."))
        return root.joinpath(*parts[parts.index(IMAGE_DIR):])
    return Path("/".join(parts))


def tick_rows(img, frame, strip=8):
    """Rows (pixel y) of short horizontal tick marks just left of the frame."""
    g = np.asarray(img.convert("L"))
    L, T, R, B = frame
    s = g[T - 3:B + 4, max(L - strip - 1, 0):L - 1] < 130
    dark = s.mean(1) > 0.6
    rows, cur = [], []
    for i, v in enumerate(dark):
        if v:
            cur.append(i + T - 3)
        elif cur:
            rows.append(float(np.mean(cur)))
            cur = []
    if cur:
        rows.append(float(np.mean(cur)))
    return rows


# (report-id prefix, figure) -> dict(frame override, first tick value, value change per tick, sign convention)
# value is elevation in m (NAP); mbs axes are given as depth and converted with elevation = -depth.
AXES = {
    # Borssele II: frame and two ticks read from the figure (10 m NAP at top, bottom tick at frame bottom)
    ("11209639-004-GEO-0001", "#/pictures/38"): dict(frame=(40, 98, 1990, 878), two_point=((98, 10.0), (878, -30.0))),
    ("11209639-004-GEO-0001", "#/pictures/40"): dict(frame=(35, 101, 2043, 895), two_point=((101, 10.0), (895, -40.0))),
    # Terneuzen: depth in m below surface, first detected tick = 0, one tick per 10 m
    ("11209639-013-GEO-0001", "#/pictures/40"): dict(first=0.0, step=10.0, mbs=True),
    ("11209639-013-GEO-0001", "#/pictures/42"): dict(first=0.0, step=10.0, mbs=True),
    ("11209639-013-GEO-0001", "#/pictures/44"): dict(first=0.0, step=10.0, mbs=True),
    # Sloehaven: m NAP, first detected tick = 10, one tick per -10 m
    ("11209639-013-GEO-0002", "#/pictures/53"): dict(first=10.0, step=-10.0),
    ("11209639-013-GEO-0002", "#/pictures/56"): dict(first=10.0, step=-10.0),
    ("11209639-013-GEO-0002", "#/pictures/63"): dict(first=10.0, step=-10.0),
    # Eemshaven
    ("11209639-004-GEO-0004", "#/pictures/49"): dict(first=0.0, step=-10.0),
    ("11209639-004-GEO-0004", "#/pictures/51"): dict(first=0.0, step=-10.0),
    ("11209639-004-GEO-0004", "#/pictures/53"): dict(first=10.0, step=-10.0),
    ("11209639-004-GEO-0004", "#/pictures/55"): dict(two_point=((115, 10.0), (1141, -40.0))),
}


def z_calibration(img, frame, cfg):
    """Return (a, b): elevation = a * pixel_y + b (regular tick grid fit tolerant to missing ticks)."""
    if "two_point" in cfg:
        (p0, v0), (p1, v1) = cfg["two_point"]
        a = (v1 - v0) / (p1 - p0)
        return a, v0 - a * p0
    rows = np.asarray(tick_rows(img, frame))
    if len(rows) < 2:
        return None
    diffs = np.diff(rows)
    d = np.median(diffs[diffs < 1.5 * diffs.min()])
    idx = np.round((rows - rows[0]) / d)
    vals = cfg["first"] + idx * cfg["step"]
    if cfg.get("mbs"):
        vals = -vals
    a, b = np.polyfit(rows, vals, 1)
    return float(a), float(b)


def build_figure_samples(map_alignments_path, cpt_dir, samples_text=None, axes=None):
    """One sample per linked section figure with a calibrated image. Returns list of dict."""
    axes = AXES if axes is None else axes
    data = json.loads(Path(map_alignments_path).read_text(encoding="utf-8"))
    out, seen = [], set()
    for report, doc in data["documents"].items():
        for map_id, m in doc["maps"].items():
            for al in m["geometry"].get("alignments", []):
                for fig_id, s in al.get("sections", {}).items():
                    key = (report[:21], fig_id)
                    if s.get("cpts") is None or key in seen or key not in axes:
                        continue
                    cfg = axes[key]
                    img = Image.open(local_path(s["image_preview_path"])).convert("RGB")
                    frame = cfg.get("frame") or find_plot_frame(img, dark=160)
                    cal = z_calibration(img, frame, cfg)
                    if cal is None:
                        print("no z calibration for", key)
                        continue
                    seen.add(key)
                    L, T, R, B = frame
                    si = s["source_image"]
                    points, cpt_pos = [], []
                    for c in s["cpts"]:
                        bro = (c.get("bro_lookup") or {}).get("bro_id")
                        p = Path(cpt_dir) / f"{bro}.json"
                        if not bro or not p.exists():
                            continue
                        cpt = load_cpt(p)
                        prof = cpt_to_profile(cpt) if cpt else None
                        if prof is None:
                            continue
                        bx = c["observation"]["bbox"]
                        x0, _, x1, _ = source_to_preview(bx, si["source_width"], si["source_height"],
                                                         si.get("rotation_clockwise_degrees", 0))
                        xpix = (x0 + x1) / 2
                        cpt_pos.append((xpix, cpt["x"], cpt["y"]))
                        for z, lith in zip(*prof):
                            points.append([xpix, cpt["y"], float(z), int(lith)])
                    if len(points) == 0:
                        continue
                    a, b = cal
                    out.append(dict(
                        key=key, report=report, fig_id=fig_id, frame=frame, z_cal=cal,
                        image=np.asarray(img.crop((L, T, R, B)).resize((IMG_W, IMG_H), Image.LANCZOS)),
                        points=np.asarray(points, dtype=np.float32),   # [x_pixel, y_rd, z_nap, lithology]
                        cpt_pos=cpt_pos,                               # [(x_pixel, x_rd, y_rd)] per CPT
                        z_range=(a * T + b, a * B + b),               # elevation at top / bottom of the frame
                        caption=s.get("source", {}).get("caption", "")))
    return out


def rasterise(points, frame, z_range, h=IMG_H, w=IMG_W, n_lith=N_LITH, half_width=1):
    """Points [x_pixel, y, z, lith] -> (n_lith + 1, h, w): lithology one-hot columns and occupancy."""
    L, T, R, B = frame
    g = np.zeros((n_lith + 1, h, w), dtype=np.float32)
    zt, zb = z_range
    col = ((points[:, 0] - L) / (R - L) * (w - 1)).round().astype(int)
    row = ((points[:, 2] - zt) / (zb - zt) * (h - 1)).round().astype(int)
    ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    for c, r, lith in zip(col[ok], row[ok], points[ok, 3].astype(int)):
        sl = slice(max(c - half_width, 0), min(c + half_width + 1, w))
        g[lith, r, sl] = 1.0
        g[n_lith, r, sl] = 1.0
    return g


N_COND = N_LITH + 1 + 2   # lithology one-hot + CPT occupancy + below-DTM + below-water-bed


def attach_surfaces(samples, offline=False):
    """Add s["line"] (n, 2 RD coordinates per column) and s["surfaces"] (2, n): DTM and bathymetry in m NAP (NaN = none)."""
    from elevation import section_line, surfaces_along

    for s in samples:
        line = section_line(s["cpt_pos"], s["frame"], IMG_W)
        s["line"] = line
        if line is None or offline:
            s["surfaces"] = np.full((2, IMG_W), np.nan, dtype=np.float32)
            continue
        dtm, bathy = surfaces_along(line)
        s["surfaces"] = np.stack([dtm, fill_bathymetry(bathy, dtm, s)])
    return samples


def fill_bathymetry(bathy, dtm, s):
    """Fill water-bed gaps (columns with neither DTM nor bathymetry): a CPT's top counts as water bed there,
    then linear interpolation between known columns and constant extrapolation at the ends.
    Columns with a DTM value (land) are left untouched; sections without any water bed stay NaN."""
    bathy = bathy.copy()
    gap = np.isnan(bathy) & np.isnan(dtm)
    L, _, R, _ = s["frame"]
    pts = s["points"]
    if len(pts):
        cols = ((pts[:, 0] - L) / (R - L) * (len(bathy) - 1)).round().astype(int)
        for c in np.unique(cols):
            if 0 <= c < len(bathy) and gap[c]:
                bathy[c] = pts[cols == c, 2].max()
    known = np.isfinite(bathy)
    if not known.any():
        return bathy
    x = np.arange(len(bathy))
    fill = gap & ~known
    bathy[fill] = np.interp(x[fill], x[known], bathy[known])
    return bathy


def cond_raster(s):
    """Model input layer of one section: CPT lithology + occupancy (rasterise) and the DTM / bathymetry fills."""
    from elevation import surface_raster

    surf = s.get("surfaces")
    if surf is None:
        surf = np.full((2, IMG_W), np.nan, dtype=np.float32)
    return np.concatenate([rasterise(s["points"], s["frame"], s["z_range"]),
                           surface_raster(surf, s["z_range"], IMG_H, IMG_W)])
