"""Section figure images: plot-area crop and pixel <-> (distance, elevation) calibration."""
import re
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def parse_ticks(section_text, prefix):
    """Parse e.g. 'Depth ticks: 10, 5, 0, -5' (unicode minus allowed) -> list of floats."""
    for t in section_text or []:
        if t.lower().startswith(prefix):
            vals = re.findall(r"[-\u2212]?\d+(?:\.\d+)?", t.split(":", 1)[-1])
            if vals:
                return [float(v.replace("\u2212", "-")) for v in vals]
    return []


def _longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def find_plot_frame(img, dark=110, min_frac=0.35):
    """Locate the axes rectangle (left, top, right, bottom) in pixels from long dark lines.

    Matplotlib-style sections draw a spine on all sides; pick the outermost long horizontal/vertical
    lines whose length exceeds min_frac of the image side. Returns None when no frame is found.
    """
    g = np.asarray(img.convert("L"))
    H, W = g.shape
    d = g < dark
    rows = np.array([_longest_run(d[y]) for y in range(H)])
    cols = np.array([_longest_run(d[:, x]) for x in range(W)])
    ys = np.where(rows > min_frac * W)[0]
    xs = np.where(cols > min_frac * H * 0.5)[0]
    if len(ys) < 2 or len(xs) < 2:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def source_to_preview(bbox, src_w, src_h, rotation_cw):
    """Map a label bbox from source-image to preview-image coordinates (rotation in degrees clockwise)."""
    x0, y0, x1, y1 = bbox
    if rotation_cw == 90:
        return src_h - y1, x0, src_h - y0, x1
    if rotation_cw == 270:
        return y0, src_w - x1, y1, src_w - x0
    if rotation_cw == 180:
        return src_w - x1, src_h - y1, src_w - x0, src_h - y0
    return bbox


TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def _ocr_numbers(img, box, axis, scales=(3, 5), psms=(11, 12, 6)):
    """OCR integer tick labels inside box; returns list of (value, pixel_position along the axis)."""
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = TESS
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = img.crop((x0, y0, x1, y1)).convert("L")
    found = {}
    for sc in scales:
        big = crop.resize((crop.width * sc, crop.height * sc), Image.LANCZOS)
        for psm in psms:
            o = pytesseract.image_to_data(
                big, config=f"--psm {psm} -c tessedit_char_whitelist=0123456789-",
                output_type=pytesseract.Output.DICT)
            for t, l, tp, w, h, c in zip(o["text"], o["left"], o["top"], o["width"], o["height"], o["conf"]):
                t = t.strip()
                if re.fullmatch(r"-?\d+", t) and float(c) > 30:
                    pos = y0 + (tp + h / 2) / sc if axis == "z" else x0 + (l + w / 2) / sc
                    found[(float(t), round(pos / 4))] = (float(t), pos)
    return list(found.values())


def _robust_linear(pts, tol_frac=0.01):
    """Best linear fit value = a*pos + b over ticks via pair-wise RANSAC; returns (a, b, n_inliers) or None."""
    if len(pts) < 3:
        return None
    v = np.array([p[0] for p in pts])
    pos = np.array([p[1] for p in pts])
    span = max(np.ptp(v), 1.0)
    best = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if abs(pos[i] - pos[j]) < 5 or v[i] == v[j]:
                continue
            a = (v[i] - v[j]) / (pos[i] - pos[j])
            b = v[i] - a * pos[i]
            inl = np.abs(a * pos + b - v) < tol_frac * span
            if best is None or inl.sum() > best[2]:
                best = (a, b, int(inl.sum()), inl)
    if best is None or best[2] < 3:
        return None
    a, b, n, inl = best
    a, b = np.polyfit(pos[inl], v[inl], 1)
    return float(a), float(b), n


def calibrate_section(img):
    """Return dict(frame, x=(a,b), z=(a,b)) with value = a*pixel + b for the plot area, or None."""
    fr = None
    for dark in (110, 160, 210):
        fr = find_plot_frame(img, dark=dark)
        if fr and (fr[2] - fr[0]) > 0.5 * img.width and (fr[3] - fr[1]) > 0.3 * img.height:
            break
        fr = None
    if fr is None:
        return None
    L, T, R, B = fr
    zt = _ocr_numbers(img, (max(L - 120, 0), T - 15, L - 2, B + 15), "z")
    xt = _ocr_numbers(img, (L - 20, B + 2, R + 20, min(B + 70, img.height)), "x")
    zc, xc = _robust_linear(zt), _robust_linear(xt)
    if zc is None or xc is None:
        return dict(frame=fr, x=xc, z=zc, ok=False)
    return dict(frame=fr, x=xc[:2], z=zc[:2], n_x=xc[2], n_z=zc[2], ok=True)
