"""Convert raw CPT curves (BRO JSON) into discrete lithology classes."""
import json
from pathlib import Path

import numpy as np

LITH_NAMES = ["peat/organic clay", "clay", "silt mixtures", "sand mixtures", "sand"]
N_LITH = len(LITH_NAMES)

GAMMA = 18.0  # kN/m3, assumed bulk unit weight
GAMMA_W = 9.81
PA = 100.0  # kPa


def load_cpt(path):
    """Load a BRO CPT JSON; returns dict with x, y, surface, depth, qc (MPa), rf (%) or None if unusable."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if not d.get("coordinates") or not d.get("penetration_length") or not d.get("tip"):
        return None
    depth = np.asarray(d["penetration_length"], dtype=float)
    qc = np.asarray(d["tip"], dtype=float)
    fs = np.asarray(d["friction"], dtype=float) if d.get("friction") else None
    rf = np.asarray(d["friction_nbr"], dtype=float) if d.get("friction_nbr") else None
    if rf is None and fs is not None:
        rf = 100.0 * fs / np.maximum(qc, 1e-3)
    if rf is None or not (len(depth) == len(qc) == len(rf)):
        return None
    ref = d.get("local_reference_level")
    surface = float(ref) if ref is not None and d.get("vertical_datum") == "NAP" else np.nan
    return dict(
        name=d.get("name") or Path(path).stem,
        x=float(d["coordinates"][0]), y=float(d["coordinates"][1]),
        surface=surface, depth=depth, qc=qc, rf=rf,
    )


def robertson_ic(depth, qc, rf, water_table=1.0):
    """Robertson & Wride (1998) soil behaviour type index (qt ~ qc, no u2)."""
    qt = np.maximum(qc * 1000.0, 1.0)  # kPa
    sig_v = GAMMA * depth
    u0 = GAMMA_W * np.maximum(depth - water_table, 0.0)
    sig_v_eff = np.maximum(sig_v - u0, 1.0)
    n = np.full_like(depth, 1.0)
    for _ in range(5):
        Qt = np.maximum((qt - sig_v) / PA * (PA / sig_v_eff) ** n, 1e-2)
        Fr = np.maximum(rf, 0.01)
        ic = np.sqrt((3.47 - np.log10(Qt)) ** 2 + (np.log10(Fr) + 1.22) ** 2)
        n = np.clip(0.381 * ic + 0.05 * sig_v_eff / PA - 0.15, 0.5, 1.0)
    return ic


def ic_to_class(ic):
    """Map Ic to the 5 lithology classes (Robertson SBT zones merged)."""
    return np.digitize(ic, [2.05, 2.6, 2.95, 3.6])


def cpt_to_profile(cpt, step=0.25):
    """Resample a CPT to a fixed depth step: returns (z_nap, class) arrays, majority class per bin."""
    if np.isnan(cpt["surface"]):
        return None
    depth = cpt["depth"]
    cls = ic_to_class(robertson_ic(np.maximum(depth, 0.05), cpt["qc"], cpt["rf"]))
    edges = np.arange(0.0, depth.max() + step, step)
    idx = np.digitize(depth, edges) - 1
    zs, out = [], []
    for i in np.unique(idx):
        out.append(np.bincount(cls[idx == i], minlength=N_LITH).argmax())
        zs.append(cpt["surface"] - (edges[i] + step / 2))
    return np.asarray(zs), np.asarray(out, dtype=int)
