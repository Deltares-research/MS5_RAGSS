"""Build per-section samples (wells projected on a section line) from map_alignments.json."""
import json
from pathlib import Path

import numpy as np

from ms5_ragss.ml.cpt_lithology import cpt_to_profile, load_cpt

MIN_CPTS = 3


def iter_sections(map_alignments_path):
    """Yield (report, map_id, fig_id, section_dict) for every linked section."""
    data = json.loads(Path(map_alignments_path).read_text(encoding="utf-8"))
    for report, doc in data["documents"].items():
        for map_id, m in doc["maps"].items():
            for al in m.get("geometry", {}).get("alignments", []):
                for fig_id, s in al.get("sections", {}).items():
                    if s.get("cpts") is not None:
                        yield report, map_id, fig_id, al, s


def section_bro_ids(section):
    ids = list(section.get("alignment_fit", {}).get("bro_ids") or [])
    for c in section.get("cpts", []):
        bid = (c.get("bro_lookup") or {}).get("bro_id") or c.get("bro_id")
        if bid and bid not in ids:
            ids.append(bid)
    return ids


def project_wells(xy):
    """Project RD points on their principal axis; returns (along [m], offset [m], azimuth deg)."""
    xy = np.asarray(xy, dtype=float)
    c = xy.mean(0)
    _, _, vt = np.linalg.svd(xy - c, full_matrices=False)
    ax = vt[0]
    if ax[0] < 0 or (ax[0] == 0 and ax[1] < 0):
        ax = -ax
    rel = xy - c
    along = rel @ ax
    offset = rel @ np.array([-ax[1], ax[0]])
    return along, offset, float(np.degrees(np.arctan2(ax[0], ax[1])) % 180)


def build_sections(map_alignments_path, cpt_dir, step=0.25):
    """Return list of section samples; also returns audit rows."""
    cpt_dir = Path(cpt_dir)
    samples, audit = [], []
    for report, map_id, fig_id, al, s in iter_sections(map_alignments_path):
        ids = section_bro_ids(s)
        wells, missing = [], 0
        for bid in ids:
            p = cpt_dir / f"{bid}.json"
            cpt = load_cpt(p) if p.exists() else None
            prof = cpt_to_profile(cpt, step) if cpt else None
            if prof is None:
                missing += 1
                continue
            wells.append(dict(name=bid, x=cpt["x"], y=cpt["y"], z=prof[0], lith=prof[1]))
        row = dict(report=report[:30], fig=fig_id, labelled=len(ids), usable=len(wells), missing=missing,
                   has_text=bool(s.get("section_text")), caption=bool(s.get("source", {}).get("caption")))
        audit.append(row)
        if len(wells) < MIN_CPTS:
            continue
        along, offset, az = project_wells([[w["x"], w["y"]] for w in wells])
        for w, a, o in zip(wells, along, offset):
            w["along"], w["offset"] = float(a), float(o)
        samples.append(dict(
            report=report, map_id=map_id, fig_id=fig_id, azimuth=az, wells=wells,
            caption=s.get("source", {}).get("caption", ""),
            section_text=s.get("section_text", []),
            nearby_text=[t["text"] for t in s.get("nearby_pdf_text", [])],
        ))
    best = {}
    for smp in samples:  # the same figure can be linked from several maps; keep the best-covered one
        key = (smp["report"], smp["fig_id"])
        if key not in best or len(smp["wells"]) > len(best[key]["wells"]):
            best[key] = smp
    return list(best.values()), audit
