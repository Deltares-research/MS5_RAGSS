"""Shared stability-model exclusions for geological figure workflows."""

import json
import pathlib


def is_stability_figure(fig_info):
    text = " ".join([
        fig_info.get("caption") or "",
        fig_info.get("annotation") or "",
        json.dumps(fig_info.get("annotation_json") or {}),
    ]).lower()
    prompt_dir = pathlib.Path(__file__).resolve().parents[1] / "prompts"
    for name in ("stability_software.txt", "stability_keywords.txt"):
        for line in (prompt_dir / name).read_text(encoding="utf-8").splitlines():
            keyword = line.strip().lower()
            if keyword and not keyword.startswith("#") and keyword in text:
                return True
    return False