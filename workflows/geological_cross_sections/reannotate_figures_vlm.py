"""
Re-annotate figures using a configurable VLM on the Deltares Ollama server.

Reads all_figures.ndjson, crops each figure from its source PDF,
sends the image to the configured VLM with a versioned geoscience prompt,
and writes per-document annotation sidecar JSON files under ANNOTATION_DIR.

Each sidecar contains validated FigureAnnotation records (Pydantic schema)
keyed by fig_id.  Point ANNOTATION_DIR in extract_figure_context.py to use them.

Checkpointing: saves a _checkpoint.json after each document and resumes
automatically if interrupted.
"""

import base64
import json
import pathlib
import re
import time
import warnings
from typing import List, Literal, Optional

import fitz  # PyMuPDF
import requests
from pydantic import BaseModel, Field, ValidationError

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INPUT_NDJSON = r"P:\11212711-ragsms5\results\fab_subset\figures\all_figures.ndjson"
PDF_DIR = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset"

# Output directory for per-document annotation sidecar files.
# One JSON file per document: <ANNOTATION_DIR>/<doc_name>.json
# The folder name should describe the model and prompt version used.
ANNOTATION_DIR = r"P:\11212711-ragsms5\results\fab_subset\annotations\qwen2.5vl-72b_v3"

OLLAMA_URL = "https://chat-api.directory.intra/v1/chat/completions"
VLM_MODEL = "qwen2.5vl:72b"
REQUEST_TIMEOUT = 180  # seconds per figure (larger model needs more time)

CHECKPOINT_EVERY = 3  # save progress every N documents
MIN_BBOX_AREA = 0.01  # skip figures whose bbox area is < 1% of page area (tiny icons)

# ---------------------------------------------------------------------------
# Prompt loading (versioned — same pattern as extract_figure_context.py)
# ---------------------------------------------------------------------------

_PROMPT_DIR = pathlib.Path(__file__).parent / "prompts"


def _load_prompt_latest(prefix: str) -> str:
    """Load the highest-versioned prompt file matching ``<prefix>_vN.md``."""
    versioned = list(_PROMPT_DIR.glob(f"{prefix}_v*.md"))
    if versioned:

        def _vnum(p: pathlib.Path) -> int:
            m = re.search(r"_v(\d+)\.md$", p.name)
            return int(m.group(1)) if m else 0

        chosen = max(versioned, key=_vnum)
        print(f"Loaded VLM prompt: {chosen.name}")
        return chosen.read_text(encoding="utf-8")
    raise FileNotFoundError(
        f"No versioned prompt found for prefix '{prefix}' in {_PROMPT_DIR}"
    )


VLM_PROMPT = _load_prompt_latest("reannotate_vlm_prompt")

# ---------------------------------------------------------------------------
# Pydantic output schema
# ---------------------------------------------------------------------------


class FigureAnnotation(BaseModel):
    """Validated VLM annotation for one figure."""

    image_type: Literal[
        "geological_cross_section",
        "geotechnical_cross_section",
        "engineering_cross_section",
        "borehole_log",
        "map",
        "chart_or_plot",
        "table",
        "photo",
        "diagram_schematic",
        "other",
    ] = "other"
    is_subsurface_section: bool = False
    depth_axis_present: bool = False
    distance_axis_present: bool = False
    key_text_visible: List[str] = Field(default_factory=list)
    coordinates_visible: List[str] = Field(default_factory=list)
    location_hints: List[str] = Field(default_factory=list)
    is_stability_model: bool = False
    description: str = ""


# ---------------------------------------------------------------------------
# Image cropping helpers
# ---------------------------------------------------------------------------


def _crop_figure_to_base64(pdf_path: str, page_no: int, bbox_dict: dict) -> str | None:
    """Crop a figure from a PDF page and return base64-encoded PNG."""
    try:
        doc = fitz.open(pdf_path)
        page = doc[page_no]  # page_no is 0-based from all_figures.ndjson
        page_h = page.rect.height
        page_w = page.rect.width

        coord_origin = str(bbox_dict.get("coord_origin", "BOTTOMLEFT"))
        l, t, r, b = bbox_dict["l"], bbox_dict["t"], bbox_dict["r"], bbox_dict["b"]

        if "BOTTOMLEFT" in coord_origin:
            rect = fitz.Rect(l, page_h - t, r, page_h - b)
        else:
            rect = fitz.Rect(l, b, r, t)

        # Skip tiny figures (likely icons, bullets, decorations)
        area = abs((rect.x1 - rect.x0) * (rect.y1 - rect.y0))
        page_area = page_w * page_h
        if page_area > 0 and (area / page_area) < MIN_BBOX_AREA:
            return None

        pix = page.get_pixmap(clip=rect, dpi=150)
        img_bytes = pix.tobytes("png")
        return base64.b64encode(img_bytes).decode("ascii")
    except Exception as e:
        print(f"    [crop error] {e}")
        return None


# ---------------------------------------------------------------------------
# VLM call
# ---------------------------------------------------------------------------


def _parse_vlm_response(raw: str) -> tuple[Optional[FigureAnnotation], str | None]:
    """Strip markdown fences, validate against FigureAnnotation schema.

    Returns ``(validated_obj, None)`` on success or ``(None, error_message)``
    on failure. Never raises.
    """
    cleaned = raw.strip().strip("`").replace("```json", "").replace("```", "").strip()
    try:
        return FigureAnnotation.model_validate_json(cleaned), None
    except (ValidationError, ValueError):
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                return FigureAnnotation.model_validate_json(match.group(0)), None
            except (ValidationError, ValueError) as exc:
                return None, str(exc)
        return None, "No JSON object found in VLM response"


RETRY_ATTEMPTS = 3  # number of retries on 5xx / connection errors
RETRY_BACKOFF = 30  # seconds to wait between retries (model may need time to recover)


def _call_vlm(img_b64: str) -> tuple[str, Optional[FigureAnnotation], str | None]:
    """Send image to VLM. Returns (raw_text, validated_annotation, parse_error).

    Retries up to RETRY_ATTEMPTS times on 5xx / connection errors, with a
    RETRY_BACKOFF-second wait between attempts so Ollama has time to recover.
    """
    payload = {
        "model": VLM_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                ],
            }
        ],
        "stream": False,
    }
    last_error: str = "unknown error"
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            resp = requests.post(
                OLLAMA_URL, json=payload, verify=False, timeout=REQUEST_TIMEOUT
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"]
            annotation, error = _parse_vlm_response(raw)
            return raw, annotation, error
        except Exception as e:
            last_error = str(e)
            if attempt < RETRY_ATTEMPTS:
                print(
                    f"    [retry {attempt}/{RETRY_ATTEMPTS}] {last_error} — waiting {RETRY_BACKOFF}s"
                )
                time.sleep(RETRY_BACKOFF)

    return f"[ERROR: {last_error}]", None, last_error


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run():
    from datetime import datetime

    input_path = pathlib.Path(INPUT_NDJSON)
    annotation_dir = pathlib.Path(ANNOTATION_DIR)
    annotation_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = annotation_dir / "_checkpoint.json"

    # Load input
    with open(input_path, "r", encoding="utf-8") as f:
        raw_lines = [json.loads(line) for line in f]
    all_docs = {k: v for item in raw_lines for k, v in item.items()}

    total_docs = len(all_docs)
    total_figs = sum(len(v) for v in all_docs.values())
    print(f"Loaded {total_figs} figures across {total_docs} documents.")
    print(f"Writing sidecar files to: {annotation_dir}")

    # Resume from checkpoint: skip docs whose sidecar file already exists
    done_docs: set[str] = set()
    if ckpt_path.exists():
        done_docs = set(json.loads(ckpt_path.read_text())["done_docs"])
        print(f"Resuming — {len(done_docs)} documents already processed.")

    doc_counter = 0
    fig_counter = 0
    skip_counter = 0

    for doc_name, figures in all_docs.items():
        if doc_name in done_docs:
            continue

        pdf_path = str(pathlib.Path(PDF_DIR) / f"{doc_name}.pdf")
        doc_annotations: dict[str, dict] = {}
        doc_counter += 1

        print(f"\n[{doc_counter}/{total_docs}] {doc_name} ({len(figures)} figures)")

        for fig_id, fig_info in figures.items():
            fig_counter += 1
            bbox = fig_info.get("bbox", {})
            page_no = fig_info.get("page_no_0based", 0)

            img_b64 = _crop_figure_to_base64(pdf_path, page_no, bbox)
            if img_b64 is None:
                skip_counter += 1
                print(f"  {fig_id} -> skipped (too small or crop error)")
                continue

            raw_text, annotation, parse_error = _call_vlm(img_b64)
            doc_annotations[fig_id] = {
                "annotation": raw_text,
                "annotation_json": annotation.model_dump() if annotation else None,
                "parse_error": parse_error,
                "model": VLM_MODEL,
                "annotated_at": datetime.now().isoformat(timespec="seconds"),
            }

            img_type = annotation.image_type if annotation else "parse_failed"
            is_sec = annotation.is_subsurface_section if annotation else "?"
            if parse_error:
                print(f"  {fig_id} -> parse error: {parse_error}")
            else:
                print(f"  {fig_id} -> {img_type}, subsurface={is_sec}")

        # Write per-document sidecar JSON
        sidecar_path = annotation_dir / f"{doc_name}.json"
        sidecar_path.write_text(
            json.dumps(doc_annotations, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        done_docs.add(doc_name)
        ckpt_path.write_text(json.dumps({"done_docs": list(done_docs)}))

        if doc_counter % CHECKPOINT_EVERY == 0:
            print(f"  [checkpoint] {doc_counter}/{total_docs} docs saved.")

    print(
        f"\nDone. {fig_counter} figures processed, {skip_counter} skipped (too small)."
    )
    print(f"Sidecar files written to: {annotation_dir}")


if __name__ == "__main__":
    run()
