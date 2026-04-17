"""
Re-annotate figures using llava-phi3 on the Deltares Ollama server.

Reads all_figures.ndjson, crops each figure from its source PDF,
sends the image to llava-phi3 with an improved geoscience-specific prompt,
and writes all_figures_reannotated.ndjson with:
  - annotation       : the raw llava-phi3 response string (replaces SmolVLM text)
  - annotation_json  : parsed JSON dict with structured fields (new field)

The reannotated file is a drop-in replacement for all_figures.ndjson in the
collect_cross_section_figures.py pipeline. Point INPUT_NDJSON there to use it.

Checkpointing: saves progress every CHECKPOINT_EVERY documents and resumes
automatically if interrupted.
"""

import base64
import io
import json
import pathlib
import re
import warnings

import fitz  # PyMuPDF
import requests

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INPUT_NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\all_figures.ndjson"
OUTPUT_NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\all_figures_reannotated.ndjson"
PDF_DIR = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset"

OLLAMA_URL = "https://chat-api.directory.intra/v1/chat/completions"
VLM_MODEL = "llava-phi3:latest"
REQUEST_TIMEOUT = 60  # seconds per figure

CHECKPOINT_EVERY = 3  # save progress every N documents
MIN_BBOX_AREA = 0.01  # skip figures whose bbox area is < 1% of page area (tiny icons)

# ---------------------------------------------------------------------------
# Improved geoscience VLM prompt
# ---------------------------------------------------------------------------
VLM_PROMPT = """\
You are a geoscience figure analyst reviewing figures extracted from Dutch and English technical geological and geotechnical reports.

Analyze this figure carefully and return ONLY valid JSON — no markdown fences, no explanation outside the JSON.

Return exactly this schema:
{
  "image_type": "<one of: geological_cross_section | geotechnical_cross_section | engineering_cross_section | borehole_log | map | chart_or_plot | table | photo | diagram_schematic | other>",
  "is_subsurface_section": <true or false>,
  "depth_axis_present": <true or false>,
  "distance_axis_present": <true or false>,
  "layers_or_strata_visible": <true or false>,
  "legend_present": <true or false>,
  "key_text_visible": ["<all text labels, axis titles, legend entries, location names, depth values, distance values, or ANY other readable text in the image — keep in original language>"],
  "section_orientation": "<W-E | N-S | NW-SE | NE-SW | profile | unknown>",
  "description": "<2-3 sentence description of what this figure shows>"
}

Definitions for image_type:
- geological_cross_section: shows subsurface geology with stratigraphic or lithological layers, formation names, rock/sediment type abbreviations, geological units, faults. Typically has a depth (diepte / NAP) axis and a horizontal distance axis.
- geotechnical_cross_section: shows soil layers for engineering purposes — CPT soundings (sonderingen), boreholes (boringen), dike/embankment profiles (dijkprofiel), soil strength, stability analysis, settlement. Also has depth and distance axes.
- engineering_cross_section: structural/hydraulic engineering section without subsurface soil/geological focus (e.g. sluice gate detail, pipe cross-section).
- borehole_log: single vertical column showing soil or rock layers vs depth, typically narrow and tall.
- map: plan view from above — has north arrow, coordinate grid, or obvious top-down perspective.
- chart_or_plot: graphs, time series, scatter plots, bar charts without spatial cross-section meaning.
- table: grid of numbers or text.
- photo: photograph of field, lab, or equipment.
- diagram_schematic: flow chart, process diagram, conceptual sketch, equipment diagram.
- other: anything that does not fit above.

Important rules:
- is_subsurface_section = true for geological_cross_section AND geotechnical_cross_section.
- key_text_visible is critical — extract ALL readable text including Dutch terms such as:
  doorsnede, profiel, dwarsdoorsnede, NAP, maaiveld, diepte, afstand, grondwater, klei, veen, zand, grind, silt, kalk, leem, doorlatendheid, waterstand, dijk, kade, polder — and any location names, borehole IDs, layer abbreviations, or numeric values.
- If the image is blurry or very small and you cannot determine the type, use "other" and set is_subsurface_section to false.
- Never guess text you cannot read — omit unreadable text from key_text_visible.
"""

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


def _call_vlm(img_b64: str) -> tuple[str, dict | None]:
    """Send image to llava-phi3. Returns (raw_text, parsed_json_or_None)."""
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
    try:
        resp = requests.post(
            OLLAMA_URL, json=payload, verify=False, timeout=REQUEST_TIMEOUT
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"[ERROR: {e}]", None

    # Parse JSON from response
    parsed = None
    cleaned = raw.strip().strip("`").replace("```json", "").replace("```", "").strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

    return raw, parsed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run():
    input_path = pathlib.Path(INPUT_NDJSON)
    output_path = pathlib.Path(OUTPUT_NDJSON)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_path.with_suffix(".checkpoint.json")

    # Load input
    with open(input_path, "r", encoding="utf-8") as f:
        raw_lines = [json.loads(line) for line in f]
    # raw_lines is list of {doc_name: {fig_id: fig_info}}
    all_docs = {k: v for item in raw_lines for k, v in item.items()}

    total_docs = len(all_docs)
    total_figs = sum(len(v) for v in all_docs.values())
    print(f"Loaded {total_figs} figures across {total_docs} documents.")

    # Resume from checkpoint
    done_docs: set[str] = set()
    if ckpt_path.exists():
        done_docs = set(json.loads(ckpt_path.read_text())["done_docs"])
        print(f"Resuming — {len(done_docs)} documents already processed.")

    # Append mode so checkpoint resume works
    out_f = open(output_path, "a", encoding="utf-8")

    doc_counter = 0
    fig_counter = 0
    skip_counter = 0

    try:
        for doc_name, figures in all_docs.items():
            if doc_name in done_docs:
                continue

            pdf_path = str(pathlib.Path(PDF_DIR) / f"{doc_name}.pdf")
            updated_figures = {}
            doc_counter += 1

            print(f"\n[{doc_counter}/{total_docs}] {doc_name} ({len(figures)} figures)")

            for fig_id, fig_info in figures.items():
                fig_counter += 1
                bbox = fig_info.get("bbox", {})
                page_no = fig_info.get("page_no_0based", 0)

                img_b64 = _crop_figure_to_base64(pdf_path, page_no, bbox)
                if img_b64 is None:
                    skip_counter += 1
                    updated_figures[fig_id] = {
                        **fig_info,
                        "annotation": fig_info.get("annotation", ""),
                        "annotation_json": None,
                    }
                    continue

                raw_text, parsed = _call_vlm(img_b64)
                updated_fig = {
                    **fig_info,
                    "annotation": raw_text,
                    "annotation_json": parsed,
                }
                updated_figures[fig_id] = updated_fig

                img_type = parsed.get("image_type", "?") if parsed else "parse_failed"
                is_sec = parsed.get("is_subsurface_section", "?") if parsed else "?"
                print(f"  {fig_id} -> {img_type}, subsurface={is_sec}")

            # Write document line
            out_f.write(
                json.dumps({doc_name: updated_figures}, ensure_ascii=False) + "\n"
            )
            out_f.flush()
            done_docs.add(doc_name)

            if doc_counter % CHECKPOINT_EVERY == 0:
                ckpt_path.write_text(json.dumps({"done_docs": list(done_docs)}))
                print(f"  [checkpoint] {doc_counter}/{total_docs} docs saved.")

    finally:
        out_f.close()
        ckpt_path.write_text(json.dumps({"done_docs": list(done_docs)}))

    print(
        f"\nDone. {fig_counter} figures processed, {skip_counter} skipped (too small)."
    )
    print(f"Output -> {output_path}")


if __name__ == "__main__":
    run()
