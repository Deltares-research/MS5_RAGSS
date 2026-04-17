"""
Compare geolocation results between Deltares Ollama (qwen3) and Azure OpenAI (GPT-4o).

For each accepted cross-section figure in the input NDJSON, this script:
  1. Collects layered document evidence from the source PKL
  2. Runs BOTH LLMs independently on the same evidence
  3. Writes results to a CSV with one row per figure, side-by-side for both models
  4. Saves a checkpoint every CHECKPOINT_EVERY documents (in case of crash)
  5. Also saves raw NDJSON outputs per model for deeper inspection

Prerequisites:
  - cross_section_figures_finer.ndjson must exist and cover the current PKL set
    (re-run docling_extract_figures.py and collect_cross_section_figures.py first
    if you added new documents to the subset folder)

Output:
  - comparison.csv         — side-by-side results for both models
  - comparison_qwen3.ndjson — full raw records for qwen3
  - comparison_azure.ndjson — full raw records for Azure GPT-4o
"""

import csv
import json
import pathlib
import pickle
import re
import sys

import urllib3
from langchain.schema import HumanMessage, SystemMessage

from dllmforge.langchain_api import LangchainAPI
from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM

# Import shared evidence collection utilities from geolocate_cross_sections
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from geolocate_cross_sections import (
    SYSTEM_PROMPT,
    build_evidence_prompt,
    collect_evidence,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INPUT_NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\cross_section_figures_finer.ndjson"
PKL_DIR = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset"
OUTPUT_DIR = (
    r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\comparison"
)

OLLAMA_BASE_URL = "https://chat-api.directory.intra"
OLLAMA_MODEL = "qwen3:latest"

CHECKPOINT_EVERY = 5  # save CSV after every N documents

# ---------------------------------------------------------------------------
# CSV columns
# ---------------------------------------------------------------------------
CSV_FIELDNAMES = [
    # Figure identity & manual lookup
    "doc",
    "fig_id",
    "pdf_page",  # 1-based PDF page — open the PDF and go here
    "pdf_file",  # filename for easy reference
    "caption",
    "annotation_preview",  # first 150 chars of VLM description
    # qwen3 (Ollama) results
    "qwen3_status",
    "qwen3_confidence",
    "qwen3_place_name",
    "qwen3_best_point",
    "qwen3_line",
    "qwen3_layer_used",
    "qwen3_reasoning",
    "qwen3_parse_ok",  # True/False — did JSON parsing succeed?
    # Azure GPT-4o results
    "azure_status",
    "azure_confidence",
    "azure_place_name",
    "azure_best_point",
    "azure_line",
    "azure_layer_used",
    "azure_reasoning",
    "azure_parse_ok",
    # Agreement metrics
    "same_status",  # True if both returned the same status
    "same_place_name",  # True if place names match (case-insensitive)
    "confidence_delta",  # abs(qwen3_confidence - azure_confidence)
]

# ---------------------------------------------------------------------------
# LLM call helpers
# ---------------------------------------------------------------------------


def _call_ollama(llm, evidence: dict) -> tuple[dict | None, str]:
    prompt_text = build_evidence_prompt(evidence)
    lc_messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Evidence from document:\n\n{prompt_text}"),
    ]
    response = llm._generate(lc_messages)
    full_raw = response.generations[0].message.content
    return _parse_response(full_raw), full_raw


def _call_azure(llm, evidence: dict) -> tuple[dict | None, str]:
    prompt_text = build_evidence_prompt(evidence)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Evidence from document:\n\n{prompt_text}"},
    ]
    response = llm.chat_completion(messages)
    full_raw = response["response"]
    return _parse_response(full_raw), full_raw


def _parse_response(full_raw: str) -> dict | None:
    """Strip thinking tags and parse JSON from LLM response."""
    after_think = full_raw.split("</think>")[-1].strip()
    cleaned = (
        after_think.strip().strip("`").replace("```json", "").replace("```", "").strip()
    )
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return None


# ---------------------------------------------------------------------------
# CSV row builder
# ---------------------------------------------------------------------------


def _safe(loc: dict | None, key: str, default=""):
    if loc is None:
        return default
    val = loc.get(key)
    return "" if val is None else str(val)


def build_csv_row(rec_q, rec_a, doc_name, fig_id, fig_info) -> dict:
    loc_q = rec_q.get("location") if rec_q else None
    loc_a = rec_a.get("location") if rec_a else None

    src = fig_info
    page_no = src.get("page_no_0based")
    pdf_page = (page_no + 1) if page_no is not None else ""
    caption = src.get("caption", "") or ""
    annotation = src.get("annotation", "") or ""

    qwen3_ok = loc_q is not None
    azure_ok = loc_a is not None

    q_conf = float(loc_q.get("confidence", 0)) if loc_q else 0.0
    a_conf = float(loc_a.get("confidence", 0)) if loc_a else 0.0

    q_status = _safe(loc_q, "status")
    a_status = _safe(loc_a, "status")
    q_place = _safe(loc_q, "place_name")
    a_place = _safe(loc_a, "place_name")

    same_status = q_status == a_status if (q_status and a_status) else ""
    same_place = (
        q_place.lower().strip() == a_place.lower().strip()
        if (q_place and a_place)
        else ""
    )
    conf_delta = round(abs(q_conf - a_conf), 3)

    return {
        "doc": doc_name,
        "fig_id": fig_id,
        "pdf_page": pdf_page,
        "pdf_file": f"{doc_name}.pdf",
        "caption": caption,
        "annotation_preview": annotation[:150],
        "qwen3_status": q_status,
        "qwen3_confidence": q_conf,
        "qwen3_place_name": q_place,
        "qwen3_best_point": _safe(loc_q, "best_point"),
        "qwen3_line": _safe(loc_q, "line"),
        "qwen3_layer_used": _safe(loc_q, "layer_used"),
        "qwen3_reasoning": _safe(loc_q, "reasoning"),
        "qwen3_parse_ok": qwen3_ok,
        "azure_status": a_status,
        "azure_confidence": a_conf,
        "azure_place_name": a_place,
        "azure_best_point": _safe(loc_a, "best_point"),
        "azure_line": _safe(loc_a, "line"),
        "azure_layer_used": _safe(loc_a, "layer_used"),
        "azure_reasoning": _safe(loc_a, "reasoning"),
        "azure_parse_ok": azure_ok,
        "same_status": same_status,
        "same_place_name": same_place,
        "confidence_delta": conf_delta,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_comparison():
    output_dir = pathlib.Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "comparison.csv"
    ndjson_q = output_dir / "comparison_qwen3.ndjson"
    ndjson_a = output_dir / "comparison_azure.ndjson"
    ckpt_path = output_dir / "comparison_checkpoint.json"

    # Load input
    with open(INPUT_NDJSON, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    figures = {k: v for item in data for k, v in item.items()}

    total_figs = sum(len(v) for v in figures.values())
    total_docs = len(figures)
    print(f"Loaded {total_figs} figures across {total_docs} documents.")

    # Resume from checkpoint if exists
    done_docs = set()
    if ckpt_path.exists():
        done_docs = set(json.loads(ckpt_path.read_text())["done_docs"])
        print(f"Resuming — {len(done_docs)} documents already processed.")

    # Init LLMs
    llm_q = DeltaresOllamaLLM(base_url=OLLAMA_BASE_URL, model_name=OLLAMA_MODEL)
    llm_a = LangchainAPI(model_provider="azure-openai")
    print(f"Models: qwen3 (Ollama) vs GPT-4o (Azure)")

    # Open output files (append mode so checkpoints work)
    csv_exists = csv_path.exists() and done_docs
    csv_f = open(csv_path, "a", newline="", encoding="utf-8")
    ndjq_f = open(ndjson_q, "a", encoding="utf-8")
    ndja_f = open(ndjson_a, "a", encoding="utf-8")

    writer = csv.DictWriter(csv_f, fieldnames=CSV_FIELDNAMES)
    if not csv_exists:
        writer.writeheader()

    pkl_cache = {}
    doc_counter = 0
    fig_counter = 0

    try:
        for doc_name, doc_figures in figures.items():
            if doc_name in done_docs:
                continue

            # Load PKL
            if doc_name not in pkl_cache:
                pkl_path = pathlib.Path(PKL_DIR) / f"{doc_name}.pkl"
                if not pkl_path.exists():
                    print(f"  [SKIP] PKL not found: {doc_name}")
                    done_docs.add(doc_name)
                    continue
                with open(pkl_path, "rb") as pf:
                    pkl_cache[doc_name] = pickle.load(pf)
            doc = pkl_cache[doc_name]
            doc_counter += 1

            for fig_id, fig_info in doc_figures.items():
                fig_counter += 1
                print(f"  [{fig_counter}/{total_figs}] {doc_name} / {fig_id}")

                evidence = collect_evidence(doc, fig_id)

                # Run both models
                loc_q, raw_q = _call_ollama(llm_q, evidence)
                loc_a, raw_a = _call_azure(llm_a, evidence)

                rec_q = {
                    "doc": doc_name,
                    "fig_id": fig_id,
                    "location": loc_q,
                    "llm_raw_response": raw_q,
                    "source_fig_info": fig_info,
                }
                rec_a = {
                    "doc": doc_name,
                    "fig_id": fig_id,
                    "location": loc_a,
                    "llm_raw_response": raw_a,
                    "source_fig_info": fig_info,
                }

                # Write raw NDJSONs
                ndjq_f.write(json.dumps(rec_q, ensure_ascii=False) + "\n")
                ndja_f.write(json.dumps(rec_a, ensure_ascii=False) + "\n")
                ndjq_f.flush()
                ndja_f.flush()

                # Write CSV row
                row = build_csv_row(rec_q, rec_a, doc_name, fig_id, fig_info)
                writer.writerow(row)
                csv_f.flush()

            done_docs.add(doc_name)

            # Checkpoint every N docs
            if doc_counter % CHECKPOINT_EVERY == 0:
                ckpt_path.write_text(json.dumps({"done_docs": list(done_docs)}))
                print(f"  [checkpoint] {doc_counter}/{total_docs} docs saved.")

    finally:
        csv_f.close()
        ndjq_f.close()
        ndja_f.close()
        # Final checkpoint
        ckpt_path.write_text(json.dumps({"done_docs": list(done_docs)}))

    print(f"\nDone. {fig_counter} figures compared.")
    print(f"  CSV      -> {csv_path}")
    print(f"  qwen3    -> {ndjson_q}")
    print(f"  Azure    -> {ndjson_a}")


if __name__ == "__main__":
    run_comparison()
