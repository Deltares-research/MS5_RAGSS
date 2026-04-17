"""
Geolocate geological cross-section figures using layered document context.

For each accepted cross-section figure (from cross_section_figures.ndjson), this
script collects evidence from the source PKL document in expanding layers:

  Layer 1 — Immediate: caption, VLM annotation, text that cites the figure,
             paragraphs directly before/after the figure on the same page.
  Layer 2 — Near-page: all remaining text + tables on the same page,
             captions of other figures on the same page (esp. location maps).
  Layer 3 — Document sections: introduction, summary, abstract,
             sections with headings containing location keywords.
  Layer 4 — Fallback: full remaining document text, document filename/title.

The LLM receives all collected evidence in one prompt and is asked to return
a structured JSON location record with reasoning. All raw evidence and the full
LLM response are saved alongside the result so prompts can be inspected and
improved iteratively.

Output: one NDJSON file with one record per figure.
"""

import json
import pathlib
import pickle
import re

import urllib3
from dllmforge.langchain_api import LangchainAPI
from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ---------------------------------------------------------------------------
# Paths — update as needed
# ---------------------------------------------------------------------------
INPUT_NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\cross_section_figures_finer.ndjson"
PKL_DIR = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset"
OUTPUT_NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\geolocated_cross_sections.ndjson"

# LLM config
# Set to True to process only the first figure (for prompt testing)
TEST_MODE = True

LLM_PROVIDER = "ollama"  # "azure" | "ollama"
LLM_BASE_URL = "https://chat-api.directory.intra"
LLM_MODEL = "qwen3:latest"

# Keywords for Layer 3 section detection (Dutch + English)
LOCATION_SECTION_KEYWORDS = [
    # English
    "introduction",
    "summary",
    "abstract",
    "context",
    "location",
    "region",
    "area",
    "study area",
    "map",
    "coordinate",
    "coords",
    "city",
    "canal",
    "province",
    "north",
    "south",
    "east",
    "west",
    "highway",
    "road",
    "municipality",
    "waterboard",
    "town",
    # Dutch
    "inleiding",
    "samenvatting",
    "achtergrond",
    "locatie",
    "ligging",
    "situatie",
    "gebied",
    "studiegebied",
    "onderzoeksgebied",
    "projectgebied",
    "regio",
    "kaart",
    "coördinaat",
    "coordinaat",
    "coördineren",
    "coord",
    "stad",
    "kanaal",
    "provincie",
    "noord",
    "zuid",
    "oost",
    "west",
    "rijksweg",
    "weg",
    "gemeente",
    "waterschap",
    "dorp",
    "kern",
]

LOCATION_FIGURE_KEYWORDS = [
    # English
    "location",
    "study area",
    "map",
    "overview",
    "region",
    "area",
    "north",
    "south",
    # Dutch
    "locatie",
    "ligging",
    "situatie",
    "studiegebied",
    "onderzoeksgebied",
    "kaart",
    "overzicht",
    "overzichtskaart",
    "situatiekaart",
    "noord",
    "zuid",
]

# ---------------------------------------------------------------------------
# Document context extraction
# ---------------------------------------------------------------------------


def _text_cites_figure(text: str, fig_ref: str) -> bool:
    """Return True if a text item explicitly cites the figure by ref or number."""
    # fig_ref is like '#/pictures/5' → extract number
    match = re.search(r"/(\d+)$", fig_ref)
    if not match:
        return False
    fig_num = match.group(1)
    patterns = [
        rf"\bfiguu?r\s*{fig_num}\b",
        rf"\bfig\.?\s*{fig_num}\b",
        rf"\bfigure\s*{fig_num}\b",
        rf"\bafbeelding\s*{fig_num}\b",
    ]
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in patterns)


def _section_heading_matches_location(text: str) -> bool:
    text_lower = text.lower()
    return any(kw in text_lower for kw in LOCATION_SECTION_KEYWORDS)


def _figure_caption_suggests_location_map(caption: str) -> bool:
    caption_lower = caption.lower()
    return any(kw in caption_lower for kw in LOCATION_FIGURE_KEYWORDS)


def collect_evidence(doc, fig_id: str) -> dict:
    """
    Walk the Docling document and collect text evidence in layers.

    Args:
        doc: Docling DoclingDocument object.
        fig_id: self_ref of the target figure, e.g. '#/pictures/5'.

    Returns:
        dict with keys layer_1_*, layer_2_*, layer_3_*, layer_4_*.
    """
    # Find the target picture item
    target_picture = None
    for pic in doc.pictures:
        if pic.self_ref == fig_id:
            target_picture = pic
            break

    figure_page = None
    if target_picture and target_picture.prov:
        figure_page = target_picture.prov[0].page_no  # 1-based

    # --- Layer 1: caption + annotation ---
    caption_text = ""
    if target_picture and target_picture.captions:
        idx = int(target_picture.captions[0].cref.split("/")[-1])
        caption_text = doc.texts[idx].orig

    annotation_text = ""
    if target_picture:
        try:
            annotation_text = target_picture.meta.description.text or ""
        except AttributeError:
            pass
        if not annotation_text and target_picture.annotations:
            annotation_text = target_picture.annotations[0].text or ""

    # --- Collect all text items with their page and position info ---
    # Build a list of (page_no, orig_text, label, self_ref) for all text items
    text_items = []
    for t in doc.texts:
        page = t.prov[0].page_no if t.prov else None
        text_items.append(
            {
                "page": page,
                "text": t.orig,
                "label": str(t.label),
                "self_ref": t.self_ref,
            }
        )

    same_page_texts = [t for t in text_items if t["page"] == figure_page]
    other_texts = [t for t in text_items if t["page"] != figure_page]

    # Layer 1: texts that explicitly cite the figure
    citing_texts = [
        t["text"] for t in same_page_texts if _text_cites_figure(t["text"], fig_id)
    ]
    # Also check other pages for citations
    citing_texts += [
        t["text"] for t in other_texts if _text_cites_figure(t["text"], fig_id)
    ]

    # Layer 1: paragraphs on the same page (non-heading body text), limited to nearest
    same_page_body = [
        t["text"]
        for t in same_page_texts
        if "heading" not in t["label"].lower() and t["text"] not in citing_texts
    ]

    # Layer 2: all same-page text (including headings)
    same_page_all = [t["text"] for t in same_page_texts]

    # Layer 2: captions of other figures on the same page that look like location maps
    location_figure_captions = []
    for pic in doc.pictures:
        if pic.self_ref == fig_id:
            continue
        page = pic.prov[0].page_no if pic.prov else None
        if page != figure_page:
            continue
        if pic.captions:
            idx = int(pic.captions[0].cref.split("/")[-1])
            cap = doc.texts[idx].orig
            if _figure_caption_suggests_location_map(cap):
                location_figure_captions.append(cap)

    # Layer 3: sections with location-relevant headings
    location_section_texts = []
    capture = False
    for t in text_items:
        if "heading" in t["label"].lower():
            capture = _section_heading_matches_location(t["text"])
        if capture and t["page"] != figure_page:
            location_section_texts.append(t["text"])

    # Layer 4: filename + full remaining text (deduplicated)
    already_collected = set(
        citing_texts
        + same_page_body
        + same_page_all
        + location_figure_captions
        + location_section_texts
    )
    remaining_texts = [
        t["text"] for t in other_texts if t["text"] not in already_collected
    ]

    return {
        "layer_1_caption": caption_text,
        "layer_1_annotation": annotation_text,
        "layer_1_citing_texts": citing_texts,
        "layer_1_same_page_body": same_page_body,
        "layer_2_same_page_all": same_page_all,
        "layer_2_location_figure_captions": location_figure_captions,
        "layer_3_location_section_texts": location_section_texts,
        "layer_4_filename": doc.name,
        "layer_4_remaining_texts": remaining_texts[:50],  # cap to avoid huge prompts
    }


# ---------------------------------------------------------------------------
# LLM prompting
# ---------------------------------------------------------------------------

# Path to the external prompt file — edit this file to tune the LLM without
# touching Python code. Falls back to the hardcoded string if not found.
_PROMPT_FILE = pathlib.Path(__file__).parent / "prompts" / "geolocate_system_prompt.md"

_SYSTEM_PROMPT_FALLBACK = """/no_think
You are a geospatial analyst. Your task is to determine the geographic location of a geological cross-section figure extracted from a technical report.

Return ONLY a valid JSON object with this exact schema:
{
  "best_point": [longitude, latitude] or null,
  "line": [[lon1, lat1], [lon2, lat2]] or null,
  "place_name": "string or null",
  "epsg": integer or null,
  "status": "exact" | "approximate" | "text_only" | "unknown",
  "confidence": 0.0 to 1.0,
  "layer_used": 1 | 2 | 3 | 4,
  "reasoning": "brief explanation of what evidence you used and why"
}
"""


def _load_system_prompt() -> str:
    if _PROMPT_FILE.exists():
        content = _PROMPT_FILE.read_text(encoding="utf-8")
        print(f"Loaded system prompt from {_PROMPT_FILE.name}")
        return "/no_think\n" + content
    print(f"Warning: prompt file not found at {_PROMPT_FILE}, using fallback.")
    return _SYSTEM_PROMPT_FALLBACK


SYSTEM_PROMPT = _load_system_prompt()


def build_evidence_prompt(evidence: dict) -> str:
    sections = []

    if evidence["layer_1_caption"]:
        sections.append(f"[LAYER 1 - Figure caption]\n{evidence['layer_1_caption']}")
    if evidence["layer_1_annotation"]:
        sections.append(
            f"[LAYER 1 - VLM description]\n{evidence['layer_1_annotation']}"
        )
    if evidence["layer_1_citing_texts"]:
        joined = "\n".join(evidence["layer_1_citing_texts"])
        sections.append(f"[LAYER 1 - Text citing this figure]\n{joined}")
    if evidence["layer_1_same_page_body"]:
        joined = "\n".join(evidence["layer_1_same_page_body"][:10])
        sections.append(f"[LAYER 1 - Same-page paragraphs]\n{joined}")
    if evidence["layer_2_same_page_all"]:
        extra = [
            t
            for t in evidence["layer_2_same_page_all"]
            if t not in evidence["layer_1_same_page_body"]
        ]
        if extra:
            joined = "\n".join(extra[:10])
            sections.append(f"[LAYER 2 - Additional same-page text]\n{joined}")
    if evidence["layer_2_location_figure_captions"]:
        joined = "\n".join(evidence["layer_2_location_figure_captions"])
        sections.append(f"[LAYER 2 - Location map captions on same page]\n{joined}")
    if evidence["layer_3_location_section_texts"]:
        joined = "\n".join(evidence["layer_3_location_section_texts"][:20])
        sections.append(f"[LAYER 3 - Location/introduction section text]\n{joined}")
    if evidence["layer_4_remaining_texts"]:
        joined = "\n".join(evidence["layer_4_remaining_texts"][:20])
        sections.append(f"[LAYER 4 - Additional document text]\n{joined}")

    sections.append(f"[LAYER 4 - Document filename]\n{evidence['layer_4_filename']}")

    return "\n\n".join(sections)


def ask_llm_for_location(llm, evidence: dict) -> tuple[dict | None, str]:
    """
    Ask the LLM to geolocate one figure. Returns (parsed_result, raw_response).
    """
    prompt_text = build_evidence_prompt(evidence)
    messages_dict = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Evidence from document:\n\n{prompt_text}"},
    ]
    if LLM_PROVIDER == "azure":
        response = llm.chat_completion(messages_dict)
        full_raw = response["response"]
    else:
        from langchain.schema import HumanMessage, SystemMessage

        lc_messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Evidence from document:\n\n{prompt_text}"),
        ]
        response = llm._generate(lc_messages)
        full_raw = response.generations[0].message.content
    # Strip thinking tags only for JSON parsing (relevant for Ollama/qwen models)
    after_think = full_raw.split("</think>")[-1].strip()

    # Parse JSON from response
    parsed = None
    try:
        cleaned = (
            after_think.strip()
            .strip("`")
            .replace("```json", "")
            .replace("```", "")
            .strip()
        )
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", after_think)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

    return parsed, full_raw


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def geolocate_figures(
    input_ndjson: str, pkl_dir: str, output_ndjson: str, llm, limit: int = None
):
    # Load cross-section figures
    with open(input_ndjson, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    figures = {k: v for item in data for k, v in item.items()}

    # Pre-load PKL files (one per document)
    pkl_cache = {}

    output_path = pathlib.Path(output_ndjson)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = sum(len(figs) for figs in figures.values())
    if limit:
        total = min(total, limit)
        print(f"TEST MODE: processing only {total} figure(s).")
    counter = 0

    with open(output_path, "w", encoding="utf-8") as out_f:
        for doc_name, doc_figures in figures.items():
            # Load PKL once per document
            if doc_name not in pkl_cache:
                pkl_path = pathlib.Path(pkl_dir) / f"{doc_name}.pkl"
                if not pkl_path.exists():
                    print(f"  PKL not found for {doc_name}, skipping.")
                    continue
                with open(pkl_path, "rb") as pf:
                    pkl_cache[doc_name] = pickle.load(pf)
            doc = pkl_cache[doc_name]

            for fig_id, fig_info in doc_figures.items():
                if limit and counter >= limit:
                    break
                counter += 1
                print(f"[{counter}/{total}] {doc_name} / {fig_id}")

                evidence = collect_evidence(doc, fig_id)
                location, raw_response = ask_llm_for_location(llm, evidence)

                record = {
                    "doc": doc_name,
                    "fig_id": fig_id,
                    "location": location,
                    "evidence": {
                        "layer_1_caption": evidence["layer_1_caption"],
                        "layer_1_annotation": evidence["layer_1_annotation"],
                        "layer_1_citing_texts": evidence["layer_1_citing_texts"],
                        "layer_1_same_page_body": evidence["layer_1_same_page_body"],
                        "layer_2_same_page_all": evidence["layer_2_same_page_all"],
                        "layer_2_location_figure_captions": evidence[
                            "layer_2_location_figure_captions"
                        ],
                        "layer_3_location_section_texts": evidence[
                            "layer_3_location_section_texts"
                        ],
                        "layer_4_filename": evidence["layer_4_filename"],
                    },
                    "llm_raw_response": raw_response,
                    "source_fig_info": fig_info,
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nDone. {counter} figures geolocated → {output_ndjson}")


if __name__ == "__main__":
    if (
        LLM_PROVIDER == "azure"
    ):  # Choose between Azure OpenAI ("azure") and Deltares Ollama ("ollama")
        llm = LangchainAPI(model_provider="azure-openai")
        print("Using Azure OpenAI (GPT-4o)")
    else:
        llm = DeltaresOllamaLLM(base_url=LLM_BASE_URL, model_name=LLM_MODEL)
        print(f"Using Deltares Ollama ({LLM_MODEL})")
    geolocate_figures(
        INPUT_NDJSON, PKL_DIR, OUTPUT_NDJSON, llm, limit=1 if TEST_MODE else None
    )
