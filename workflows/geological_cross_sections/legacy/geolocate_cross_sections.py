"""
Geolocate geological cross-section figures using layered document context.

For each accepted cross-section figure (from cross_section_figures.ndjson), this
script collects evidence from the source PKL document in expanding layers:
  Layer 1 — Figure caption (purest signal, directly describes the figure).
  Layer 2 — Text anywhere in the document that explicitly cites this figure by number.
  Layer 3 — Location/introduction sections: sections whose headings match location
             keywords (studiegebied, inleiding, locatie, etc.). Typically at the
             start of the report and the most reliable place-name/coordinate source.
  Layer 4 — Same-page context: all text on the figure's page + VLM annotation
             (annotation is unreliable; used as low-trust spatial context).
  Layer 5 — Last resort: document filename/title + all remaining document text.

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
from typing import Literal, Optional

import urllib3
from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM
from pydantic import BaseModel, ValidationError

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ---------------------------------------------------------------------------
# Paths — update as needed
# ---------------------------------------------------------------------------
INPUT_NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\cross_section_figures_granite_or_gate.ndjson"
PKL_DIR = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset"
OUTPUT_NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\geolocated_cross_sections_granite.ndjson"

# LLM config
# Set to True to process only the first figure (for prompt testing)
TEST_MODE = True
TEST_LIMIT = 3  # number of figures to process in TEST_MODE

LLM_PROVIDER = "ollama"  # "azure" | "ollama"
LLM_BASE_URL = "https://chat-api.directory.intra"
LLM_MODEL = "llama3.3:latest"

# Keywords used to identify Layer 3 (location/introduction) section headings.
# Loaded from an external file so they can be tuned without touching Python code.
_LAYER3_KEYWORDS_FILE = (
    pathlib.Path(__file__).resolve().parents[1] / "prompts" / "layer3_section_heading_keywords.txt"
)

def _load_layer3_section_heading_keywords() -> list[str]:
    """Load Layer 3 section-heading keywords from the prompts directory.
    The file contains one keyword per line (case-insensitive, multi-word phrases
    supported). Lines starting with ``#`` are treated as comments and skipped.
    If the file is not found, an empty list is returned and Layer 3 will be empty.
    """
    if not _LAYER3_KEYWORDS_FILE.exists():
        print(
            f"Warning: keyword file not found at {_LAYER3_KEYWORDS_FILE}. Layer 3 will be empty."
        )
        return []
    keywords = []
    for line in _LAYER3_KEYWORDS_FILE.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            keywords.append(stripped.lower())
    return keywords

LAYER3_SECTION_HEADING_KEYWORDS = _load_layer3_section_heading_keywords()

# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

class GeoLocationResult(BaseModel):
    """Validated output schema for a single geolocation LLM result."""
    best_point: Optional[list[float]] = None
    line: Optional[list[list[float]]] = None
    place_name: Optional[str] = None
    epsg: Optional[int] = None
    status: Literal["exact", "approximate", "text_only", "unknown"] = "unknown"
    confidence: float = 0.0
    layer_used: int = 5
    reasoning: str = ""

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

def _section_heading_matches_layer3(text: str) -> bool:
    """Return True if a section heading contains any Layer 3 location keyword.
    These keywords identify introduction/location sections whose full text is
    collected as high-priority spatial evidence (Layer 3) for the LLM.
    """
    text_lower = text.lower()
    return any(kw in text_lower for kw in LAYER3_SECTION_HEADING_KEYWORDS)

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
        dict with keys layer_1_*, layer_2_*, layer_3_*, layer_4_*, layer_5_*.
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
    # --- Layer 1: figure caption ---
    caption_text = ""
    if target_picture and target_picture.captions:
        idx = int(target_picture.captions[0].cref.split("/")[-1])
        caption_text = doc.texts[idx].orig
    # --- Layer 4: VLM annotation (low-trust, goes with same-page context) ---
    annotation_text = ""
    if target_picture:
        try:
            annotation_text = target_picture.meta.description.text or ""
        except AttributeError:
            pass
        if not annotation_text and target_picture.annotations:
            annotation_text = target_picture.annotations[0].text or ""
    # --- Collect all text items with their page and label info ---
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
    # --- Layer 2: texts anywhere in the document that explicitly cite this figure ---
    citing_texts = [
        t["text"] for t in text_items if _text_cites_figure(t["text"], fig_id)
    ]
    # --- Layer 3: sections with location-relevant headings (any page) ---
    location_section_texts = []
    capture = False
    for t in text_items:
        if "heading" in t["label"].lower():
            capture = _section_heading_matches_layer3(t["text"])
        if capture and t["text"] not in citing_texts:
            location_section_texts.append(t["text"])
    # --- Layer 4: all text on the figure's page (deduplicated against layers 2 & 3) ---
    already_in_higher_layers = set(citing_texts + location_section_texts)
    same_page_texts = [
        t["text"]
        for t in text_items
        if t["page"] == figure_page and t["text"] not in already_in_higher_layers
    ]
    # --- Layer 5: filename + all remaining document text ---
    already_collected = already_in_higher_layers | set(same_page_texts) | {caption_text}
    remaining_texts = [
        t["text"]
        for t in text_items
        if t["page"] != figure_page and t["text"] not in already_collected
    ]
    return {
        "layer_1_caption": caption_text,
        "layer_2_citing_texts": citing_texts,
        "layer_3_location_section_texts": location_section_texts,
        "layer_4_same_page_texts": same_page_texts,
        "layer_4_annotation": annotation_text,
        "layer_5_filename": doc.name,
        "layer_5_remaining_texts": remaining_texts[:50],  # cap to avoid huge prompts
    }

# ---------------------------------------------------------------------------
# LLM prompting
# ---------------------------------------------------------------------------

_PROMPT_DIR = pathlib.Path(__file__).resolve().parents[1] / "prompts"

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
    """Load the highest-versioned prompt file (geolocate_system_prompt_vN.md).
    To create a new prompt version, add a file named
    ``geolocate_system_prompt_v2.md`` (or ``_v3.md``, etc.) in the ``prompts/``
    directory — this function will automatically pick the highest version.
    The original unversioned file is kept for reference but is NOT loaded.
    """
    versioned = list(_PROMPT_DIR.glob("geolocate_system_prompt_v*.md"))
    if versioned:

        def _version_num(p: pathlib.Path) -> int:
            m = re.search(r"_v(\d+)\.md$", p.name)
            return int(m.group(1)) if m else 0
        chosen = max(versioned, key=_version_num)
        content = chosen.read_text(encoding="utf-8")
        print(f"Loaded system prompt from {chosen.name}")
        return content
    # Fallback: unversioned file
    unversioned = _PROMPT_DIR / "geolocate_system_prompt.md"
    if unversioned.exists():
        content = unversioned.read_text(encoding="utf-8")
        print(f"Loaded system prompt from {unversioned.name} (no versioned file found)")
        return content
    print(f"Warning: no prompt file found in {_PROMPT_DIR}, using fallback.")
    return _SYSTEM_PROMPT_FALLBACK

SYSTEM_PROMPT = _load_system_prompt()

def build_evidence_prompt(evidence: dict) -> str:
    sections = []
    if evidence["layer_1_caption"]:
        sections.append(f"[LAYER 1 - Figure caption]\n{evidence['layer_1_caption']}")
    if evidence["layer_2_citing_texts"]:
        joined = "\n".join(evidence["layer_2_citing_texts"])
        sections.append(f"[LAYER 2 - Text citing this figure]\n{joined}")
    if evidence["layer_3_location_section_texts"]:
        joined = "\n".join(evidence["layer_3_location_section_texts"][:20])
        sections.append(f"[LAYER 3 - Location/introduction section text]\n{joined}")
    if evidence["layer_4_same_page_texts"]:
        joined = "\n".join(evidence["layer_4_same_page_texts"][:15])
        sections.append(f"[LAYER 4 - Same-page text]\n{joined}")
    if evidence["layer_4_annotation"]:
        sections.append(
            f"[LAYER 4 - VLM image description (low trust, may hallucinate)]\n{evidence['layer_4_annotation']}"
        )
    if evidence["layer_5_remaining_texts"]:
        joined = "\n".join(evidence["layer_5_remaining_texts"][:20])
        sections.append(f"[LAYER 5 - Additional document text]\n{joined}")
    sections.append(f"[LAYER 5 - Document filename]\n{evidence['layer_5_filename']}")
    return "\n\n".join(sections)

def ask_llm_for_location(llm, evidence: dict) -> tuple[dict | None, str, str | None]:
    """
    Ask the LLM to geolocate one figure.
    Returns:
        (parsed_result, raw_response, parse_error)
        ``parsed_result`` is a dict conforming to ``GeoLocationResult`` on success,
        or ``None`` if the response could not be parsed/validated.
        ``parse_error`` contains the validation error message when parsing fails.
    """
    prompt_text = build_evidence_prompt(evidence)
    messages_dict = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Evidence from document:\n\n" + prompt_text,
        },
    ]
    if LLM_PROVIDER == "azure":
        response = llm.chat_completion(messages_dict)
        full_raw = response["response"]
    else:
        from langchain.schema import HumanMessage, SystemMessage
        lc_messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content="Evidence from document:\n\n" + prompt_text),
        ]
        response = llm._generate(lc_messages)
        full_raw = response.generations[0].message.content
    # Strip thinking tags only for JSON parsing (relevant for Ollama/qwen models)
    after_think = full_raw.split("</think>")[-1].strip()
    # Parse and validate the JSON response against the Pydantic schema
    parsed = None
    parse_error = None
    cleaned = (
        after_think.strip().strip("`").replace("```json", "").replace("```", "").strip()
    )
    try:
        result = GeoLocationResult.model_validate_json(cleaned)
        parsed = result.model_dump()
    except (ValidationError, ValueError):
        # Fallback: extract JSON object with regex, then re-validate
        match = re.search(r"\{[\s\S]*\}", after_think)
        if match:
            try:
                result = GeoLocationResult.model_validate_json(match.group(0))
                parsed = result.model_dump()
            except (ValidationError, ValueError) as exc:
                parse_error = str(exc)
        else:
            parse_error = "No JSON object found in LLM response"
    return parsed, full_raw, parse_error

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
                location, raw_response, parse_error = ask_llm_for_location(
                    llm, evidence
                )
                if parse_error:
                    print(
                        f"  Warning: parse/validation error for {fig_id}: {parse_error}"
                    )
                record = {
                    "doc": doc_name,
                    "fig_id": fig_id,
                    "location": location,
                    "parse_error": parse_error,
                    "evidence": {
                        "layer_1_caption": evidence["layer_1_caption"],
                        "layer_2_citing_texts": evidence["layer_2_citing_texts"],
                        "layer_3_location_section_texts": evidence[
                            "layer_3_location_section_texts"
                        ],
                        "layer_4_same_page_texts": evidence["layer_4_same_page_texts"],
                        "layer_4_annotation": evidence["layer_4_annotation"],
                        "layer_5_filename": evidence["layer_5_filename"],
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
        INPUT_NDJSON,
        PKL_DIR,
        OUTPUT_NDJSON,
        llm,
        limit=TEST_LIMIT if TEST_MODE else None,
    )
