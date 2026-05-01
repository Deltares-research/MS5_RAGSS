"""
extract_figure_context.py

For each accepted cross-section figure, collect text and table evidence in five
layers and make two focused LLM calls per figure:

  1. Geolocation        → GeoLocationResult  (where is this cross-section?)
  2. Geological data    → GeologicalData      (what boreholes/CPTs are referenced?)

Layer structure
───────────────
  L1 — Figure caption + VLM annotation.
  L2 — Paragraphs anywhere in the document that explicitly cite this figure
         by number (e.g. "zie Figuur 3", "see Figure 3").
  L3 — Full chapter containing the figure: all text and tables from the
         nearest heading above the figure to the next heading at the same
         or higher level.
  L4 — Keyword-filtered sections (two separate buckets):
         L4-location  — introduction / study-area / location sections
                        (keywords from layer3_section_heading_keywords.txt)
         L4-data      — results / annex / appendix sections
                        (keywords from layer4_data_section_keywords.txt)
       Both buckets include tables from their pages.
  L5 — Document filename / title only (last resort).

Two LLM calls are made per figure — one for each task — using the same
collected evidence. This keeps each prompt focused and avoids the model
mixing spatial and identifier-extraction tasks.

Output
──────
One NDJSON record per figure:
  { doc, fig_id,
    location, location_parse_error,
    geological_data, geological_data_parse_error,
    evidence (all layers),
    llm_raw_location, llm_raw_geological_data,
    source_fig_info }
"""

import json
import pathlib
import pickle
import re
from typing import List, Literal, Optional

import urllib3
from dllmforge.langchain_api import LangchainAPI
from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM
from pydantic import BaseModel, Field, ValidationError

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ---------------------------------------------------------------------------
# Paths — update as needed
# ---------------------------------------------------------------------------
INPUT_NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\cross_section_figures_granite_or_gate.ndjson"
PKL_DIR = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset"
OUTPUT_NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\figure_context.ndjson"

# LLM config
TEST_MODE = True
TEST_LIMIT = 1  # number of figures to process in TEST_MODE

# Set LLM_PROVIDER to one of:
#   "azure"   — Azure OpenAI (GPT-4o) via dllmforge
#   "ollama"  — Deltares Ollama with LLM_MODEL (default: llama3.3:latest)
#   "qwen3.5" — Deltares Ollama with qwen3.5:latest (faster, smaller model)
LLM_PROVIDER = "qwen3.5"  # "azure" | "ollama" | "qwen3.5"
LLM_BASE_URL = "https://chat-api.directory.intra"
LLM_MODEL = "llama3.3:latest"          # used when LLM_PROVIDER = "ollama"
LLM_MODEL_QWEN35 = "qwen3.5:latest"   # used when LLM_PROVIDER = "qwen3.5"

# ---------------------------------------------------------------------------
# Pydantic output schemas
# ---------------------------------------------------------------------------


class GeoLocationResult(BaseModel):
    """Validated location output for one cross-section figure."""

    best_point: Optional[List[float]] = None
    line: Optional[List[List[float]]] = None
    place_name: Optional[str] = None
    epsg: Optional[int] = None
    status: Literal["exact", "approximate", "text_only", "unknown"] = "unknown"
    confidence: float = 0.0
    layer_used: int = 5
    reasoning: str = ""


class EvidenceItem(BaseModel):
    """Supporting evidence for a borehole or CPT identifier."""

    identifier: str = Field(..., description="Identifier as it appears in the text")
    reason: str = Field(..., description="Why this was classified as borehole or CPT")
    snippet: str = Field(..., description="Verbatim text snippet from the document")
    page_no: Optional[int] = Field(None, description="1-based page number, if known")


class OtherTestItem(BaseModel):
    """Supporting evidence for a lab or geophysical test that is neither a borehole nor CPT."""

    identifier: str = Field(..., description="Identifier as it appears in the text")
    test_type: str = Field(
        ...,
        description="Type of test (e.g. 'SPT', 'triaxial', 'geophysical', 'lab')",
    )
    reason: str = Field(..., description="Why this was identified as a test")
    snippet: str = Field(..., description="Verbatim text snippet from the document")
    page_no: Optional[int] = Field(None, description="1-based page number, if known")


class GeologicalData(BaseModel):
    """Geological investigation data associated with a cross-section figure."""

    borehole_ids: List[str] = Field(
        default_factory=list, description="All borehole identifiers found"
    )
    cpt_ids: List[str] = Field(
        default_factory=list, description="All CPT identifiers found"
    )
    other_test_ids: List[str] = Field(
        default_factory=list,
        description="All other test identifiers found (SPT, lab, geophysical, etc.)",
    )
    borehole_evidence: List[EvidenceItem] = Field(
        default_factory=list, description="Evidence for each borehole identifier"
    )
    cpt_evidence: List[EvidenceItem] = Field(
        default_factory=list, description="Evidence for each CPT identifier"
    )
    other_test_evidence: List[OtherTestItem] = Field(
        default_factory=list, description="Evidence for each other test identifier"
    )
    available_boreholes: Optional[bool] = Field(
        None, description="True if borehole data is available in the document"
    )
    available_cpts: Optional[bool] = Field(
        None, description="True if CPT data is available in the document"
    )
    available_other_tests: Optional[bool] = Field(
        None, description="True if other test data is available in the document"
    )


# ---------------------------------------------------------------------------
# Prompt loading (versioned)
# ---------------------------------------------------------------------------

_PROMPT_DIR = pathlib.Path(__file__).parent / "prompts"


def _load_prompt_latest(prefix: str, fallback: str) -> str:
    """Load the highest-versioned prompt file matching ``<prefix>_vN.md``.

    Falls back to ``<prefix>.md`` (unversioned) and then to the hardcoded
    ``fallback`` string. To create a new prompt version, add a file named
    ``<prefix>_v2.md`` — it will be picked up automatically.
    """
    versioned = list(_PROMPT_DIR.glob(f"{prefix}_v*.md"))
    if versioned:
        def _vnum(p: pathlib.Path) -> int:
            m = re.search(r"_v(\d+)\.md$", p.name)
            return int(m.group(1)) if m else 0
        chosen = max(versioned, key=_vnum)
        print(f"Loaded prompt: {chosen.name}")
        return chosen.read_text(encoding="utf-8")
    unversioned = _PROMPT_DIR / f"{prefix}.md"
    if unversioned.exists():
        print(f"Loaded prompt: {unversioned.name} (no versioned file found)")
        return unversioned.read_text(encoding="utf-8")
    print(f"Warning: no prompt file for '{prefix}', using fallback.")
    return fallback


_LOCATION_PROMPT = _load_prompt_latest(
    "geolocate_system_prompt",
    fallback="/no_think\nYou are a geospatial analyst. Return ONLY valid JSON matching GeoLocationResult.",
)

_GEOLOGICAL_DATA_PROMPT = _load_prompt_latest(
    "extract_geological_data_system_prompt",
    fallback="/no_think\nYou are a geological data extraction specialist. Return ONLY valid JSON matching GeologicalData.",
)


# ---------------------------------------------------------------------------
# Keyword loading
# ---------------------------------------------------------------------------


def _load_keywords(filename: str) -> list[str]:
    """Load keywords from a .txt file in the prompts directory.

    One keyword per line. Lines starting with ``#`` are comments and are skipped.
    Returns an empty list with a warning if the file is not found.
    """
    path = _PROMPT_DIR / filename
    if not path.exists():
        print(f"Warning: keyword file not found: {path}. Returning empty list.")
        return []
    keywords = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            keywords.append(stripped.lower())
    return keywords


# L4-location: introduction / study-area / location sections
LAYER4_LOCATION_KEYWORDS = _load_keywords("layer3_section_heading_keywords.txt")
# L4-data: results / annex / appendix / investigation sections
LAYER4_DATA_KEYWORDS = _load_keywords("layer4_data_section_keywords.txt")


# ---------------------------------------------------------------------------
# Document helpers
# ---------------------------------------------------------------------------


def _heading_level(text: str) -> int:
    """Estimate heading level from the text: 1 = chapter, 2 = section, 3 = subsection.

    Uses numeric prefix patterns (1., 1.2., 1.2.3.) and Dutch/English chapter
    keywords as heuristics. Defaults to level 2 when pattern is ambiguous.
    """
    t = text.strip()
    m = re.match(r"^(\d+\.)+", t)
    if m:
        return min(m.group(0).count("."), 3)
    if re.match(r"^(hoofdstuk|chapter|deel|part)\b", t, re.IGNORECASE):
        return 1
    return 2


def _text_cites_figure(text: str, fig_ref: str) -> bool:
    """Return True if text explicitly cites the figure by its number."""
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


def _collect_tables_for_pages(doc, pages: set[int]) -> list[str]:
    """Export all Docling tables on the given pages as markdown strings.

    Falls back to pipe-joined cell text if ``export_to_markdown()`` fails.
    Tables that cannot be exported are silently skipped.
    """
    result = []
    for table in doc.tables:
        page = table.prov[0].page_no if table.prov else None
        if page not in pages:
            continue
        try:
            md = table.export_to_markdown(doc)
            if md and md.strip():
                result.append(md)
                continue
        except Exception:
            pass
        # Fallback: join cells with pipe separator
        try:
            rows = []
            for row in table.data.grid:
                rows.append(" | ".join(cell.text for cell in row if cell.text))
            if rows:
                result.append("\n".join(rows))
        except Exception:
            pass
    return result


def _collect_chapter(
    text_items: list[dict], figure_page: int | None
) -> tuple[list[str], set[int]]:
    """Return all text in the chapter that contains the figure.

    Scans backward from the figure's page to find the nearest heading (the
    chapter start), records its level, then scans forward to find the next
    heading at the same or higher level (the chapter end). Returns the texts
    between those two boundaries and the set of pages they span.
    """
    if not text_items or figure_page is None:
        return [], set()

    fig_item_idx = next(
        (i for i, t in enumerate(text_items) if t["page"] == figure_page), None
    )
    if fig_item_idx is None:
        return [], set()

    # Walk backward to find the nearest heading (chapter start)
    chapter_start_idx = 0
    chapter_level = 1
    for i in range(fig_item_idx, -1, -1):
        if "heading" in text_items[i]["label"].lower():
            chapter_start_idx = i
            chapter_level = _heading_level(text_items[i]["text"])
            break

    # Walk forward to find the next heading at same or higher level (chapter end)
    chapter_end_idx = len(text_items)
    for i in range(fig_item_idx + 1, len(text_items)):
        if "heading" in text_items[i]["label"].lower():
            if _heading_level(text_items[i]["text"]) <= chapter_level:
                chapter_end_idx = i
                break

    chapter_slice = text_items[chapter_start_idx:chapter_end_idx]
    texts = [t["text"] for t in chapter_slice]
    pages = {t["page"] for t in chapter_slice if t["page"] is not None}
    return texts, pages


def _collect_keyword_sections(
    text_items: list[dict], keywords: list[str], exclude: set[str]
) -> tuple[list[str], set[int]]:
    """Return texts + pages from sections whose headings match any keyword.

    Uses a capture-flag approach: once a heading matches a keyword, all
    subsequent text items are included until the next heading that does not
    match. Items already present in ``exclude`` are skipped to avoid
    duplicating evidence from higher-priority layers.
    """
    texts = []
    pages = set()
    capture = False
    for t in text_items:
        if "heading" in t["label"].lower():
            capture = any(kw in t["text"].lower() for kw in keywords)
        if capture and t["text"] not in exclude:
            texts.append(t["text"])
            if t["page"]:
                pages.add(t["page"])
    return texts, pages


# ---------------------------------------------------------------------------
# Evidence collection
# ---------------------------------------------------------------------------


def collect_evidence(doc, fig_id: str) -> dict:
    """Collect text and table evidence for one figure in five layers.

    Args:
        doc:    Docling DoclingDocument object (loaded from PKL).
        fig_id: self_ref of the target figure, e.g. ``'#/pictures/5'``.

    Returns:
        dict with layer_1_* through layer_5_* keys. All values are either
        strings or lists of strings (tables are markdown strings).
    """
    # Locate target picture
    target_picture = None
    for pic in doc.pictures:
        if pic.self_ref == fig_id:
            target_picture = pic
            break

    figure_page = None
    if target_picture and target_picture.prov:
        figure_page = target_picture.prov[0].page_no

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

    # --- Build text item index in document reading order ---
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

    # --- Layer 2: texts explicitly citing this figure by number ---
    layer_2_texts = [
        t["text"] for t in text_items if _text_cites_figure(t["text"], fig_id)
    ]

    # --- Layer 3: full chapter containing the figure ---
    layer_3_texts, layer_3_pages = _collect_chapter(text_items, figure_page)
    layer_3_tables = _collect_tables_for_pages(doc, layer_3_pages)

    # --- Layer 4: keyword-filtered sections (location + data, deduplicated) ---
    already_collected = (
        set(layer_2_texts + layer_3_texts) | {caption_text, annotation_text}
    )
    layer_4_loc_texts, layer_4_loc_pages = _collect_keyword_sections(
        text_items, LAYER4_LOCATION_KEYWORDS, exclude=already_collected
    )
    layer_4_loc_tables = _collect_tables_for_pages(doc, layer_4_loc_pages)

    layer_4_data_texts, layer_4_data_pages = _collect_keyword_sections(
        text_items,
        LAYER4_DATA_KEYWORDS,
        exclude=already_collected | set(layer_4_loc_texts),
    )
    layer_4_data_tables = _collect_tables_for_pages(doc, layer_4_data_pages)

    # --- Layer 5: filename only ---
    return {
        "layer_1_caption": caption_text,
        "layer_1_annotation": annotation_text,
        "layer_2_citing_texts": layer_2_texts,
        "layer_3_chapter_texts": layer_3_texts[:50],   # cap to avoid huge prompts
        "layer_3_chapter_tables": layer_3_tables[:5],
        "layer_4_location_texts": layer_4_loc_texts[:30],
        "layer_4_location_tables": layer_4_loc_tables[:3],
        "layer_4_data_texts": layer_4_data_texts[:50],
        "layer_4_data_tables": layer_4_data_tables[:5],
        "layer_5_filename": doc.name,
    }


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------


def build_location_prompt(evidence: dict) -> str:
    """Format evidence for the geolocation LLM call.

    Includes all layers. Tables from L3 and L4-location are included since
    they may contain coordinate tables.
    """
    sections = []
    if evidence["layer_1_caption"]:
        sections.append(f"[L1 - Figure caption]\n{evidence['layer_1_caption']}")
    if evidence["layer_1_annotation"]:
        sections.append(
            f"[L1 - VLM image description (low trust, may hallucinate)]\n"
            f"{evidence['layer_1_annotation']}"
        )
    if evidence["layer_2_citing_texts"]:
        sections.append(
            "[L2 - Text citing this figure]\n"
            + "\n".join(evidence["layer_2_citing_texts"])
        )
    if evidence["layer_3_chapter_texts"]:
        sections.append(
            "[L3 - Chapter containing the figure]\n"
            + "\n".join(evidence["layer_3_chapter_texts"])
        )
    for i, tbl in enumerate(evidence["layer_3_chapter_tables"], 1):
        sections.append(f"[L3 - Table {i} from chapter]\n{tbl}")
    if evidence["layer_4_location_texts"]:
        sections.append(
            "[L4 - Location / introduction sections]\n"
            + "\n".join(evidence["layer_4_location_texts"])
        )
    for i, tbl in enumerate(evidence["layer_4_location_tables"], 1):
        sections.append(f"[L4 - Location table {i}]\n{tbl}")
    sections.append(f"[L5 - Document filename]\n{evidence['layer_5_filename']}")
    return "\n\n".join(sections)


def build_geological_data_prompt(evidence: dict) -> str:
    """Format evidence for the geological data extraction LLM call.

    Emphasises L3 and L4-data tables where borehole/CPT identifiers typically
    appear (results chapters, annexes, appendices).
    """
    sections = []
    if evidence["layer_1_caption"]:
        sections.append(f"[L1 - Figure caption]\n{evidence['layer_1_caption']}")
    if evidence["layer_1_annotation"]:
        sections.append(
            f"[L1 - VLM image description]\n{evidence['layer_1_annotation']}"
        )
    if evidence["layer_2_citing_texts"]:
        sections.append(
            "[L2 - Text citing this figure]\n"
            + "\n".join(evidence["layer_2_citing_texts"])
        )
    if evidence["layer_3_chapter_texts"]:
        sections.append(
            "[L3 - Chapter containing the figure]\n"
            + "\n".join(evidence["layer_3_chapter_texts"])
        )
    for i, tbl in enumerate(evidence["layer_3_chapter_tables"], 1):
        sections.append(f"[L3 - Table {i} from chapter]\n{tbl}")
    if evidence["layer_4_data_texts"]:
        sections.append(
            "[L4 - Results / annex / appendix sections]\n"
            + "\n".join(evidence["layer_4_data_texts"])
        )
    for i, tbl in enumerate(evidence["layer_4_data_tables"], 1):
        sections.append(f"[L4 - Data table {i}]\n{tbl}")
    sections.append(f"[L5 - Document filename]\n{evidence['layer_5_filename']}")
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# LLM calls
# ---------------------------------------------------------------------------


def _call_llm(llm, system_prompt: str, user_content: str) -> str:
    """Make a single LLM call and return the raw response string."""
    if LLM_PROVIDER == "azure":
        response = llm.chat_completion(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ]
        )
        return response["response"]
    else:  # ollama or qwen3.5 — both use DeltaresOllamaLLM
        from langchain.schema import HumanMessage, SystemMessage

        response = llm._generate(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_content),
            ]
        )
        return response.generations[0].message.content


def _parse_llm_json(raw: str, schema_class) -> tuple[dict | None, str | None]:
    """Strip think tags, clean markdown fences, validate against Pydantic schema.

    Returns ``(validated_dict, None)`` on success or ``(None, error_message)``
    on failure. Never raises.
    """
    after_think = raw.split("</think>")[-1].strip()
    cleaned = (
        after_think.strip()
        .strip("`")
        .replace("```json", "")
        .replace("```", "")
        .strip()
    )
    try:
        result = schema_class.model_validate_json(cleaned)
        return result.model_dump(), None
    except (ValidationError, ValueError):
        match = re.search(r"\{[\s\S]*\}", after_think)
        if match:
            try:
                result = schema_class.model_validate_json(match.group(0))
                return result.model_dump(), None
            except (ValidationError, ValueError) as exc:
                return None, str(exc)
        return None, "No JSON object found in LLM response"


def ask_llm_for_location(
    llm, evidence: dict
) -> tuple[dict | None, str, str | None]:
    """Ask the LLM to geolocate the figure.

    Returns ``(parsed_result, raw_response, parse_error)``.
    ``parse_error`` is None on success.
    """
    raw = _call_llm(
        llm,
        _LOCATION_PROMPT,
        "Evidence from document:\n\n" + build_location_prompt(evidence),
    )
    parsed, error = _parse_llm_json(raw, GeoLocationResult)
    if error:
        print(f"  Location parse error: {error}")
    return parsed, raw, error


def ask_llm_for_geological_data(
    llm, evidence: dict
) -> tuple[dict | None, str, str | None]:
    """Ask the LLM to extract geological investigation data for the figure.

    Returns ``(parsed_result, raw_response, parse_error)``.
    ``parse_error`` is None on success.
    """
    raw = _call_llm(
        llm,
        _GEOLOGICAL_DATA_PROMPT,
        "Evidence from document:\n\n" + build_geological_data_prompt(evidence),
    )
    parsed, error = _parse_llm_json(raw, GeologicalData)
    if error:
        print(f"  Geological data parse error: {error}")
    return parsed, raw, error


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def extract_figure_context(
    input_ndjson: str, pkl_dir: str, output_ndjson: str, llm, limit: int = None
):
    with open(input_ndjson, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    figures = {k: v for item in data for k, v in item.items()}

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

                print("  → LLM call 1/2: geolocation ...")
                location, raw_location, loc_error = ask_llm_for_location(
                    llm, evidence
                )

                print("  → LLM call 2/2: geological data ...")
                geo_data, raw_geo, geo_error = ask_llm_for_geological_data(
                    llm, evidence
                )

                record = {
                    "doc": doc_name,
                    "fig_id": fig_id,
                    "location": location,
                    "location_parse_error": loc_error,
                    "geological_data": geo_data,
                    "geological_data_parse_error": geo_error,
                    "evidence": {
                        "layer_1_caption": evidence["layer_1_caption"],
                        "layer_1_annotation": evidence["layer_1_annotation"],
                        "layer_2_citing_texts": evidence["layer_2_citing_texts"],
                        "layer_3_chapter_texts": evidence["layer_3_chapter_texts"],
                        "layer_3_chapter_tables": evidence["layer_3_chapter_tables"],
                        "layer_4_location_texts": evidence["layer_4_location_texts"],
                        "layer_4_location_tables": evidence["layer_4_location_tables"],
                        "layer_4_data_texts": evidence["layer_4_data_texts"],
                        "layer_4_data_tables": evidence["layer_4_data_tables"],
                        "layer_5_filename": evidence["layer_5_filename"],
                    },
                    "llm_raw_location": raw_location,
                    "llm_raw_geological_data": raw_geo,
                    "source_fig_info": fig_info,
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nDone. {counter} figures processed → {output_ndjson}")


if __name__ == "__main__":
    if LLM_PROVIDER == "azure":
        llm = LangchainAPI(model_provider="azure-openai")
        print("Using Azure OpenAI (GPT-4o)")
    elif LLM_PROVIDER == "qwen3.5":
        llm = DeltaresOllamaLLM(base_url=LLM_BASE_URL, model_name=LLM_MODEL_QWEN35)
        print(f"Using Deltares Ollama ({LLM_MODEL_QWEN35})")
    else:  # "ollama"
        llm = DeltaresOllamaLLM(base_url=LLM_BASE_URL, model_name=LLM_MODEL)
        print(f"Using Deltares Ollama ({LLM_MODEL})")

    extract_figure_context(
        INPUT_NDJSON,
        PKL_DIR,
        OUTPUT_NDJSON,
        llm,
        limit=TEST_LIMIT if TEST_MODE else None,
    )
