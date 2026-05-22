"""
extract_figure_context.py

For each accepted cross-section figure, collect text and table evidence in five
layers and make two focused LLM calls per figure:

  1. Geolocation        → GeoLocationResult  (where is this cross-section?)
  2. Geological data    → GeologicalData      (what boreholes/CPTs are referenced?)

Stability filter
────────────────
  Figures whose caption or annotation contains stability-analysis keywords
  (e.g. Plaxis, D-Stability, SF=, glijvlak) are skipped and return None.

Layer structure
───────────────
  L1 — Figure caption + VLM annotation (can be overridden via ANNOTATION_DIR).
  L2 — Paragraphs anywhere in the document that explicitly cite this figure
         by number or name (e.g. "zie Figuur 3.2", "see Figure 3").
  L3 — ±5 paragraphs immediately surrounding the figure in document reading
         order. Uses bbox vertical position to locate the true insertion point
         of the figure in the text flow (not just the first item on the page).
  L4 — Keyword-filtered sections (two separate buckets):
         L4-location  — introduction / study-area / location sections
                        (keywords from layer3_section_heading_keywords.txt)
         L4-data      — results / annex / appendix sections, including
                        generic "Bijlage A / Appendix 1" headings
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
from datetime import datetime
from typing import List, Literal, Optional

import urllib3
from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM
from pydantic import BaseModel, Field, ValidationError
from rag_store import RagStore, load_rag_stores, query_rag_stores

try:
    from langchain.messages import (
            HumanMessage,
            SystemMessage
    )
except ImportError:
    # For older versions of langchain, these were in langchain_core.schema
    from langchain.schema import (
        HumanMessage,
        SystemMessage,
    )

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ---------------------------------------------------------------------------
# Environment detection
# ---------------------------------------------------------------------------
import platform as _platform

# Automatically detected: True when running on the Linux cluster (HAL8),
# False when running locally on Windows.
# Override by setting the environment variable EXTRACT_ENV=cluster or =local.
import os as _os

_env_override = _os.environ.get("EXTRACT_ENV", "").lower()
if _env_override == "cluster":
    ON_CLUSTER = True
elif _env_override == "local":
    ON_CLUSTER = False
else:
    ON_CLUSTER = _platform.system() == "Linux"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
if ON_CLUSTER:
    INPUT_NDJSON = "/p/11212711-ragsms5/results/fab_subset/figures/cross_section_figures_granite_or_gate.ndjson"
    PKL_DIR = "/p/11212711-ragsms5/docs_from_kennisbank/fab_test_subset"
    _OUTPUT_BASE = "/p/11212711-ragsms5/results/fab_subset/extractions/figure_context"
else:
    INPUT_NDJSON = r"P:\11212711-ragsms5\results\fab_subset\figures\cross_section_figures_granite_or_gate.ndjson"
    PKL_DIR = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset"
    _OUTPUT_BASE = r"P:\11212711-ragsms5\results\fab_subset\extractions\figure_context"

# ---------------------------------------------------------------------------
# RAG stores (optional — leave empty list to use evidence-only behaviour)
# ---------------------------------------------------------------------------
# Embedding model used by all FAISS stores (must match the model used to build them).
EMBEDDING_MODEL_PATH = (
    "/p/11212711-ragsms5/embedding_model"
    if ON_CLUSTER
    else r"P:\11212711-ragsms5\embedding_model"
)
# Add RagStore entries here to enable RAG context injection.
# query_for options: "geolocation", "geo_data", or both.
_VECTORSTORE_BASE = (
    "/p/archivedprojects/11211476-ragss/vectorstores"
    if ON_CLUSTER
    else r"P:\archivedprojects\11211476-ragss\vectorstores"
)
_RAG_STORE_CONFIGS: list[RagStore] = [
    RagStore(
        "dinoloket",
        path=f"{_VECTORSTORE_BASE}/faiss_index_dinoloket",
        query_for=("geo_data",),
    ),
    RagStore(
        "geology_nl",
        path=f"{_VECTORSTORE_BASE}/faiss_index_geology_nl",
        query_for=("geo_data", "geolocation"),
    ),
]

# ---------------------------------------------------------------------------
# Annotation sidecar — set to a directory of per-document JSON files to
# override the VLM annotation baked into the PKL.  Set to None to use the
# PKL annotation (Granite, baked in at Docling conversion time).
#
# Example (cluster):  "/p/11212711-ragsms5/results/fab_subset/annotations/llava-phi3_v1"
# Example (local):    r"P:\11212711-ragsms5\results\fab_subset\annotations\llava-phi3_v1"
# ---------------------------------------------------------------------------
ANNOTATION_DIR = None  # type: str | None

# Timestamp is fixed at import time so all output from one run shares the same suffix.
_RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_NDJSON = f"{_OUTPUT_BASE}_{_RUN_ID}.ndjson"

# ---------------------------------------------------------------------------
# LLM config
# ---------------------------------------------------------------------------
# Set LLM_PROVIDER to one of:
#   "azure"   — Azure OpenAI (GPT-4o) via dllmforge
#   "ollama"  — Deltares Ollama with LLM_MODEL (default: llama3.3:latest)
#   "qwen3.5" — Deltares Ollama with qwen3.x:latest (faster, smaller model)
LLM_PROVIDER = "qwen3.5"  # "azure" | "ollama" | "qwen3.5"

if ON_CLUSTER:
    # Cluster: Ollama runs locally on the GPU node
    LLM_BASE_URL = "http://localhost:11434"
    LLM_MODEL = "llama3.3:latest"
    LLM_MODEL_QWEN35 = "qwen3.6:latest"
else:
    # Local: Ollama accessed through the Deltares API gateway
    LLM_BASE_URL = "https://chat-api.directory.intra"
    LLM_MODEL = "llama3.3:latest"
    LLM_MODEL_QWEN35 = "qwen3.5:latest"

# ---------------------------------------------------------------------------
# Test / debug config
# ---------------------------------------------------------------------------
if ON_CLUSTER:
    TEST_MODE = False
    TEST_LIMIT = 3
    TEST_DOC_FILTER = None
else:
    TEST_MODE = True
    TEST_LIMIT = 3
    # Optional: restrict to a single document (set to None to process all documents)
    TEST_DOC_FILTER = "1208254-019-GEO-0002-v02-r-Dijken op Veen II"

# Env-var overrides (useful for SBATCH test runs without changing the script)
# EXTRACT_TEST_MODE=1   → force TEST_MODE=True
# EXTRACT_DOC_FILTER=<doc_name> → restrict to a single document
if _os.environ.get("EXTRACT_TEST_MODE", "").strip() == "1":
    TEST_MODE = True
_doc_filter_env = _os.environ.get("EXTRACT_DOC_FILTER", "").strip()
if _doc_filter_env:
    TEST_DOC_FILTER = _doc_filter_env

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


def _load_annotation_sidecar(doc_name: str) -> dict[str, str]:
    """Load per-figure annotation overrides from the sidecar directory.

    Returns a ``{fig_id: annotation_text}`` dict, or an empty dict when
    ``ANNOTATION_DIR`` is not set or the file for this document does not exist.
    """
    if not ANNOTATION_DIR:
        return {}
    path = pathlib.Path(ANNOTATION_DIR) / f"{doc_name}.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            fig_id: entry.get("annotation", "")
            for fig_id, entry in data.items()
            if isinstance(entry, dict)
        }
    except Exception as exc:
        print(f"  Warning: could not load annotation sidecar for {doc_name}: {exc}")
        return {}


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


def _text_cites_figure(text: str, fig_num: str) -> bool:
    """Return True if *text* explicitly cites a figure by *fig_num*.

    *fig_num* is the bare number string extracted from the caption or
    annotation, e.g. ``'3.2'`` or ``'3'``.  The function handles all
    common reference variants used in Dutch and English reports::

        Figuur 3.2   Figure 3.2   Fig. 3.2   Fig 3.2   Afbeelding 3.2
        Figuur-3.2   Figure-3.2   Fig.-3.2   Fig3.2    Figuur3.2

    The separator between the keyword and the number may be a space,
    hyphen, period, or nothing at all.
    """
    if not fig_num:
        return False
    escaped = re.escape(fig_num)
    # separator: zero or more of [ -.] between keyword and number
    pattern = rf"(?:figuu?r|fig\.?|figure|afbeelding)[\s\-\.]*{escaped}(?!\d)"
    return bool(re.search(pattern, text, re.IGNORECASE))


def _extract_figure_num(caption: str, annotation: str = "") -> str:
    """Extract the bare figure number from the caption or annotation.

    Tries *caption* first; falls back to *annotation* if no match.
    Returns just the number string (e.g. ``'3.2'``, ``'3'``) so that
    :func:`_text_cites_figure` can build flexible patterns around it.
    Returns an empty string when no figure number can be found.

    Recognised prefixes: Figuur, Figure, Fig, Fig., Afbeelding.
    """
    _LABEL_RE = re.compile(
        r"(?:figuu?r|fig\.?|figure|afbeelding)[\s\-\.]*" r"(\d+(?:\.\d+)*)",
        re.IGNORECASE,
    )
    for src in (caption, annotation):
        if src:
            m = _LABEL_RE.search(src.strip())
            if m:
                return m.group(1)
    return ""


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


def _collect_proximity(
    text_items: list[dict],
    figure_page: int | None,
    figure_top: float | None,
    n_before: int = 5,
    n_after: int = 5,
) -> tuple[list[str], set[int]]:
    """Return the N text items immediately before and after the figure.

    Correctly locates the figure's position in the text flow using page number
    and vertical bbox position.  ``figure_top`` is the top edge of the figure's
    bounding box in PDF coordinate space (origin bottom-left, y increases
    upward), so a *larger* value means higher on the page and therefore
    *earlier* in reading order.

    Falls back to treating the figure as at the top of its page when no
    bbox information is available.
    """
    if not text_items or figure_page is None:
        return [], set()

    if figure_top is not None:
        # PDF space: higher top-coordinate = higher on page = earlier in reading order.
        # "before": earlier page, or same page with text top-edge ABOVE the figure.
        # "after" : later page,  or same page with text top-edge BELOW the figure.
        before = [
            t
            for t in text_items
            if t["page"] is not None
            and (
                t["page"] < figure_page
                or (t["page"] == figure_page and t.get("top", 0.0) > figure_top)
            )
        ]
        after = [
            t
            for t in text_items
            if t["page"] is not None
            and (
                t["page"] > figure_page
                or (t["page"] == figure_page and t.get("top", 0.0) < figure_top)
            )
        ]
    else:
        # Fallback: split at the first item on the figure's page
        fig_item_idx = next(
            (i for i, t in enumerate(text_items) if t["page"] == figure_page), 0
        )
        before = text_items[:fig_item_idx]
        after = text_items[fig_item_idx:]

    selected = before[-n_before:] + after[:n_after]
    texts = [t["text"] for t in selected]
    pages = {t["page"] for t in selected if t["page"] is not None}
    return texts, pages


def _collect_keyword_sections(
    text_items: list[dict], keywords: list[str], exclude: set[str]
) -> tuple[list[str], set[int]]:
    """Return texts + pages from sections whose headings match any keyword.

    Uses a capture-flag approach: once a heading matches a keyword, all
    subsequent text items are included until the next heading that does not
    match. Items already present in ``exclude`` are skipped to avoid
    duplicating evidence from higher-priority layers.

    Also captures sections with generic annex/appendix headings like
    "Bijlage A", "Appendix 1", "Bijlage 3.2" regardless of keyword lists.
    """
    _ANNEX_RE = re.compile(
        r"^(bijlage|appendix|annex|attachment)\s*[\dA-Za-z\.]+",
        re.IGNORECASE,
    )
    texts = []
    pages = set()
    capture = False
    for t in text_items:
        if "heading" in t["label"].lower():
            keyword_match = any(kw in t["text"].lower() for kw in keywords)
            annex_match = bool(_ANNEX_RE.match(t["text"].strip()))
            capture = keyword_match or annex_match
        if capture and t["text"] not in exclude:
            texts.append(t["text"])
            if t["page"]:
                pages.add(t["page"])
    return texts, pages


# ---------------------------------------------------------------------------
# Evidence collection
# ---------------------------------------------------------------------------


def collect_evidence(
    doc, fig_id: str, annotation_overrides: dict[str, str] | None = None
) -> dict:
    """Collect text and table evidence for one figure in five layers.

    Args:
        doc:                  Docling DoclingDocument object (loaded from PKL).
        fig_id:               self_ref of the target figure, e.g. ``'#/pictures/5'``.
        annotation_overrides: optional ``{fig_id: annotation_text}`` dict from a
                              sidecar file.  When provided and the fig_id is present,
                              the sidecar annotation replaces the one baked into the PKL.

    Returns:
        dict with layer_1_* through layer_5_* keys.
    """
    # Locate target picture
    target_picture = None
    for pic in doc.pictures:
        if pic.self_ref == fig_id:
            target_picture = pic
            break

    figure_page = None
    figure_top = None
    if target_picture and target_picture.prov:
        figure_page = target_picture.prov[0].page_no
        try:
            figure_top = target_picture.prov[0].bbox.t
        except AttributeError:
            pass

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

    # Override with sidecar annotation if available
    if annotation_overrides:
        sidecar_text = annotation_overrides.get(fig_id, "")
        if sidecar_text:
            annotation_text = sidecar_text

    # --- Layer 1: children texts (OCR/VLM text items inside the figure) ---
    # Docling stores all text extracted from within the figure as RefItems in
    # pic.children, each pointing to a doc.texts entry.  These include axis
    # labels, borehole/CPT IDs, depth values, legend entries, profile names, etc.
    children_texts = []
    if target_picture:
        caption_crefs = {
            c.cref
            for c in getattr(target_picture, "captions", [])
            if hasattr(c, "cref")
        }
        for child in getattr(target_picture, "children", []) or []:
            cref = getattr(child, "cref", None)
            if not cref or "/texts/" not in cref or cref in caption_crefs:
                continue
            try:
                idx = int(cref.split("/")[-1])
                text = doc.texts[idx].orig
                if text and text.strip():
                    children_texts.append(text.strip())
            except (IndexError, ValueError):
                pass

    # --- Build text item index in document reading order ---
    text_items = []
    for t in doc.texts:
        page = t.prov[0].page_no if t.prov else None
        try:
            top = t.prov[0].bbox.t if t.prov else 0.0
        except AttributeError:
            top = 0.0
        text_items.append(
            {
                "page": page,
                "top": top,
                "text": t.orig,
                "label": str(t.label),
                "self_ref": t.self_ref,
            }
        )

    # --- Layer 2: texts explicitly citing this figure by number ---
    fig_num = _extract_figure_num(caption_text, annotation_text)
    layer_2_texts = [
        t["text"] for t in text_items if _text_cites_figure(t["text"], fig_num)
    ]

    # --- Layer 3: ±5 paragraphs around the figure (bbox-corrected position) ---
    layer_3_texts, layer_3_pages = _collect_proximity(
        text_items, figure_page, figure_top, n_before=5, n_after=5
    )
    layer_3_tables = _collect_tables_for_pages(doc, layer_3_pages)

    # --- Layer 4: keyword-filtered sections (location + data, deduplicated) ---
    already_collected = set(layer_2_texts + layer_3_texts) | {
        caption_text,
        annotation_text,
    }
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
        "layer_1_children_texts": children_texts,
        "layer_2_citing_texts": layer_2_texts,
        "layer_3_proximity_texts": layer_3_texts,
        "layer_3_proximity_tables": layer_3_tables,
        "layer_4_location_texts": layer_4_loc_texts[:30],
        "layer_4_location_tables": layer_4_loc_tables[:3],
        "layer_4_data_texts": layer_4_data_texts[:50],
        "layer_4_data_tables": layer_4_data_tables[:8],
        "layer_5_filename": doc.name,
    }


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------


def build_location_prompt(evidence: dict, rag_context: str = "") -> str:
    """Format evidence for the geolocation LLM call.

    Includes all layers. Tables from L3 (proximity) and L4 (location sections)
    are included since they may contain coordinate tables.
    """
    sections = []
    if evidence["layer_1_caption"]:
        sections.append(f"[L1 - Figure caption]\n{evidence['layer_1_caption']}")
    if evidence["layer_1_annotation"]:
        sections.append(
            f"[L1 - VLM image description (low trust, may hallucinate)]\n"
            f"{evidence['layer_1_annotation']}"
        )
    if evidence["layer_1_children_texts"]:
        sections.append(
            "[L1 - Text extracted from inside the figure (axis labels, IDs, legend)]\n"
            + "\n".join(evidence["layer_1_children_texts"])
        )
    if evidence["layer_2_citing_texts"]:
        sections.append(
            "[L2 - Text citing this figure]\n"
            + "\n".join(evidence["layer_2_citing_texts"])
        )
    if evidence["layer_3_proximity_texts"]:
        sections.append(
            "[L3 - Paragraphs immediately around the figure]\n"
            + "\n".join(evidence["layer_3_proximity_texts"])
        )
    for i, tbl in enumerate(evidence["layer_3_proximity_tables"], 1):
        sections.append(f"[L3 - Table {i} near figure]\n{tbl}")
    if evidence["layer_4_location_texts"]:
        sections.append(
            "[L4 - Location / introduction sections]\n"
            + "\n".join(evidence["layer_4_location_texts"])
        )
    for i, tbl in enumerate(evidence["layer_4_location_tables"], 1):
        sections.append(f"[L4 - Location table {i}]\n{tbl}")
    sections.append(f"[L5 - Document filename]\n{evidence['layer_5_filename']}")
    # RAG context (if any) is appended at the end with a clear label, so the model
    # can use it if relevant but won't get confused about which layer it came from.
    if rag_context:
        sections.append("[REFERENCE CONTEXT from knowledge base]\n" + rag_context)
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Regex-based candidate ID extraction
# ---------------------------------------------------------------------------

_CANDIDATE_PATTERNS = [
    # Boreholes
    r"\bBH?-?\d[A-Z0-9]{0,8}\b",  # B01, BH01, B-12, BH-001, B-12TS23
    r"\bH-?\d[A-Z0-9]{0,8}\b",  # H001, H-001
    r"\bDKMP-?[A-Z0-9]{1,9}\b",  # DKMP01, DKMP-3
    r"\bDKMS-?[A-Z0-9]{1,9}\b",  # DKMS01, DKMS-3
    r"\bDKM-?[A-Z0-9]{1,9}\b",  # DKM001, DKM-3
    r"\bDK-?[A-Z0-9]{1,9}\b",  # DK01, DK-01
    # CPTs
    r"\bSCPT-?[A-Z0-9]{0,9}\b",  # SCPT01, SCPT-2
    r"\bCPT-?\d[A-Z0-9]{0,8}\b",  # CPT3, CPT-5
    r"\bS-?\d[A-Z0-9]{0,8}\b",  # S01, S-001 (digit required after prefix)
    r"\bDSS-?\d[A-Z0-9]{0,8}\b",  # DSS01, DSS-2
    r"\DKMS-?\d[A-Z0-9]{0,8}\b",  # DKMS3, DKMS-3 (digit required after prefix)
    # Other tests
    r"\bSPT-?\d*[A-Z0-9]{0,8}\b",  # SPT, SPT3, SPT-2
    r"\bTX-?\d[A-Z0-9]{0,8}\b",  # TX01, TX-01
    r"\bT-\d[A-Z0-9]{0,8}\b",  # T-3 (dash required to avoid matching 'T' alone)
    r"\bM-?\d[A-Z0-9]{0,8}\b",  # M3, M-001 (digit required after prefix)
]

_CANDIDATE_RE = re.compile("|".join(_CANDIDATE_PATTERNS), flags=re.IGNORECASE)


def _extract_candidate_ids(evidence: dict) -> list[str]:
    """Scan all evidence layers (including text_in_plot from VLM) for candidate IDs.

    Returns a deduplicated sorted list of candidate strings for the LLM to verify.
    """
    # Collect all text blobs to scan
    blobs: list[str] = []
    for key in (
        "layer_1_caption",
        "layer_1_annotation",
        "layer_1_children_texts",
        "layer_2_citing_texts",
        "layer_3_proximity_texts",
        "layer_4_data_texts",
        "layer_5_filename",
    ):
        val = evidence.get(key, "")
        if isinstance(val, list):
            blobs.extend(val)
        elif val:
            blobs.append(val)

    for tables in (
        evidence.get("layer_3_proximity_tables", []),
        evidence.get("layer_4_data_tables", []),
    ):
        blobs.extend(tables)

    # Also scan text_in_plot from the VLM annotation JSON
    annotation = evidence.get("layer_1_annotation", "")
    if annotation:
        try:
            ann_obj = json.loads(annotation)
            tip = ann_obj.get("text_in_plot")
            if isinstance(tip, list):
                blobs.extend(tip)
            elif isinstance(tip, str) and tip.strip():
                blobs.append(tip)
            # bool (True/False) carries no text content — skip
        except (json.JSONDecodeError, TypeError):
            pass

    candidates: set[str] = set()
    for blob in blobs:
        if blob:
            for match in _CANDIDATE_RE.finditer(blob):
                candidates.add(match.group(0))

    return sorted(candidates)


def build_geological_data_prompt(evidence: dict, rag_context: str = "") -> str:
    """Format evidence for the geological data extraction LLM call.

    Emphasises L1 text_in_plot, L3/L4 tables, and prepends regex candidates.
    """
    sections = []

    # L1 caption
    if evidence["layer_1_caption"]:
        sections.append(f"[L1 - Figure caption]\n{evidence['layer_1_caption']}")

    # L1 children texts — direct OCR/VLM text items from inside the figure.
    # This is the most reliable source for borehole IDs, CPT codes, axis labels, etc.
    if evidence["layer_1_children_texts"]:
        sections.append(
            "[L1 - Text extracted from inside the figure (borehole/CPT IDs, axis labels, legend)]\n"
            + "\n".join(evidence["layer_1_children_texts"])
        )

    # L1 VLM annotation — extract text_in_plot explicitly before the full blob
    annotation = evidence.get("layer_1_annotation", "")
    if annotation:
        try:
            ann_obj = json.loads(annotation)
            tip = ann_obj.get("text_in_plot")
            if isinstance(tip, list) and tip:
                tip_lines = tip
            elif isinstance(tip, str) and tip.strip():
                tip_lines = [tip.strip()]
            else:
                tip_lines = []
            if tip_lines:
                sections.append(
                    "[L1 - Text labels visible inside the figure (text_in_plot)]\n"
                    + "\n".join(tip_lines)
                )
        except (json.JSONDecodeError, TypeError):
            pass
        sections.append(f"[L1 - VLM image description]\n{annotation}")

    if evidence["layer_2_citing_texts"]:
        sections.append(
            "[L2 - Text citing this figure]\n"
            + "\n".join(evidence["layer_2_citing_texts"])
        )
    if evidence["layer_3_proximity_texts"]:
        sections.append(
            "[L3 - Paragraphs immediately around the figure]\n"
            + "\n".join(evidence["layer_3_proximity_texts"])
        )
    for i, tbl in enumerate(evidence["layer_3_proximity_tables"], 1):
        sections.append(f"[L3 - Table {i} near figure]\n{tbl}")
    if evidence["layer_4_data_texts"]:
        sections.append(
            "[L4 - Results / annex / appendix sections]\n"
            + "\n".join(evidence["layer_4_data_texts"])
        )
    for i, tbl in enumerate(evidence["layer_4_data_tables"], 1):
        sections.append(f"[L4 - Data table {i}]\n{tbl}")
    sections.append(f"[L5 - Document filename]\n{evidence['layer_5_filename']}")

    # Append regex candidates as a checklist
    candidates = _extract_candidate_ids(evidence)
    if candidates:
        sections.append(
            "[REGEX CANDIDATES - verify each one]\n" + ", ".join(candidates)
        )
    
    # RAG context (if any) is appended at the end with a clear label, so the model
    # can use it if relevant but won't get confused about which layer it came from.
    if rag_context:
        sections.append("[FORMATION REFERENCE from knowledge base]\n" + rag_context)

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
        after_think.strip().strip("`").replace("```json", "").replace("```", "").strip()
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
    llm, evidence: dict, rag_context: str = ""
) -> tuple[dict | None, str, str | None]:
    """Ask the LLM to geolocate the figure.

    Returns ``(parsed_result, raw_response, parse_error)``.
    ``parse_error`` is None on success.
    """
    raw = _call_llm(
        llm,
        _LOCATION_PROMPT,
        "Evidence from document:\n\n" + build_location_prompt(evidence, rag_context),
    )
    parsed, error = _parse_llm_json(raw, GeoLocationResult)
    if error:
        print(f"  Location parse error: {error}")
    return parsed, raw, error


def ask_llm_for_geological_data(
    llm, evidence: dict, rag_context: str = ""
) -> tuple[dict | None, str, str | None]:
    """Ask the LLM to extract geological investigation data for the figure.

    Returns ``(parsed_result, raw_response, parse_error)``.
    ``parse_error`` is None on success.
    """
    raw = _call_llm(
        llm,
        _GEOLOGICAL_DATA_PROMPT,
        "Evidence from document:\n\n"
        + build_geological_data_prompt(evidence, rag_context),
    )
    parsed, error = _parse_llm_json(raw, GeologicalData)
    if error:
        print(f"  Geological data parse error: {error}")
    return parsed, raw, error


# ---------------------------------------------------------------------------
# Stability-model figure filter
# ---------------------------------------------------------------------------
# Mirrors the is_stability_model field logic in reannotate_vlm_prompt_v3.md.
# Applied via caption + annotation text so no reannotation is required.
_STABILITY_SOFTWARE = _load_keywords("stability_software.txt")
_STABILITY_KEYWORDS = _load_keywords("stability_keywords.txt")


def _is_stability_figure(fig_info: dict) -> bool:
    """Return True if caption/annotation text indicates a stability-model figure
    (e.g. Plaxis, D-Stability output) that should be skipped."""
    parts = [
        fig_info.get("caption") or "",
        fig_info.get("annotation") or "",
        json.dumps(fig_info.get("annotation_json") or {}),
    ]
    text = " ".join(parts).lower()
    for sw in _STABILITY_SOFTWARE:
        if sw in text:
            return True
    for kw in _STABILITY_KEYWORDS:
        if kw in text:
            return True
    return False


def extract_figure_context(doc_name, fig_id, fig_info, doc, llm, rag_stores=None):
    if _is_stability_figure(fig_info):
        print(f"  → Skipped: stability model figure (Plaxis/DStability/FEM)")
        return None
    annotation_overrides = _load_annotation_sidecar(doc_name)
    if annotation_overrides and fig_id in annotation_overrides:
        print(f"  [sidecar annotation loaded for {fig_id}]")
    evidence = collect_evidence(doc, fig_id, annotation_overrides)

    # Build a short query string for RAG retrieval.
    # Caption + VLM annotation give the richest semantic signal for the figure content.
    _rag_query = " ".join(
        filter(
            None,
            [
                evidence.get("layer_1_caption", ""),
                evidence.get("layer_1_annotation", ""),
                evidence.get("layer_5_filename", ""),
            ],
        )
    )
    rag_loc = query_rag_stores(rag_stores or [], _rag_query, "geolocation")
    rag_data = query_rag_stores(rag_stores or [], _rag_query, "geo_data")

    print("  → LLM call 1/2: geolocation ...")
    location, raw_location, loc_error = ask_llm_for_location(
        llm, evidence, rag_context=rag_loc
    )

    print("  → LLM call 2/2: geological data ...")
    geo_data, raw_geo, geo_error = ask_llm_for_geological_data(
        llm, evidence, rag_context=rag_data
    )
    return {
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
            "layer_3_proximity_texts": evidence["layer_3_proximity_texts"],
            "layer_3_proximity_tables": evidence["layer_3_proximity_tables"],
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


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def extract_figure_context_for_doc(
    input_ndjson: str,
    pkl_dir: str,
    output_ndjson: str,
    llm,
    limit: int = None,
    rag_stores: list = None,
):
    with open(input_ndjson, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    figures = {k: v for item in data for k, v in item.items()}

    if TEST_MODE and TEST_DOC_FILTER:
        figures = {k: v for k, v in figures.items() if k == TEST_DOC_FILTER}
        if not figures:
            print(
                f"Warning: TEST_DOC_FILTER '{TEST_DOC_FILTER}' not found in input NDJSON."
            )
            return
        print(f"Filtered to document: {TEST_DOC_FILTER}")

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
                record = extract_figure_context(
                    doc_name, fig_id, fig_info, doc, llm, rag_stores=rag_stores
                )
                if record is None:  # stability figure skipped
                    continue
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()

    print(f"\nDone. {counter} figures processed → {output_ndjson}")


if __name__ == "__main__":
    print(f"Environment: {'CLUSTER (Linux)' if ON_CLUSTER else 'LOCAL (Windows)'}")
    print(f"LLM endpoint: {LLM_BASE_URL}")
    print(f"TEST_MODE: {TEST_MODE}")
    if LLM_PROVIDER == "azure":
        from dllmforge.langchain_api import LangchainAPI

        llm = LangchainAPI(model_provider="azure-openai")
        print("Using Azure OpenAI (GPT-4o)")
    elif LLM_PROVIDER == "qwen3.5":
        llm = DeltaresOllamaLLM(base_url=LLM_BASE_URL, model_name=LLM_MODEL_QWEN35)
        print(f"Using Deltares Ollama ({LLM_MODEL_QWEN35})")
    else:  # "ollama"
        llm = DeltaresOllamaLLM(base_url=LLM_BASE_URL, model_name=LLM_MODEL)
        print(f"Using Deltares Ollama ({LLM_MODEL})")

    _limit = TEST_LIMIT if TEST_MODE else None
    _rag_stores = load_rag_stores(_RAG_STORE_CONFIGS, EMBEDDING_MODEL_PATH)
    extract_figure_context_for_doc(
        INPUT_NDJSON,
        PKL_DIR,
        OUTPUT_NDJSON,
        llm,
        limit=_limit,
        rag_stores=_rag_stores,
    )
