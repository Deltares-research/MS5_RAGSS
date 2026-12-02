"""Discover supporting maps without model calls; optionally extract alignments."""

import pathlib as _pl
import sys as _sys

_XS = _pl.Path(__file__).resolve().parents[1]
_sys.path.extend(str(p) for p in (_XS, *_XS.iterdir()) if p.is_dir() and p.name != "__pycache__" and str(p) not in _sys.path)
import copy
import functools
import hashlib
import json
import math
import pathlib
import re
import time

from datetime import datetime, timezone
from dataclasses import dataclass


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]

@dataclass
class RunConfig:
    """Edit these settings, then run this script without command-line arguments."""

    mode: str = "discover" # extract discover
    input_path: pathlib.Path = pathlib.Path(r"P:\11212711-ragsms5\finegrained_cross_sections\docling")
    # r"\11209639-004-GEO-0001_v0.1-Borssele II Site evaluation geological and geotechnical characteristics and hazards1-voor publicatie.pkl") # PROJECT_ROOT / "map_candidates.json"
    manifest_path: pathlib.Path | None = PROJECT_ROOT / "map_candidates_repaired.json"
    output_path: pathlib.Path | None = None
    repair_captions: bool = True
    trust_pickle: bool = True
    pdf_dir: pathlib.Path | None = pathlib.Path(r"P:\11212711-ragsms5\finegrained_cross_sections\docs")
    cache_dir: pathlib.Path | None = None
    max_requests: int = 1000
    max_per_document: int = 1000
    dpi: int = 200
    max_residual_pixels: float = 5.0
    timeout: float = 120
    max_completion_tokens: int = 4096
    refresh: bool = False
    # Case-insensitive document-name substrings, e.g. ("Sloehaven",). Empty = all documents.
    # Filtered runs merge into the existing output and leave other documents untouched.
    documents: tuple[str, ...] = ()


RUN_CONFIG = RunConfig()


if __package__:
    from .figure_caption_association import FIGURE_NUMBER_DASHES, FIGURE_NUMBER_PATTERN, normalize_figure_number
else:
    from figure_caption_association import FIGURE_NUMBER_DASHES, FIGURE_NUMBER_PATTERN, normalize_figure_number


SCHEMA_VERSION = 1
_DASH = "-" + FIGURE_NUMBER_DASHES
_FIGURE_REFERENCE = re.compile(
    rf"\b(?:fig(?:ure)?s?\.?|figuur|afb(?:eelding)?\.?)\s*({FIGURE_NUMBER_PATTERN})(?!\w)",
    re.IGNORECASE,
)
_MAP_HINT = re.compile(
    r"\b(?:maps?|location plan|site plan|overview plan|kaarten?|situatie(?:kaart|tekening)?|overzichtskaart)\b",
    re.IGNORECASE,
)
_LOCATION_REFERENCE = re.compile(
    r"\b(?:location|locations|alignment|alignments|trajectory|trajectories|ligging|locatie|locaties|situering)\b",
    re.IGNORECASE,
)
_SECTION_HINT = re.compile(r"\b(?:cross[ -]?sections?|profiles?|doorsneden?|profielen?)\b", re.IGNORECASE)
_LOCATION_BEFORE_END = re.compile(
    r"(?:\b(?:as\s+|location\s+|ligging\s+)?(?:indicated|marked|plotted|aangegeven|weergegeven)\s+(?:in|on|op)"
    r"|\bas\s+shown\s+on)\s*(?:the\s+|de\s+)?$",
    re.IGNORECASE,
)
_LOCATION_AFTER = re.compile(
    r"\s*[),]?\s*(?:"
    r"(?:shows?|indicates?|depicts?|presents?)\s+(?:the\s+)?(?:locations?|positions?|alignments?|trajector(?:y|ies))\b"
    r"|(?:for|voor)\s+(?:the\s+|de\s+|het\s+)?(?:locations?|positions?|alignments?|trajector(?:y|ies)"
    r"|ligging|locatie|situering|trac[eé])\b)",
    re.IGNORECASE,
)
_BEARINGS = {"N": 0, "NE": 45, "E": 90, "SE": 135, "S": 180, "SW": 225, "W": 270, "NW": 315}
_COMPASS_WORDS = {"north": "N", "noord": "N", "south": "S", "zuid": "S", "east": "E", "oost": "E", "west": "W"}
_COMPASS_TOKEN = r"(NW|NE|SW|SE|N|S|E|W)"
_DIRECTION_PAIR = re.compile(
    rf"(?<![A-Za-z]){_COMPASS_TOKEN}\s*[{_DASH}]\s*{_COMPASS_TOKEN}(?![A-Za-z])"
    rf"|\bfrom\s+(?:the\s+)?{_COMPASS_TOKEN}\s+to\s+(?:the\s+)?{_COMPASS_TOKEN}(?![A-Za-z])",
    re.IGNORECASE,
)
_NAMED_KEYWORDS = (
    r"(?:cross[\s-]?sections?|(?:dwars)?doorsneden?|profiles?|profiel(?:en)?|profil|sections?"
    r"|raai(?:en)?|transects?|lines?|lijn(?:en)?)"
)
_NAMED_LABEL = re.compile(rf"^\s*{_NAMED_KEYWORDS}\s*[-#.:]?\s*([A-Za-z]?\d+[A-Za-z]?|[A-Za-z]{{1,2}})\s*$", re.IGNORECASE)
_QUALIFIER_STOPWORDS = {"line", "section", "profile", "cross", "transect", "site", "and", "the"}
_PRIMES = "'\u2032\u2019"


def _abbreviate_compass(text):
    text = re.sub(
        r"\b(north|south|noord|zuid)[\s-]?(east|west|oost)\b",
        lambda match: _COMPASS_WORDS[match.group(1).lower()] + _COMPASS_WORDS[match.group(2).lower()],
        text, flags=re.IGNORECASE,
    )
    return re.sub(
        r"\b(north|south|east|west|noord|zuid|oost)\b",
        lambda match: _COMPASS_WORDS[match.group(1).lower()], text, flags=re.IGNORECASE,
    )


def _pair_axis(first, second):
    first, second = _BEARINGS[first.upper()], _BEARINGS[second.upper()]
    return first % 180 if (second - first) % 360 == 180 else None


def direction_pairs(text):
    """Return opposite compass pairs ('W - E', 'Northwest – southeast', 'from S to N') with their axis."""
    pairs = []
    for match in _DIRECTION_PAIR.finditer(_abbreviate_compass(text or "")):
        first, second = [group.upper() for group in match.groups() if group]
        axis = _pair_axis(first, second)
        if axis is not None:
            pairs.append({"pair": (first, second), "axis": axis})
    return pairs


def direction_axis(text):
    pairs = direction_pairs(text)
    return pairs[0]["axis"] if pairs else None


def parse_alignment_label(alignment):
    """Classify a map label as endpoint letters, a named profile, a direction (+qualifier) or literal text."""
    start = (alignment.get("start_label") or "").strip().rstrip(_PRIMES)
    end = (alignment.get("end_label") or "").strip().rstrip(_PRIMES)
    label = (alignment.get("label") or "").strip()
    if start and end and start.upper() in _BEARINGS and end.upper() in _BEARINGS and _pair_axis(start, end) is not None:
        rest = re.sub(rf"(?<![A-Za-z]){start}\s*[{_DASH}]?\s*{end}(?![A-Za-z])", " ", label, flags=re.IGNORECASE)
        return _direction_label(start.upper(), end.upper(), rest)
    if start and end:
        return {"style": "endpoint", "start": start, "end": end}
    named = _NAMED_LABEL.match(label)
    if named:
        return {"style": "named", "id": named.group(1)}
    abbreviated = _abbreviate_compass(label)
    match = _DIRECTION_PAIR.search(abbreviated)
    if match:
        first, second = [group.upper() for group in match.groups() if group]
        if _pair_axis(first, second) is not None:
            return _direction_label(first, second, abbreviated[:match.start()] + " " + abbreviated[match.end():])
    if len(label) >= 2:
        return {"style": "literal", "label": label}
    return None


def _direction_label(first, second, rest):
    qualifiers = [
        token for token in re.findall(r"[A-Za-z0-9]+", rest)
        if token.lower() not in _QUALIFIER_STOPWORDS
    ]
    return {"style": "direction", "pair": (first, second), "axis": _pair_axis(first, second), "qualifiers": qualifiers}


def _word(token):
    return r"(?<![A-Za-z0-9])" + re.escape(token) + r"(?![A-Za-z0-9])"


def match_alignment_label(alignment, text, parsed=None):
    """Return {'style', 'strength', 'evidence'} when the text names this alignment, otherwise None."""
    parsed = parse_alignment_label(alignment) if parsed is None else parsed
    if not parsed or not text:
        return None
    style = parsed["style"]
    if style == "endpoint":
        start, end = re.escape(parsed["start"]), re.escape(parsed["end"])
        separated = start + rf"\s*[{_PRIMES}]?\s*[{_DASH}]\s*" + end + rf"\s*[{_PRIMES}]?"
        compact = re.escape(parsed["start"] + parsed["end"]) + rf"[{_PRIMES}]"
        match = re.search(r"(?<!\w)(?:" + separated + "|" + compact + r")(?!\w)", text, re.IGNORECASE)
        strength = 3
    elif style == "named":
        match = re.search(
            rf"(?<!\w){_NAMED_KEYWORDS}\s*[-#.:]?\s*{re.escape(parsed['id'])}(?!\w|[.,]\d)", text, re.IGNORECASE,
        )
        strength = 3
    elif style == "direction":
        same_axis = [item for item in direction_pairs(text) if set(item["pair"]) == set(parsed["pair"])]
        qualifiers_present = all(re.search(_word(token), text, re.IGNORECASE) for token in parsed["qualifiers"])
        if not same_axis or not qualifiers_present:
            return None
        return {
            "style": style, "strength": 3 if parsed["qualifiers"] else 2,
            "evidence": "-".join(same_axis[0]["pair"]) + "".join(" " + token for token in parsed["qualifiers"]),
        }
    else:
        match = re.search(_word(parsed["label"]), text, re.IGNORECASE)
        strength = 1
    return {"style": style, "strength": strength, "evidence": match.group(0)} if match else None


def alignment_label_in_text(alignment, text):
    return match_alignment_label(alignment, text) is not None


@functools.lru_cache(maxsize=8)
def pdf_page_texts(path):
    import fitz

    with fitz.open(path) as document:
        return tuple(page.get_text() for page in document)


def _document_page_texts(map_info):
    location = str(map_info.get("document_location") or "")
    if not location.lower().endswith(".pdf") or not pathlib.Path(location).is_file():
        return None
    try:
        return pdf_page_texts(location)
    except Exception:
        return None


def alignment_text_mentions(page_texts, alignment, alignments, max_mentions=20):
    """Find report lines naming a profile-style alignment, with nearby direction and figure numbers."""
    parsed = parse_alignment_label(alignment)
    if not page_texts or not parsed or not (
        parsed["style"] == "named" or (parsed["style"] == "direction" and parsed["qualifiers"])
    ):
        return []
    others = [item for item in alignments if item is not alignment]
    mentions = []
    for page_index, text in enumerate(page_texts):
        lines = [" ".join(line.split()) for line in text.splitlines()]
        for index, line in enumerate(lines):
            if not match_alignment_label(alignment, line, parsed):
                continue
            snippet = " ".join(item for item in lines[max(0, index - 1):index + 2] if item)
            names_other = any(match_alignment_label(other, line) for other in others)
            axis = None if names_other else direction_axis(line)
            mentions.append({
                "page_no_0based": page_index,
                "line": line,
                "snippet": snippet[:400],
                "direction_axis": axis,
                "figure_numbers": figure_numbers(snippet),
                "is_toc": bool(re.search(r"(?:\.\s?){4,}", line)),
            })
            if len(mentions) >= max_mentions:
                return mentions
    return mentions


def _alignment_axis(alignment, parsed):
    """Direction is supporting evidence: explicit text, label, report text, grid bearing, then pixels."""
    axis = direction_axis(alignment.get("direction_text") or "")
    if axis is not None:
        return axis, "direction_text"
    if parsed and parsed["style"] == "direction":
        return parsed["axis"], "label"
    axes = [item["direction_axis"] for item in alignment.get("text_mentions", []) if item["direction_axis"] is not None]
    if axes:
        return max(set(axes), key=axes.count), "text_mentions"
    if alignment.get("grid_bearing_degrees") is not None:
        return alignment["grid_bearing_degrees"] % 180, "grid_bearing"
    vertices = alignment.get("vertices") or []
    if len(vertices) >= 2:
        (x0, y0), (x1, y1) = vertices[0], vertices[-1]
        if (x0, y0) != (x1, y1):
            return round(math.degrees(math.atan2(x1 - x0, y0 - y1)) % 180, 1), "pixel_vertices_assuming_north_up"
    return None, None


def _figure_number_owner(document, map_id):
    numbers = figure_numbers((document["figures"][map_id].get("caption") or "")[:160])[:1]
    if not numbers:
        return None
    owners = [
        fig_id for fig_id, info in document["figures"].items()
        if figure_numbers((info.get("caption") or "")[:160])[:1] == numbers
    ]
    return numbers[0] if owners == [map_id] else None


def link_alignment_candidates(document, map_id, geometry, page_texts=None):
    """Attach section-figure candidates; direction and text mentions only support, never create, a link."""
    map_info = document["figures"][map_id]
    referenced_by = {reference["fig_id"] for reference in map_info.get("references", []) if reference.get("fig_id")}
    map_number = _figure_number_owner(document, map_id)
    if map_number:
        referenced_by |= {
            fig_id for fig_id, info in document["figures"].items()
            if fig_id != map_id and map_number in location_targets(info.get("caption") or "")
        }
    if page_texts is None:
        page_texts = _document_page_texts(map_info)
    alignments = geometry["alignments"]
    parsed_labels = [parse_alignment_label(item) for item in alignments]
    for alignment, parsed in zip(alignments, parsed_labels):
        alignment["label_style"] = parsed["style"] if parsed else None
        alignment.pop("text_mentions", None)
        mentions = alignment_text_mentions(page_texts, alignment, alignments)
        if mentions:
            alignment["text_mentions"] = mentions
        axis, source = _alignment_axis(alignment, parsed)
        alignment["direction_axis"] = None if axis is None else {"degrees": axis, "source": source}
    for alignment, parsed in zip(alignments, parsed_labels):
        candidates = []
        axis = (alignment.get("direction_axis") or {}).get("degrees")
        mentioned_numbers = {
            number for mention in alignment.get("text_mentions", []) for number in mention["figure_numbers"]
        } - {map_number}
        for fig_id, info in document["figures"].items():
            caption = info.get("caption") or ""
            if fig_id == map_id or not _SECTION_HINT.search(caption):
                continue
            matches = [match_alignment_label(item, caption, item_parsed)
                       for item, item_parsed in zip(alignments, parsed_labels)]
            own = matches[alignments.index(alignment)]
            best = max((item["strength"] for item in matches if item), default=0)
            if best and (own is None or own["strength"] < best):
                continue
            reasons = []
            if fig_id in referenced_by:
                reasons.append("explicit_location_reference_to_map")
            if own:
                reasons.append("matching_alignment_label")
            if not reasons:
                continue
            own_number = figure_numbers(caption[:160])[:1]
            if own_number and own_number[0] in mentioned_numbers:
                reasons.append("alignment_named_with_figure_in_text")
            target_axis = direction_axis(caption)
            difference = abs(target_axis - axis) if target_axis is not None and axis is not None else None
            compatible = difference is not None and min(difference, 180 - difference) <= 22.5
            if compatible:
                reasons.append("compatible_direction_supporting_evidence")
            candidates.append({
                "fig_id": fig_id, "caption": caption, "reasons": reasons,
                "label_match": own,
                "status": "candidate_requires_cross_section_verification",
                "direction_conflict": difference is not None and not compatible,
            })
        candidates.sort(key=lambda item: (item["label_match"] is None, item["direction_conflict"]))
        alignment["figure_candidates"] = candidates


def figure_numbers(text):
    return list(dict.fromkeys(normalize_figure_number(match.group(1)) for match in _FIGURE_REFERENCE.finditer(text)))


def location_targets(text):
    own = _FIGURE_REFERENCE.match(text.strip())
    own_number = normalize_figure_number(own.group(1)) if own else None
    targets = []
    for match in _FIGURE_REFERENCE.finditer(text):
        number = normalize_figure_number(match.group(1))
        if number == own_number:
            continue
        before = text[max(0, match.start() - 140):match.start()]
        before = re.split(r"[.!?](?:\s+(?=[A-Z])|\s*$)", before)[-1]
        after = text[match.end():match.end() + 100]
        if (_LOCATION_REFERENCE.search(before) or _LOCATION_BEFORE_END.search(before)
                or _LOCATION_AFTER.match(after)):
            targets.append(number)
    return list(dict.fromkeys(targets))


def annotation_map_hint(annotation):
    positive_text = re.sub(
        r"\b(?:not|no|without|doesn't|does not)\b[^.!?\n]*", "", annotation, flags=re.IGNORECASE,
    )
    return bool(_MAP_HINT.search(positive_text))


def caption_coverage(document, entries):
    """Counts that expose caption loss (e.g. unrecognised dash styles) before maps are selected."""
    decisions = document.get("caption_associations") or []
    content = [info for info in entries.values() if not info.get("layout_decoration")]
    numbered = [info for info in content if info["figure_numbers"]]
    return {
        "figures": len(entries),
        "content_figures": len(content),
        "numbered_captions": len(numbered),
        "numbered_fraction": round(len(numbered) / len(content), 3) if content else None,
        "pdf_captions_found": sum("figure_number" in item for item in decisions),
        "pdf_captions_associated": sum(item.get("status") == "associated" for item in decisions),
        "pdf_captions_unresolved": sum(item.get("status") == "unresolved" for item in decisions),
        "selected_maps": sum(info["selected"] for info in entries.values()),
    }


def merge_manifest(existing, fresh):
    """Replace re-discovered documents, keep all others, and carry reviewed CRS overrides forward."""
    merged = copy.deepcopy(existing)
    merged["created_at"] = fresh["created_at"]
    for doc_name, document in fresh["documents"].items():
        previous = existing.get("documents", {}).get(doc_name, {}).get("figures", {})
        for fig_id, info in document["figures"].items():
            if "verified_crs" in previous.get(fig_id, {}) and "verified_crs" not in info:
                info["verified_crs"] = copy.deepcopy(previous[fig_id]["verified_crs"])
        merged["documents"][doc_name] = document
    return merged


def document_matches(name, filters):
    return not filters or any(item.lower() in str(name).lower() for item in filters)


def discover_maps(documents):
    """Return a reviewable manifest; annotations are only low-trust hints."""
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "documents": {},
    }
    for doc_name, document in documents.items():
        figures = document["figures"]
        references = {}
        caption_texts = set()
        for fig_id, info in figures.items():
            caption = info.get("caption") or ""
            caption_texts.add(caption.strip())
            for number in location_targets(caption):
                references.setdefault(number, []).append({
                    "fig_id": fig_id, "text": caption,
                })
        for text in document.get("texts", []):
            if text.strip() in caption_texts:
                continue
            for number in location_targets(text):
                references.setdefault(number, []).append({"fig_id": None, "text": text})
        number_owners = {}
        for fig_id, info in figures.items():
            for number in figure_numbers((info.get("caption") or "")[:160])[:1]:
                number_owners.setdefault(number, []).append(fig_id)
        reference_ambiguities = [
            {"figure_number": number, "candidate_fig_ids": owners,
             "reason": "repeated_figure_number_needs_scope", "references": references[number]}
            for number, owners in number_owners.items() if len(owners) > 1 and number in references
        ]
        entries = {}
        for fig_id, info in figures.items():
            caption = info.get("caption") or ""
            numbers = figure_numbers(caption[:160])[:1]
            linked_references = [item for number in numbers if len(number_owners[number]) == 1
                                 for item in references.get(number, [])]
            non_map_caption = bool(
                not _MAP_HINT.search(caption) and re.search(
                    r"\b(?:cross[ -]?sections?|profiles?|doorsneden?|profielen?|flow\s*charts?|scatter\s*plots?|photographs?)\b",
                    caption, re.IGNORECASE,
                )
            )
            if non_map_caption:
                linked_references = []
            reasons = []
            if _MAP_HINT.search(caption):
                reasons.append("map_hint_in_caption")
            if linked_references:
                reasons.append("referenced_as_location_figure")
            if not non_map_caption and annotation_map_hint(info.get("annotation") or ""):
                reasons.append("map_hint_in_unverified_annotation")
            # add the llm as judge
            
            entries[fig_id] = {
                "selected": bool(reasons) and not info.get("layout_decoration", False),
                "selection_reasons": reasons,
                "caption": caption,
                "figure_numbers": numbers,
                "page_no_0based": info.get("page_no_0based"),
                "document_location": info.get("document_location", ""),
                "bbox": info.get("bbox"),
                "image_path": info.get("image_path"),
                "references": linked_references,
            }
            for field in ("original_caption", "caption_association", "layout_decoration", "verified_crs"):
                if field in info:
                    entries[fig_id][field] = copy.deepcopy(info[field])
        manifest["documents"][doc_name] = {"figures": entries, "caption_coverage": caption_coverage(document, entries)}
        if "caption_associations" in document:
            manifest["documents"][doc_name]["caption_associations"] = document["caption_associations"]
        if reference_ambiguities:
            manifest["documents"][doc_name]["reference_ambiguities"] = reference_ambiguities
    return manifest


def load_documents(input_path, trust_pickle=False, pdf_dir=None, documents_filter=()):
    """Load metadata JSON/NDJSON or explicitly trusted local Docling pickles."""
    input_path = pathlib.Path(input_path)
    if input_path.is_dir() or input_path.suffix.lower() == ".pkl":
        if not trust_pickle:
            raise ValueError("PKL input can execute code: pass --trust-pickle only for trusted files")
        import pickle

        if __package__:
            from .docling_extract_figures import extract_figures_from_document
        else:
            from docling_extract_figures import extract_figures_from_document

        paths = sorted(input_path.glob("*.pkl")) if input_path.is_dir() else [input_path]
        paths = [path for path in paths if document_matches(path.stem, documents_filter)]
        if not paths:
            raise ValueError("No PKL files found" + (f" matching {documents_filter}" if documents_filter else ""))
        documents = {}
        for path in paths:
            try:
                with path.open("rb") as source:
                    document = pickle.load(source)
            except (ImportError, AttributeError) as error:
                raise ValueError(
                    f"Cannot load {path.name}: incompatible Docling environment ({error}). "
                    "Use the environment that created this PKL, or export figure metadata JSON/NDJSON from it."
                ) from error
            if document.name in documents:
                raise ValueError(f"Duplicate document name: {document.name}")
            figures = extract_figures_from_document(document, {}, path, p_drice_pdfs=str(pdf_dir or path.parent))
            documents[document.name] = {
                "figures": figures[document.name],
                "texts": [getattr(text, "orig", "") or getattr(text, "text", "") for text in document.texts],
            }
        return documents
    raw = input_path.read_text(encoding="utf-8")
    if input_path.suffix.lower() in {".ndjson", ".jsonl"}:
        payload = {}
        for line in raw.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict) or payload.keys() & item.keys():
                raise ValueError("NDJSON needs unique document mappings per line")
            payload.update(item)
    else:
        payload = json.loads(raw)
    if isinstance(payload, dict) and "schema_version" in payload and isinstance(payload.get("documents"), dict):
        payload = payload["documents"]
    if not isinstance(payload, dict):
        raise ValueError("Expected an object mapping document names to figures")
    documents = {}
    for doc_name, value in payload.items():
        if not isinstance(value, dict):
            raise ValueError(f"Invalid document metadata: {doc_name}")
        document = value if "figures" in value else {"figures": value}
        if not isinstance(document["figures"], dict):
            raise ValueError(f"Expected figure mapping: {doc_name}")
        for fig_id, info in document["figures"].items():
            if not isinstance(info, dict):
                raise ValueError(f"Invalid figure metadata: {doc_name}/{fig_id}")
        if not isinstance(document.get("texts", []), list) or any(not isinstance(text, str) for text in document.get("texts", [])):
            raise ValueError(f"Expected a list of document text strings: {doc_name}")
        for info in document["figures"].values():
            for field in ("image_path", "document_location"):
                if info.get(field) and not pathlib.Path(info[field]).is_absolute():
                    info[field] = str((input_path.parent / info[field]).resolve())
        documents[doc_name] = document
    return {name: value for name, value in documents.items() if document_matches(name, documents_filter)}


def replace_with_retry(temporary, path, attempts=10, delay=0.5):
    """Atomic replace that tolerates brief locks (editors, antivirus, network shares on Windows)."""
    for attempt in range(attempts):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise PermissionError(
                    f"Could not replace {path}: it stayed locked for {attempts * delay:.0f}s. "
                    "Close it in other programs (e.g. the editor) and rerun; caches keep finished work."
                ) from None
            time.sleep(delay)


def save_json(path, payload):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False), encoding="utf-8")
    replace_with_retry(temporary, path)


def load_manifest(path):
    manifest = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION or not isinstance(manifest.get("documents"), dict):
        raise ValueError("Unsupported candidate manifest")
    for document in manifest["documents"].values():
        if not isinstance(document.get("figures"), dict):
            raise ValueError("Manifest needs a figure mapping for each document")
        for info in document["figures"].values():
            if type(info.get("selected")) is not bool:
                raise ValueError("Every manifest entry needs selected: true or false")
            for field in ("image_path", "document_location"):
                if info.get(field) and not pathlib.Path(info[field]).is_absolute():
                    info[field] = str((pathlib.Path(path).parent / info[field]).resolve())
    return manifest


def _axis_tick_anchors(vision, client, image, caption, width, height, cache_dir, refresh, max_residual_pixels,
                       can_request=True):
    """Second, narrow VLM read of edge tick labels for maps without grid intersections; cached separately."""
    prompt = vision.AXIS_TICK_PROMPT_PATH.read_text(encoding="utf-8")
    specification = json.dumps({
        "caption": caption, "identity": client.cache_identity(), "prompt": prompt,
        "schema": vision.MapAxisTicks.model_json_schema(),
    }, sort_keys=True)
    key = hashlib.sha256(image + specification.encode("utf-8")).hexdigest()
    cache_path = pathlib.Path(cache_dir) / f"axis_ticks_{key}.json"
    report = {"cache_key": key}
    try:
        if cache_path.is_file() and not refresh:
            ticks = vision.MapAxisTicks.model_validate(json.loads(cache_path.read_text(encoding="utf-8"))["ticks"])
            report["cache_hit"] = True
        elif not can_request:
            return {**report, "status": "deferred_request_limit"}
        else:
            report["requested"] = True
            ticks, metadata = client.read_axis_ticks(image, caption, width, height, prompt)
            ticks = vision.MapAxisTicks.model_validate(ticks)
            save_json(cache_path, {"cache_key": key, "ticks": ticks.model_dump(mode="json"), "response_metadata": metadata})
            report["cache_hit"] = False
        ticks.axis_ticks = [
            tick for tick in ticks.axis_ticks if 0 <= tick.pixel < (width if tick.axis == "x" else height)
        ]
        anchors, fit = vision.anchors_from_axis_ticks(ticks.axis_ticks, width, height, max_residual_pixels)
        report.update(fit)
        report["ticks"] = ticks.model_dump(mode="json")["axis_ticks"]
        report["ambiguities"] = ticks.ambiguities
        if anchors:
            report["anchors"] = anchors
    except Exception as error:
        report.update({"status": "error", "error": str(error)})
    return report


def run_extraction(manifest, output, cache_dir, client, max_requests=5, max_per_document=3,
                   dpi=200, max_residual_pixels=5.0, refresh=False, documents=()):
    """Extract selected maps; with a `documents` filter, other documents in `output` are kept as they are."""
    if __package__:
        from . import map_alignment_vlm as vision
    else:
        import map_alignment_vlm as vision

    if max_requests < 0 or max_per_document < 0 or not 72 <= dpi <= 600:
        raise ValueError("Request limits must be nonnegative; DPI must be between 72 and 600")
    if not math.isfinite(max_residual_pixels) or max_residual_pixels <= 0:
        raise ValueError("Residual tolerance must be finite and positive")
    output = pathlib.Path(output)
    cache_dir = pathlib.Path(cache_dir)
    prompt = vision.PROMPT_PATH.read_text(encoding="utf-8")
    result = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "request_count": 0, "cache_hits": 0,
        "configuration": {"azure": client.cache_identity(), "dpi": dpi,
                          "max_requests": max_requests, "max_per_document": max_per_document},
        "documents": {},
    }
    if documents and output.is_file():
        previous = json.loads(output.read_text(encoding="utf-8"))
        result["documents"] = {
            name: value for name, value in previous.get("documents", {}).items()
            if not document_matches(name, documents)
        }
    save_json(output, result)
    for doc_name, document in manifest["documents"].items():
        if not document_matches(doc_name, documents):
            continue
        entries = {}
        result["documents"][doc_name] = {"maps": entries}
        document_requests = 0
        ordered_figures = sorted(document["figures"].items(), key=lambda item: (
            not any(reference.get("fig_id") for reference in item[1].get("references", [])),
            not bool(item[1].get("references")),
        ))
        for fig_id, info in ordered_figures:
            if not info["selected"]:
                continue
            entry = {"source": copy.deepcopy(info), "status": "pending"}
            entries[fig_id] = entry
            try:
                image, width, height = vision.render_map(info, dpi=dpi)
                caption = info.get("caption") or ""
                key = vision.cache_key(image, caption, client.cache_identity(), prompt)
                cache_path = cache_dir / f"{key}.json"
                cached = None
                if cache_path.exists() and not refresh:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    if cached.get("cache_key") != key:
                        raise ValueError("Cache identity mismatch; use --refresh to replace")
                    evidence = vision.MapInterpretation.model_validate(cached["interpretation"])
                    metadata = cached["response_metadata"]
                    result["cache_hits"] += 1
                else:
                    if result["request_count"] >= max_requests or document_requests >= max_per_document:
                        entry["status"] = "deferred_request_limit"
                        continue
                    result["request_count"] += 1
                    document_requests += 1
                    entry["status"] = "request_in_progress"
                    save_json(output, result)
                    evidence, metadata = client.extract(image, caption, width, height, prompt)
                vision.validate_pixels(evidence, width, height)
                if cached is None:
                    save_json(cache_path, {"cache_key": key, "interpretation": evidence.model_dump(mode="json"),
                                           "response_metadata": metadata})
                if evidence.is_location_map and len(evidence.anchors) < 4 and hasattr(client, "read_axis_ticks"):
                    tick_report = _axis_tick_anchors(
                        vision, client, image, caption, width, height, cache_dir, refresh, max_residual_pixels,
                        can_request=result["request_count"] < max_requests and document_requests < max_per_document,
                    )
                    if tick_report.pop("requested", False):
                        result["request_count"] += 1
                        document_requests += 1
                    anchors = tick_report.pop("anchors", None)
                    if anchors:
                        evidence = evidence.model_copy(update={"anchors": anchors})
                    entry["axis_tick_georeference"] = tick_report
                derived_evidence = evidence.model_copy(deep=True)
                override = info.get("verified_crs")
                if override:
                    from pyproj import CRS

                    if not isinstance(override.get("evidence"), str) or not override["evidence"].strip():
                        raise ValueError("verified_crs requires an evidence description")
                    crs = CRS.from_epsg(override["epsg"])
                    if crs.is_projected and all(axis.unit_name in {"metre", "meter"} for axis in crs.axis_info):
                        units = "metres"
                    elif crs.is_geographic:
                        units = "degrees"
                    else:
                        raise ValueError("verified_crs must use metres or geographic degrees")
                    if evidence.crs_epsg and evidence.crs_epsg != crs.to_epsg():
                        raise ValueError("Reviewed CRS conflicts with the model's map evidence")
                    derived_evidence.crs_epsg = crs.to_epsg()
                    derived_evidence.crs_evidence = override["evidence"]
                    derived_evidence.coordinate_units = units
                geometry = vision.derive_geometry(derived_evidence, width, height, max_residual_pixels)
                link_alignment_candidates(document, fig_id, geometry)
                preview_path = output.parent / f"{output.stem}_images" / f"{hashlib.sha256((doc_name + fig_id).encode()).hexdigest()[:24]}.png"
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                preview_path.write_bytes(image)
                entry.update({
                    "status": "extracted" if cached is None else "cached",
                    "cache_key": key,
                    "image": {"path": str(preview_path), "width": width, "height": height, "origin": "TOPLEFT", "dpi": dpi},
                    "interpretation": evidence.model_dump(mode="json"),
                    "response_metadata": metadata,
                    "geometry": geometry,
                    "link_candidates": [
                        {"target_fig_id": reference["fig_id"], "evidence": reference["text"],
                         "status": "candidate", "reason": "explicit_location_reference_to_map"}
                        for reference in info.get("references", []) if reference.get("fig_id")
                    ],
                })
            except Exception as error:
                entry.update({"status": "error", "error": str(error)})
            finally:
                save_json(output, result)
        save_json(output, result)
    return result


def main(config=None):
    config = RUN_CONFIG if config is None else config
    if config.mode not in {"discover", "extract"}:
        raise ValueError("RunConfig.mode must be 'discover' or 'extract'")
    if config.mode == "extract" and not config.manifest_path:
        raise ValueError("Extraction requires a reviewed manifest_path")
    source = pathlib.Path(config.manifest_path if config.mode == "extract" else config.input_path)
    output = pathlib.Path(config.output_path) if config.output_path is not None else PROJECT_ROOT / (
        "map_alignments.json" if config.mode == "extract" else "map_candidates_repaired.json"
    )
    if source.resolve() == output.resolve():
        raise ValueError("Input and output must be different files")
    if config.mode == "extract":
        if config.max_requests < 0 or config.max_per_document < 0 or not 72 <= config.dpi <= 600:
            raise ValueError("Request limits must be nonnegative and DPI between 72 and 600")
        if config.timeout <= 0 or config.max_completion_tokens <= 0:
            raise ValueError("Timeout and completion-token limit must be positive")
        if not math.isfinite(config.timeout) or not math.isfinite(config.max_residual_pixels) or config.max_residual_pixels <= 0:
            raise ValueError("Timeout and residual tolerance must be finite and positive")
        if __package__:
            from .map_alignment_vlm import AzureMapClient
        else:
            from map_alignment_vlm import AzureMapClient

        manifest = load_manifest(source)

        client = AzureMapClient.from_environment(timeout=config.timeout, max_completion_tokens=config.max_completion_tokens)
        result = run_extraction(
            manifest, output, config.cache_dir or output.parent / "map_alignment_cache",
            client,
            max_requests=config.max_requests, max_per_document=config.max_per_document,
            dpi=config.dpi, max_residual_pixels=config.max_residual_pixels, refresh=config.refresh,
            documents=tuple(config.documents),
        )
        print(f"Azure attempts: {result['request_count']}; cache hits: {result['cache_hits']}.")
        deferred = sum(entry["status"] == "deferred_request_limit" for doc in result["documents"].values() for entry in doc["maps"].values())
        if deferred:
            print(f"{deferred} map(s) deferred by request limits; rerun to continue using the cache.")
        errors = sum(entry["status"] == "error" for doc in result["documents"].values() for entry in doc["maps"].values())
        if errors:
            print(f"{errors} extraction error(s); see output sidecar. No automatic retries.")
            return 1
        return 0
    documents = load_documents(source, trust_pickle=config.trust_pickle, pdf_dir=config.pdf_dir,
                               documents_filter=tuple(config.documents))
    if config.repair_captions:
        if __package__:
            from .figure_caption_association import repair_caption_associations
        else:
            from figure_caption_association import repair_caption_associations

        documents = repair_caption_associations(documents)
    manifest = discover_maps(documents)
    if config.documents and output.is_file():
        manifest = merge_manifest(load_manifest(output), manifest)
    save_json(output, manifest)
    for doc_name in documents:
        coverage = manifest["documents"][doc_name]["caption_coverage"]
        warning = "  <-- low caption coverage" if (coverage["numbered_fraction"] or 0) < 0.5 else ""
        print(f"{doc_name}: {coverage['numbered_captions']}/{coverage['content_figures']} figures numbered, "
              f"{coverage['pdf_captions_unresolved']} unresolved PDF captions, "
              f"{coverage['selected_maps']} map candidate(s){warning}")
    selected = sum(
        entry["selected"]
        for document in manifest["documents"].values()
        for entry in document["figures"].values()
    )
    print(f"Selected {selected} map candidate(s). Discovery only: no model calls.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())