"""Review CPT labels and retrieve BRO data for map-linked section figures."""

import pathlib as _pl
import sys as _sys

_XS = _pl.Path(__file__).resolve().parents[1]
_sys.path.extend(str(p) for p in (_XS, *_XS.iterdir()) if p.is_dir() and p.name != "__pycache__" and str(p) not in _sys.path)
import hashlib
import io
import json
import math
import pathlib
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import quote
from xml.etree import ElementTree

import numpy as np
import requests


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]
BRO_CPT_DIGITS = 12
BRO_CPT_OBJECTS_URL = "https://publiek.broservices.nl/sr/cpt/v1/objects"
BRO_CPT_SEARCH_URL = "https://publiek.broservices.nl/sr/cpt/v1/characteristics/searches"
BRO_BHRG_OBJECTS_URL = "https://publiek.broservices.nl/sr/bhrg/v3/objects"
BRO_BHRG_SEARCH_URL = "https://publiek.broservices.nl/sr/bhrg/v3/characteristics/searches"
BRO_BHRGT_OBJECTS_URL = "https://publiek.broservices.nl/sr/bhrgt/v2/objects"
_NITG_CODE = re.compile(r"\s*B\s?(\d{2})\s?([A-H])\s?(\d{4})\s*", re.IGNORECASE)
_BHR_LABEL = re.compile(r"\s*BHR[\s-]*(\d{1,12})\s*", re.IGNORECASE)


@dataclass
class RunConfig:
    """Edit these paths and limits, then run this script."""

    map_results_path: pathlib.Path = PROJECT_ROOT / "map_alignments.json"
    manifest_path: pathlib.Path = PROJECT_ROOT / "map_candidates_repaired.json"
    output_path: pathlib.Path = PROJECT_ROOT / "linked_section_cpt_review.json"
    cache_dir: pathlib.Path = PROJECT_ROOT / "linked_section_cpt_cache"
    cpt_data_dir: pathlib.Path = PROJECT_ROOT / "cpts"
    section_preview_dir: pathlib.Path = PROJECT_ROOT / "linked_section_cpt_images"
    section_dpi: int = 250
    max_section_pixels: int = 12_000_000
    timeout: float = 120
    max_completion_tokens: int = 8192
    assumed_crs_epsg: int = 28992
    label_crop_padding: float = 0.6
    label_min_text_height_px: int = 48
    max_alignment_offset_m: float = 150.0
    map_area_buffer_m: float = 250.0
    max_id_edit_distance: int = 1
    max_area_suggestions: int = 5
    # Boreholes: NITG codes (B54B0085) are matched against BRO BHR-G objects near the alignments.
    borehole_data_dir: pathlib.Path = PROJECT_ROOT / "boreholes"
    borehole_candidate_buffer_m: float = 500.0
    max_borehole_fetches: int = 400
    # Partial map traces are extended by this length when testing which alignment a section fits.
    partial_trace_extension_m: float = 2000.0
    refresh: bool = False


RUN_CONFIG = RunConfig()


def save_json(path, payload):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False),
        encoding="utf-8",
    )
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise PermissionError(
                    f"Could not replace {path}: it stayed locked for 5s. "
                    "Close it in other programs (e.g. the editor) and rerun; caches keep finished work."
                ) from None
            time.sleep(0.5)


_MODEL_SECTION = re.compile(r"\b(?:REGIS\w*|GeoTOP|DGM|model(?:led|ed)?|modelschematisatie)\b", re.IGNORECASE)


def section_priority(source, fig_id, geometry):
    """Sort key: model sections last, then strongest map-label match, then explicit map reference."""
    candidates = [
        candidate
        for alignment in geometry.get("alignments", [])
        for candidate in alignment.get("figure_candidates", [])
        if candidate.get("fig_id") == fig_id
    ]
    strength = max(((candidate.get("label_match") or {}).get("strength", 0) for candidate in candidates), default=0)
    referenced = any("explicit_location_reference_to_map" in candidate.get("reasons", []) for candidate in candidates)
    conflict = all(candidate.get("direction_conflict") for candidate in candidates) if candidates else False
    is_model = bool(_MODEL_SECTION.search(((source or {}).get("caption") or "")[:200]))
    return (is_model, -strength, not referenced, conflict)


def collect_linked_sections(map_results, manifest):
    """Collect unique section candidates and their supporting map alignments."""
    tasks = []
    for document_name, result_document in map_results.get("documents", {}).items():
        manifest_document = manifest.get("documents", {}).get(document_name)
        if manifest_document is None:
            continue
        figures = manifest_document.get("figures", {})
        for map_id, map_entry in result_document.get("maps", {}).items():
            linked = {}
            geometry = map_entry.get("geometry") or {}
            for alignment in geometry.get("alignments", []):
                for candidate in alignment.get("figure_candidates", []):
                    fig_id = candidate.get("fig_id")
                    if not fig_id:
                        continue
                    linked.setdefault(fig_id, []).append({
                        "alignment_id": alignment.get("alignment_id"),
                        "alignment_label": (
                            alignment.get("label")
                            or f"{alignment.get('start_label') or '?'}–{alignment.get('end_label') or '?'}"
                        ),
                        "status": candidate.get("status"),
                        "evidence": candidate.get("reasons", []),
                    })
            sections = [
                {"fig_id": fig_id, "source": figures.get(fig_id), "alignment_candidates": candidates,
                 "priority": section_priority(figures.get(fig_id), fig_id, geometry)}
                for fig_id, candidates in linked.items()
            ]
            # The image budget is spent in this order: geological sections named on the map come first,
            # model-derived sections (REGIS/GeoTOP) last.
            sections.sort(key=lambda item: item["priority"])
            if sections:
                tasks.append({
                    "document": document_name,
                    "map_id": map_id,
                    "map_entry": map_entry,
                    "map_source": figures.get(map_id),
                    "sections": sections,
                })
    return tasks


def _top_left_bbox(info, page_height):
    bbox = info.get("bbox")
    if not isinstance(bbox, dict):
        raise ValueError("Figure source has no PDF bounding box")
    left, top, right, bottom = (float(bbox[key]) for key in ("l", "t", "r", "b"))
    if str(bbox.get("coord_origin", "")).endswith("BOTTOMLEFT"):
        return left, page_height - top, right, page_height - bottom
    if str(bbox.get("coord_origin", "")).endswith("TOPLEFT"):
        return left, top, right, bottom
    raise ValueError("Unknown bounding-box coordinate origin")


def extract_page_text_context(info, max_blocks=8, max_distance_points=250):
    """Collect nearby PDF text blocks, preserving their source bboxes."""
    import fitz

    pdf_path = pathlib.Path(info.get("document_location", ""))
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Source PDF not found: {pdf_path}")
    page_no = info.get("page_no_0based")
    if not isinstance(page_no, int) or page_no < 0:
        raise ValueError("Figure needs a zero-based PDF page number")
    with fitz.open(pdf_path) as document:
        if page_no >= len(document):
            raise ValueError(f"Page {page_no} is outside the source PDF")
        page = document[page_no]
        left, top, right, bottom = _top_left_bbox(info, page.rect.height)
        candidates = []
        for block in page.get_text("blocks"):
            if len(block) < 5 or not isinstance(block[4], str) or not block[4].strip():
                continue
            x0, y0, x1, y1 = (float(value) for value in block[:4])
            dx = max(left - x1, 0, x0 - right)
            dy = max(top - y1, 0, y0 - bottom)
            distance = math.hypot(dx, dy)
            if distance <= max_distance_points:
                candidates.append({
                    "text": block[4].strip(),
                    "bbox_pdf_top_left": [x0, y0, x1, y1],
                    "distance_to_figure_points": round(distance, 1),
                })
        candidates.sort(key=lambda item: item["distance_to_figure_points"])
        return candidates[:max_blocks]


def prepare_section_image(image_bytes):
    """Rotate portrait-orientation section crops clockwise for legible review."""
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as source:
        image = source.convert("RGB")
    source_width, source_height = image.size
    rotation = 90 if source_height > source_width * 1.2 else 0
    if rotation:
        image = image.rotate(270, expand=True)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue(), {
        "source_width": source_width,
        "source_height": source_height,
        "width": image.width,
        "height": image.height,
        "rotation_clockwise_degrees": rotation,
    }


def restore_label_bbox(label_bbox, image_info):
    """Convert a label bbox from the rotated preview back to the source crop."""
    left, top, right, bottom = (float(value) for value in label_bbox)
    if image_info["rotation_clockwise_degrees"] == 0:
        return [left, top, right, bottom]
    source_height = image_info["source_height"]
    restored = [top, source_height - right, bottom, source_height - left]
    source_width = image_info["source_width"]
    if not (
        0 <= restored[0] <= restored[2] <= source_width
        and 0 <= restored[1] <= restored[3] <= source_height
    ):
        raise ValueError("Model returned a CPT label bbox outside the supplied figure")
    return restored


def crop_label_image(image, bbox, padding=0.6, min_text_height=48):
    """Crop an enlarged label region and show it in both reading orientations."""
    from PIL import Image

    left, top, right, bottom = (float(value) for value in bbox)
    vertical = (bottom - top) > (right - left)
    margin = max(6.0, padding * min(right - left, bottom - top))
    box = (
        max(0, int(math.floor(left - margin))),
        max(0, int(math.floor(top - margin))),
        min(image.width, int(math.ceil(right + margin))),
        min(image.height, int(math.ceil(bottom + margin))),
    )
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("CPT label bbox does not intersect the section image")
    crop = image.crop(box)
    first = crop.rotate(90, expand=True) if vertical else crop
    second = first.rotate(180)
    text_height = min(right - left, bottom - top)
    scale = max(1, math.ceil(min_text_height / max(text_height, 1)))
    first = first.resize((first.width * scale, first.height * scale), Image.LANCZOS)
    second = second.resize(first.size, Image.LANCZOS)
    gap = max(8, scale * 2)
    sheet = Image.new("RGB", (first.width, first.height * 2 + gap), (128, 128, 128))
    sheet.paste(first, (0, 0))
    sheet.paste(second, (0, first.height + gap))
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG")
    return buffer.getvalue(), {"crop_box": list(box), "scale": scale, "text_vertical": vertical}


def bro_id_candidates(label):
    """Return exact and zero-padded CPT IDs without changing or dropping digits."""
    match = re.fullmatch(
        rf"\s*CPT[\s-]*(\d{{1,{BRO_CPT_DIGITS}}})\s*",
        label or "",
        flags=re.IGNORECASE,
    )
    if not match:
        return []
    digits = match.group(1)
    exact = f"CPT{digits}"
    candidates = [exact]
    if len(digits) < BRO_CPT_DIGITS:
        padded = f"CPT{digits.zfill(BRO_CPT_DIGITS)}"
        if padded not in candidates:
            candidates.append(padded)
    return candidates


def id_edit_distance(first, second):
    """Digit edit distance counting substitutions, insertions/deletions and swaps."""
    a = first[3:] if first.upper().startswith("CPT") else first
    b = second[3:] if second.upper().startswith("CPT") else second
    a, b = a.lstrip("0") or "0", b.lstrip("0") or "0"
    rows = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        rows[i][0] = i
    for j in range(len(b) + 1):
        rows[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            rows[i][j] = min(rows[i - 1][j] + 1, rows[i][j - 1] + 1, rows[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                rows[i][j] = min(rows[i][j], rows[i - 2][j - 2] + 1)
    return rows[-1][-1]


def _jsonable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items() if key != "plot_settings"}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        return _jsonable(value.item())
    raise TypeError(f"Cannot serialize BRO result value of type {type(value).__name__}")


def _record_is_usable(record):
    coordinates = record.get("coordinates")
    if not isinstance(coordinates, (list, tuple)) or len(coordinates) < 2:
        return False
    if any(value is None for value in coordinates[:2]):
        return False
    for field in ("depth", "tip", "qt"):
        value = record.get(field)
        if value is not None and (not isinstance(value, (list, tuple)) or len(value) > 0):
            return True
    return False


class BroCptObjectClient:
    """Read exact BRO CPT objects; spatial discovery uses the existing reader."""

    def __init__(self, output_dir, timeout=30, get=requests.get):
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.get = get

    def lookup(self, bro_id):
        if not re.fullmatch(r"CPT\d{1,12}", bro_id):
            raise ValueError(f"Invalid BRO CPT identifier: {bro_id}")
        json_path = self.output_dir / f"{bro_id}.json"
        if json_path.is_file():
            record = json.loads(json_path.read_text(encoding="utf-8"))
            return {
                "status": "found" if _record_is_usable(record) else "found_unusable",
                "bro_id": bro_id,
                "record_path": str(json_path),
                "cache_hit": True,
            }

        xml_path = self.output_dir / f"{bro_id}.xml"
        if xml_path.is_file():
            record = self._parse_xml_record(xml_path, bro_id)
            save_json(json_path, record)
            return {
                "status": "found" if _record_is_usable(record) else "found_unusable",
                "bro_id": bro_id,
                "record_path": str(json_path),
                "cache_hit": True,
            }

        response = self.get(f"{BRO_CPT_OBJECTS_URL}/{quote(bro_id, safe='')}", timeout=self.timeout)
        # BRO answers 400 (not 404) for malformed or unknown IDs such as unpadded 'CPT44624'.
        if response.status_code in {400, 404}:
            return {"status": "not_found", "bro_id": bro_id, "cache_hit": False}
        response.raise_for_status()
        xml_path.write_bytes(response.content)
        record = self._parse_xml_record(xml_path, bro_id)
        save_json(json_path, record)
        return {
            "status": "found" if _record_is_usable(record) else "found_unusable",
            "bro_id": bro_id,
            "record_path": str(json_path),
            "cache_hit": False,
        }

    @staticmethod
    def _parse_xml_record(xml_path, bro_id):
        try:
            root = ElementTree.parse(xml_path).getroot()
        except ElementTree.ParseError as error:
            raise ValueError(f"BRO returned invalid XML for {bro_id}") from error
        returned_id = next(
            (node.text for node in root.iter() if node.tag.rsplit("}", 1)[-1] == "broId"),
            None,
        )
        if returned_id and returned_id.upper() != bro_id:
            raise ValueError(f"BRO returned {returned_id} when {bro_id} was requested")

        from geodatareader.BroReader.read_BRO import BroXmlCpt

        cpt = BroXmlCpt()
        cpt.read(xml_path)
        record = _jsonable(dict(cpt))
        return record


def resolve_bro_label(label, client):
    candidates = bro_id_candidates(label)
    if not candidates:
        return {"status": "not_a_bro_cpt_label", "lookup_candidates": []}
    attempts = []
    for candidate in candidates:
        result = client(candidate) if callable(client) else client.lookup(candidate)
        attempts.append({"bro_id": candidate, **result})
        if result["status"] in {"found", "found_unusable"}:
            return {
                "status": result["status"],
                "bro_id": candidate,
                "lookup_candidates": candidates,
                "attempts": attempts,
                "record_path": result.get("record_path"),
                **({"coordinates": result["coordinates"]} if "coordinates" in result else {}),
            }
        if result["status"] != "not_found":
            raise ValueError(f"Unexpected BRO lookup status: {result['status']}")
    return {"status": "not_found", "lookup_candidates": candidates, "attempts": attempts}


def nitg_code(label):
    """Normalise an old DINO/NITG borehole code such as 'B54B0085' or 'B 54B 0085'."""
    match = _NITG_CODE.fullmatch(label or "")
    return None if not match else f"B{match.group(1)}{match.group(2).upper()}{match.group(3)}"


def bhr_id_candidates(label):
    match = _BHR_LABEL.fullmatch(label or "")
    if not match:
        return []
    digits = match.group(1)
    return list(dict.fromkeys([f"BHR{digits}", f"BHR{digits.zfill(BRO_CPT_DIGITS)}"]))


def classify_label(text, vlm_kind="unknown"):
    """The identifier pattern wins; the VLM kind is used only for unrecognised labels."""
    if bro_id_candidates(text):
        return "cpt"
    if nitg_code(text) or bhr_id_candidates(text):
        return "borehole"
    return vlm_kind if vlm_kind in {"cpt", "borehole", "other"} else "unknown"


def text_edit_distance(first, second):
    rows = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        previous, rows[0] = rows[0], i
        for j, b in enumerate(second, 1):
            previous, rows[j] = rows[j], min(rows[j] + 1, rows[j - 1] + 1, previous + (a != b))
    return rows[-1]


def _wgs_to_rd(lat, lon):
    from pyproj import Transformer

    x, y = Transformer.from_crs(4258, 28992, always_xy=True).transform(lon, lat)
    return [round(x, 2), round(y, 2)]


def _local(node):
    return node.tag.rsplit("}", 1)[-1]


class BroBoreholeClient:
    """Read BRO borehole objects (BHR-G v3, then BHR-GT v2) and search BHR-G by map area."""

    def __init__(self, output_dir, timeout=30, get=requests.get, post=requests.post):
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.get = get
        self.post = post

    def lookup(self, bro_id):
        if not re.fullmatch(r"BHR\d{1,12}", bro_id):
            raise ValueError(f"Invalid BRO borehole identifier: {bro_id}")
        json_path = self.output_dir / f"{bro_id}.json"
        if json_path.is_file():
            record = json.loads(json_path.read_text(encoding="utf-8"))
            return self._result(bro_id, record, json_path, True)
        for url in (BRO_BHRG_OBJECTS_URL, BRO_BHRGT_OBJECTS_URL):
            response = self.get(f"{url}/{quote(bro_id, safe='')}", timeout=self.timeout)
            if response.status_code in {400, 404}:
                continue
            response.raise_for_status()
            record = self.parse_xml(response.content, bro_id)
            if record is None:
                continue
            record["source_url"] = url
            (self.output_dir / f"{bro_id}.xml").write_bytes(response.content)
            save_json(json_path, record)
            return self._result(bro_id, record, json_path, False)
        return {"status": "not_found", "bro_id": bro_id, "cache_hit": False}

    @staticmethod
    def _result(bro_id, record, json_path, cache_hit):
        return {
            "status": "found" if record.get("coordinates") else "found_unusable",
            "bro_id": bro_id,
            "nitg_code": record.get("nitg_code"),
            "coordinates": record.get("coordinates"),
            "record_path": str(json_path),
            "cache_hit": cache_hit,
        }

    @staticmethod
    def parse_xml(content, bro_id):
        try:
            root = ElementTree.fromstring(content)
        except ElementTree.ParseError as error:
            raise ValueError(f"BRO returned invalid XML for {bro_id}") from error
        returned_id = next((node.text for node in root.iter() if _local(node) == "broId"), None)
        if not returned_id:
            return None
        if returned_id.upper() != bro_id:
            raise ValueError(f"BRO returned {returned_id} when {bro_id} was requested")
        record = {
            "bro_id": bro_id,
            "nitg_code": next((node.text for node in root.iter() if _local(node) == "NITGCode"), None),
            "coordinates": None,
        }
        for container in root.iter():
            if _local(container) not in {"deliveredLocation", "standardizedLocation"}:
                continue
            for node in container.iter():
                srs = node.get("srsName")
                if not srs:
                    continue
                position = next((item.text for item in node.iter() if _local(item) == "pos" and item.text), None)
                if not position:
                    continue
                values = [float(value) for value in position.split()[:2]]
                if srs.endswith("28992"):
                    record["coordinates"] = values
                    record["coordinate_source"] = "deliveredLocation_EPSG28992"
                elif srs.endswith(("4258", "4326")) and record["coordinates"] is None:
                    record["coordinates"] = _wgs_to_rd(*values)
                    record["coordinate_source"] = "standardizedLocation_EPSG4258"
                break
            if record.get("coordinate_source", "").endswith("28992"):
                break
        depth = next((node.text for node in root.iter() if _local(node) == "finalDepthBoring"), None)
        if depth:
            record["final_depth_m"] = float(depth)
        return record

    def search_area(self, bounds, cache_path):
        """List BHR-G objects in an RD bbox; cached because it is shared by every label of a map."""
        cache_path = pathlib.Path(cache_path)
        if cache_path.is_file():
            return json.loads(cache_path.read_text(encoding="utf-8"))
        from pyproj import Transformer

        min_x, min_y, max_x, max_y = bounds
        transformer = Transformer.from_crs(28992, 4258, always_xy=True)
        lon_min, lat_min = transformer.transform(min_x, min_y)
        lon_max, lat_max = transformer.transform(max_x, max_y)
        body = {
            "registrationPeriod": {
                "beginDate": "2000-01-01",
                "endDate": datetime.now(timezone.utc).date().isoformat(),
            },
            "area": {"boundingBox": {
                "lowerCorner": {"lat": lat_min, "lon": lon_min},
                "upperCorner": {"lat": lat_max, "lon": lon_max},
            }},
        }
        response = self.post(BRO_BHRG_SEARCH_URL, json=body, headers={"accept": "application/xml"},
                             timeout=self.timeout)
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
        candidates = []
        for node in root.iter():
            if _local(node) != "BHR_G_C":
                continue
            bro_id = next((item.text for item in node.iter() if _local(item) == "broId"), None)
            position = next((item.text for item in node.iter() if _local(item) == "pos" and item.text), None)
            if bro_id and position:
                lat, lon = (float(value) for value in position.split()[:2])
                candidates.append({"bro_id": bro_id, "coordinates": _wgs_to_rd(lat, lon)})
        save_json(cache_path, candidates)
        return candidates


def build_nitg_index(borehole_client, spatial_reference, config, cache_tag):
    """Fetch BHR-G objects near the map alignments and index them by their NITG code."""
    buffer = config.borehole_candidate_buffer_m
    lines = list(spatial_reference["lines"].values())
    points = np.vstack(lines) if lines else np.asarray(
        [spatial_reference["bounds"][:2], spatial_reference["bounds"][2:]], dtype=float,
    )
    bounds = [
        float(points[:, 0].min() - buffer), float(points[:, 1].min() - buffer),
        float(points[:, 0].max() + buffer), float(points[:, 1].max() + buffer),
    ]
    search = borehole_client.search_area(
        bounds, pathlib.Path(config.borehole_data_dir) / f"bhrg_search_{cache_tag}.json",
    )
    near = []
    for candidate in search:
        distance = min((distance_to_polyline(candidate["coordinates"], line) for line in lines), default=0.0)
        if distance <= buffer:
            near.append((distance, candidate))
    near.sort(key=lambda item: item[0])
    by_nitg, records, errors = {}, [], 0
    for _, candidate in near[:config.max_borehole_fetches]:
        try:
            result = borehole_client.lookup(candidate["bro_id"])
        except Exception:
            errors += 1
            continue
        if result.get("nitg_code"):
            records.append(result)
            by_nitg.setdefault(result["nitg_code"].upper(), result)
    return {
        "by_nitg": by_nitg,
        "records": records,
        "summary": {
            "status": "built",
            "search_bounds_assumed_crs": bounds,
            "area_candidates": len(search),
            "within_buffer": len(near),
            "fetched": min(len(near), config.max_borehole_fetches),
            "with_nitg_code": len(records),
            "fetch_errors": errors,
            "truncated": len(near) > config.max_borehole_fetches,
        },
    }


def resolve_borehole_label(label, borehole_client, nitg_index, max_edit_distance=1):
    """Resolve 'BHR…' IDs directly and NITG codes through the map-area index."""
    candidates = bhr_id_candidates(label)
    if candidates:
        attempts = []
        for candidate in candidates:
            result = borehole_client.lookup(candidate)
            attempts.append(result)
            if result["status"] in {"found", "found_unusable"}:
                return {**result, "lookup_candidates": candidates, "attempts": attempts}
        return {"status": "not_found", "lookup_candidates": candidates, "attempts": attempts}
    code = nitg_code(label)
    if not code:
        return {"status": "not_a_bro_borehole_label", "lookup_candidates": []}
    index = nitg_index()
    if index is None:
        return {"status": "no_search_area", "nitg_code": code, "lookup_candidates": [code]}
    match = index["by_nitg"].get(code)
    if match:
        return {**match, "status": "found", "matched_nitg_code": code, "lookup_candidates": [code],
                "method": "bhrg_area_search_nitg_match"}
    suggestions = sorted(
        (
            {"bro_id": item["bro_id"], "nitg_code": item["nitg_code"], "coordinates": item.get("coordinates"),
             "edit_distance": text_edit_distance(code, item["nitg_code"].upper())}
            for item in index["records"]
        ),
        key=lambda item: item["edit_distance"],
    )
    return {
        "status": "not_found",
        "nitg_code": code,
        "lookup_candidates": [code],
        "nitg_suggestions": [item for item in suggestions if item["edit_distance"] <= max_edit_distance][:5],
    }


def derive_map_area_bounds(map_entry, assumed_crs_epsg=28992, max_residual_pixels=5):
    """Fit an affine grid transform and return an assumed-CRS map-frame bbox."""
    interpretation = map_entry.get("interpretation") or {}
    image = map_entry.get("image") or {}
    anchors = interpretation.get("anchors") or []
    frame = interpretation.get("map_frame")
    width, height = image.get("width"), image.get("height")
    if not frame or len(anchors) < 4 or not width or not height:
        raise ValueError("Map frame, four grid anchors, and image dimensions are required")
    if interpretation.get("crs_epsg") not in (None, assumed_crs_epsg):
        raise ValueError("Map CRS conflicts with the configured spatial-search assumption")
    pixels = np.asarray([item["pixel"] for item in anchors], dtype=float)
    coordinates = np.asarray([item["coordinate"] for item in anchors], dtype=float)
    design = np.column_stack((pixels[:, 0] / width, pixels[:, 1] / height, np.ones(len(pixels))))
    coefficients, _, rank, _ = np.linalg.lstsq(design, coordinates, rcond=None)
    linear = coefficients[:2, :]
    if rank < 3 or np.linalg.matrix_rank(linear) < 2 or np.linalg.cond(design) > 100 or np.linalg.cond(linear) > 1000:
        raise ValueError("Map grid anchors are degenerate or poorly distributed")
    errors = (design @ coefficients - coordinates) @ np.linalg.inv(linear)
    errors *= np.asarray([width, height])
    residual_pixels = float(np.max(np.linalg.norm(errors, axis=1)))
    if residual_pixels > max_residual_pixels:
        raise ValueError(f"Grid anchors exceed residual tolerance ({residual_pixels:.2f}px)")

    left, top, right, bottom = (float(value) for value in frame)
    corner_pixels = np.asarray([
        [left, top], [right, top], [right, bottom], [left, bottom],
    ])
    corner_design = np.column_stack((
        corner_pixels[:, 0] / width,
        corner_pixels[:, 1] / height,
        np.ones(4),
    ))
    footprint = corner_design @ coefficients
    bounds = [
        float(footprint[:, 0].min()), float(footprint[:, 1].min()),
        float(footprint[:, 0].max()), float(footprint[:, 1].max()),
    ]
    if not (
        0 <= bounds[0] < bounds[2] <= 300_000
        and 300_000 <= bounds[1] < bounds[3] <= 650_000
    ):
        raise ValueError(f"Assumed EPSG:{assumed_crs_epsg} bounds are outside plausible Dutch RD ranges")
    return {
        "crs_epsg_assumed": assumed_crs_epsg,
        "bounds": bounds,
        "footprint": footprint.tolist(),
        "fit_residual_pixels": residual_pixels,
        "pixel_transform": {
            "coefficients": coefficients.tolist(),
            "image_width": float(width),
            "image_height": float(height),
        },
    }


def alignment_lines(map_entry, extent):
    """Project alignment pixel vertices into the assumed CRS with the grid fit."""
    transform = extent["pixel_transform"]
    coefficients = np.asarray(transform["coefficients"], dtype=float)
    lines = {}
    for alignment in (map_entry.get("geometry") or {}).get("alignments", []):
        vertices = np.asarray(alignment.get("vertices") or [], dtype=float)
        if vertices.ndim != 2 or len(vertices) < 2:
            continue
        design = np.column_stack((
            vertices[:, 0] / transform["image_width"],
            vertices[:, 1] / transform["image_height"],
            np.ones(len(vertices)),
        ))
        lines[alignment["alignment_id"]] = design @ coefficients
    return lines


def distance_to_polyline(point, line):
    point = np.asarray(point[:2], dtype=float)
    best = math.inf
    for start, end in zip(line[:-1], line[1:]):
        segment = end - start
        length = float(segment @ segment)
        fraction = 0.0 if length == 0 else float(np.clip((point - start) @ segment / length, 0, 1))
        best = min(best, float(np.linalg.norm(point - (start + fraction * segment))))
    return best


def check_cpt_location(coordinates, spatial_reference, alignment_id, config):
    """Compare a CPT location with the map area and its section alignment."""
    if spatial_reference is None:
        return {"status": "unchecked", "reason": "Map spatial reference unavailable"}
    if not isinstance(coordinates, (list, tuple)) or len(coordinates) < 2 or None in coordinates[:2]:
        return {"status": "unchecked", "reason": "CPT record has no coordinates"}
    x, y = float(coordinates[0]), float(coordinates[1])
    min_x, min_y, max_x, max_y = spatial_reference["bounds"]
    buffer = config.map_area_buffer_m
    inside = min_x - buffer <= x <= max_x + buffer and min_y - buffer <= y <= max_y + buffer
    lines = spatial_reference["lines"]
    if alignment_id in lines:
        offset = distance_to_polyline((x, y), lines[alignment_id])
    else:
        offset = min((distance_to_polyline((x, y), line) for line in lines.values()), default=None)
    result = {
        "inside_buffered_map_area": inside,
        "distance_to_alignment_m": None if offset is None else round(offset, 1),
        "alignment_id": alignment_id if alignment_id in lines else None,
        "crs_epsg_assumed": spatial_reference["crs_epsg_assumed"],
    }
    if not inside:
        result["status"] = "outside_map_area"
    elif offset is not None and offset > config.max_alignment_offset_m:
        result["status"] = "far_from_alignment"
    else:
        result["status"] = "consistent"
    return result


def _extend_line(line, length):
    line = np.asarray(line, dtype=float)
    start_direction = line[0] - line[1]
    end_direction = line[-1] - line[-2]
    start_norm, end_norm = np.linalg.norm(start_direction), np.linalg.norm(end_direction)
    head = line[0] + start_direction / start_norm * length if start_norm else line[0]
    tail = line[-1] + end_direction / end_norm * length if end_norm else line[-1]
    return np.vstack([head, line, tail])


def alignment_fit(points, spatial_reference, assigned_id, trace_status, config, min_points=2):
    """Which alignment do a section's resolved points follow? Flags likely alignment swaps."""
    if spatial_reference is None or not spatial_reference.get("lines"):
        return {"status": "unchecked", "reason": "Map spatial reference unavailable"}
    if len(points) < min_points:
        return {"status": "insufficient_points", "point_count": len(points), "assigned_alignment_id": assigned_id}
    per_alignment = {}
    for alignment_id, line in spatial_reference["lines"].items():
        distances = [distance_to_polyline(point, line) for point in points]
        entry = {"median_distance_m": round(float(np.median(distances)), 1)}
        if trace_status.get(alignment_id) == "partial":
            extended = _extend_line(line, config.partial_trace_extension_m)
            extended_distances = [distance_to_polyline(point, extended) for point in points]
            entry["median_distance_m"] = round(float(np.median(extended_distances)), 1)
            entry["beyond_partial_trace"] = sum(
                extended + 1 < original for extended, original in zip(extended_distances, distances)
            )
        per_alignment[alignment_id] = entry
    best = min(per_alignment, key=lambda key: per_alignment[key]["median_distance_m"])
    result = {
        "point_count": len(points),
        "assigned_alignment_id": assigned_id,
        "best_fit_alignment": best,
        "alignments": per_alignment,
        "crs_epsg_assumed": spatial_reference["crs_epsg_assumed"],
    }
    if assigned_id not in per_alignment:
        result["status"] = "no_assigned_alignment"
        return result
    assigned = per_alignment[assigned_id]["median_distance_m"]
    best_distance = per_alignment[best]["median_distance_m"]
    swapped = best != assigned_id and assigned > config.max_alignment_offset_m and best_distance < 0.5 * assigned
    if swapped:
        result["status"] = "swap_suspected"
    elif best_distance > config.max_alignment_offset_m:
        # Points are real but follow no traced line: projected from afar, or the alignment trace is off.
        result["status"] = "far_from_all_alignments"
    else:
        result["status"] = "consistent"
    return result


def search_map_area_cpts(bounds, output_dir, timeout=60, post=requests.post):
    """List BRO CPT IDs and locations inside the map bbox (assumed EPSG:28992)."""
    from pyproj import Transformer

    min_x, min_y, max_x, max_y = bounds
    transformer = Transformer.from_crs(28992, 4326, always_xy=True)
    lon_min, lat_min = transformer.transform(min_x, min_y)
    lon_max, lat_max = transformer.transform(max_x, max_y)
    body = {
        "registrationPeriod": {
            "beginDate": "2000-01-01",
            "endDate": datetime.now(timezone.utc).date().isoformat(),
        },
        "area": {"boundingBox": {
            "lowerCorner": {"lat": lat_min, "lon": lon_min},
            "upperCorner": {"lat": lat_max, "lon": lon_max},
        }},
    }
    response = post(BRO_CPT_SEARCH_URL, json=body, headers={"accept": "application/xml"}, timeout=timeout)
    response.raise_for_status()
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "characteristics_search.xml").write_bytes(response.content)
    root = ElementTree.fromstring(response.content)
    records = []
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1] != "CPT_C":
            continue
        bro_id = next((item.text for item in node.iter() if item.tag.rsplit("}", 1)[-1] == "broId"), None)
        positions = [item.text for item in node.iter() if item.tag.rsplit("}", 1)[-1] == "pos" and item.text]
        coordinates = None
        for position in positions:
            values = [float(value) for value in position.split()]
            if len(values) >= 2 and values[0] > 1000:
                coordinates = values[:2]
        if bro_id:
            records.append({"bro_id": bro_id, "coordinates": coordinates})
    return {
        "status": "candidates_found" if records else "no_records",
        "method": "bro_characteristics_search_map_frame_bbox",
        "bbox_wgs84": [lon_min, lat_min, lon_max, lat_max],
        "candidate_count": len(records),
        "candidates": records,
    }


def suggest_area_ids(readings, area_candidates, excluded_ids, spatial_reference, alignment_id, config):
    """Rank map-area CPT IDs that differ from a reading by a few digits."""
    suggestions = []
    for candidate in area_candidates:
        bro_id = candidate.get("bro_id")
        if not bro_id or bro_id in excluded_ids:
            continue
        distances = [(id_edit_distance(text, bro_id), text) for text in readings if bro_id_candidates(text)]
        if not distances:
            continue
        edit_distance, reading = min(distances)
        if edit_distance > config.max_id_edit_distance:
            continue
        location = check_cpt_location(candidate.get("coordinates"), spatial_reference, alignment_id, config)
        suggestions.append({
            "bro_id": bro_id,
            "coordinates": candidate.get("coordinates"),
            "edit_distance": edit_distance,
            "compared_reading": reading,
            "location_check": location,
        })
    suggestions.sort(key=lambda item: (
        item["edit_distance"],
        item["location_check"].get("distance_to_alignment_m") or math.inf,
    ))
    return suggestions[: config.max_area_suggestions]


def _restore_relationship_bboxes(relationship, image_info):
    for label in relationship.cpt_labels:
        label.bbox = restore_label_bbox(label.bbox, image_info)


def save_label_overlay(image_path, labels, output_path):
    from PIL import Image, ImageDraw

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    drawing = ImageDraw.Draw(image)
    for label in labels:
        left, top, right, bottom = label.bbox
        color = "lime" if label.legibility == "clear" else "orange"
        drawing.rectangle((left, top, right, bottom), outline=color, width=3)
        text_bounds = drawing.textbbox((0, 0), label.text, stroke_width=1)
        text_width = text_bounds[2] - text_bounds[0]
        text_height = text_bounds[3] - text_bounds[1]
        text_left = min(max(0, left), max(0, image.width - text_width))
        text_top = max(0, top - text_height - 2)
        drawing.text((text_left, text_top), label.text, fill=color, stroke_width=1, stroke_fill="black")
    image.save(output_path)
    return str(output_path)


def validate_review_config(config):
    if config.assumed_crs_epsg != 28992:
        raise ValueError("This pilot currently supports only the agreed EPSG:28992 assumption")
    if (
        not 72 <= config.section_dpi <= 600
        or config.max_section_pixels < 1
        or config.timeout <= 0
        or config.max_completion_tokens <= 0
        or config.label_crop_padding < 0
        or config.label_min_text_height_px < 1
        or config.max_alignment_offset_m <= 0
        or config.map_area_buffer_m < 0
        or config.max_id_edit_distance < 0
        or config.max_area_suggestions < 1
        or config.borehole_candidate_buffer_m < 0
        or config.max_borehole_fetches < 0
        or config.partial_trace_extension_m < 0
    ):
        raise ValueError("DPI, timeout, token, crop, or location-check settings are invalid")


def build_review_context(config, client=None, bro_lookup=None, area_search=None, borehole_client=None):
    """Shared clients, prompts and caches for reviewing sections of several maps."""
    validate_review_config(config)
    if __package__:
        from . import map_alignment_vlm as vision
        from .section_map_linking import evidence_cache_key
    else:
        import map_alignment_vlm as vision
        from section_map_linking import evidence_cache_key

    if client is None:
        client = vision.AzureMapClient.from_environment(
            timeout=config.timeout,
            max_completion_tokens=config.max_completion_tokens,
        )
    if bro_lookup is None:
        bro_lookup = BroCptObjectClient(config.cpt_data_dir, timeout=config.timeout).lookup
    lookup_cache = {}

    def cached_bro_lookup(bro_id):
        if bro_id not in lookup_cache:
            lookup_cache[bro_id] = bro_lookup(bro_id)
        return lookup_cache[bro_id]

    return {
        "config": config,
        "vision": vision,
        "evidence_cache_key": evidence_cache_key,
        "client": client,
        "bro_lookup": cached_bro_lookup,
        "borehole_client": (
            BroBoreholeClient(config.borehole_data_dir, timeout=config.timeout)
            if borehole_client is None else borehole_client
        ),
        "area_search": search_map_area_cpts if area_search is None else area_search,
        "prompt": vision.LINK_PROMPT_PATH.read_text(encoding="utf-8"),
        "label_prompt": vision.LABEL_REREAD_PROMPT_PATH.read_text(encoding="utf-8"),
    }


def _alignment_context(alignment, max_mentions=6):
    """Alignment evidence for the VLM: geometry outputs and earlier review results are left out."""
    context = {
        key: value for key, value in alignment.items()
        if key not in {"figure_candidates", "coordinates", "bounds", "sections",
                       "coordinates_assumed_crs", "text_mentions"}
    }
    mentions = alignment.get("text_mentions") or []
    if mentions:
        context["text_mentions"] = [
            {key: item[key] for key in ("page_no_0based", "line", "figure_numbers", "is_toc")}
            for item in mentions[:max_mentions]
        ]
    return context


def review_map_sections(task, context):
    """Review all sections linked to one map; returns the map-level report."""
    config = context["config"]
    vision = context["vision"]
    evidence_cache_key = context["evidence_cache_key"]
    client = context["client"]
    cached_bro_lookup = context["bro_lookup"]
    area_search = context["area_search"]
    prompt = context["prompt"]
    label_prompt = context["label_prompt"]
    map_report = {
        "document": task["document"],
        "map_id": task["map_id"],
        "sections": {},
        "status": "pending",
    }
    section_images = []
    section_payloads = []
    source_images = {}
    section_pixel_count = 0
    for section in task["sections"]:
        fig_id = section["fig_id"]
        record = {
            "status": "pending",
            "alignment_candidates": section["alignment_candidates"],
            "source": section["source"],
            "nearby_pdf_text": [],
            "cpt_labels": [],
            "borehole_labels": [],
            "section_text": [],
        }
        map_report["sections"][fig_id] = record
        if section["source"] is None:
            record.update({"status": "missing_manifest_figure", "error": "Candidate figure metadata missing"})
            continue
        try:
            image_bytes, source_width, source_height = vision.render_map(
                section["source"], dpi=config.section_dpi,
                max_image_pixels=config.max_section_pixels,
            )
            if section_pixel_count + source_width * source_height > config.max_section_pixels:
                record["status"] = "deferred_image_limit"
                continue
            source_images[fig_id] = image_bytes
            image_bytes, image_info = prepare_section_image(image_bytes)
            section_pixel_count += source_width * source_height
            record["source_image"] = image_info
            record["image_preview_path"] = str(
                config.section_preview_dir
                / hashlib.sha256((task["document"] + fig_id).encode()).hexdigest()[:24]
                / "section.png"
            )
            pathlib.Path(record["image_preview_path"]).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(record["image_preview_path"]).write_bytes(image_bytes)
            try:
                record["nearby_pdf_text"] = extract_page_text_context(section["source"])
            except Exception as error:
                record["nearby_pdf_text_error"] = str(error)
            section_payload = {
                "fig_id": fig_id,
                "caption": section["source"].get("caption") or "",
                "page_no_0based": section["source"].get("page_no_0based"),
                "width": image_info["width"],
                "height": image_info["height"],
                "source_width": source_width,
                "source_height": source_height,
                "image_rotation_clockwise_degrees": image_info["rotation_clockwise_degrees"],
                "alignment_candidates": section["alignment_candidates"],
                "nearby_pdf_text": record["nearby_pdf_text"],
                "image": image_bytes,
            }
            section_images.append(image_bytes)
            section_payloads.append(section_payload)
            record["status"] = "image_prepared"
        except Exception as error:
            record.update({"status": "figure_preparation_error", "error": str(error)})

    if not section_payloads:
        map_report["status"] = "no_sections_prepared"
        return map_report

    map_image_path = pathlib.Path((task["map_entry"].get("image") or {}).get("path", ""))
    if map_image_path.is_file():
        map_image = map_image_path.read_bytes()
    elif task["map_source"] is not None:
        try:
            map_image, _, _ = vision.render_map(task["map_source"], dpi=config.section_dpi)
        except Exception as error:
            map_report["status"] = "map_image_error"
            map_report["error"] = str(error)
            return map_report
    else:
        map_report["status"] = "map_image_missing"
        map_report["error"] = "Map preview and source figure metadata are unavailable"
        return map_report

    geometry = task["map_entry"].get("geometry") or {}
    map_context = {
        "document": task["document"],
        "map_id": task["map_id"],
        "caption": (task["map_entry"].get("source") or {}).get("caption", ""),
        "alignments": [_alignment_context(alignment) for alignment in geometry.get("alignments", [])],
        "section_candidates": [
            {
                "fig_id": item["fig_id"],
                "alignment_candidates": item["alignment_candidates"],
            }
            for item in section_payloads
        ],
    }
    cache_identity = {
        "map_context": map_context,
        "sections": [{key: value for key, value in item.items() if key != "image"} for item in section_payloads],
        "client": client.cache_identity() if hasattr(client, "cache_identity") else "injected-test-client",
        "prompt": prompt,
        "schema": vision.MapSectionRelationships.model_json_schema(),
    }
    cache_key = evidence_cache_key(
        "linked_section_cpt_review_v1",
        [map_image] + section_images,
        cache_identity,
    )
    cache_path = pathlib.Path(config.cache_dir) / f"relationships_{cache_key}.json"
    try:
        if cache_path.is_file() and not config.refresh:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("cache_key") != cache_key:
                raise ValueError("Section relationship cache identity mismatch")
            relationships = vision.MapSectionRelationships.model_validate(cached["relationships"])
            response_metadata = cached.get("response_metadata")
            map_report["cache_hit"] = True
        else:
            relationships, response_metadata = client.link_sections(
                map_image, map_context, section_payloads, prompt,
            )
            relationships = vision.MapSectionRelationships.model_validate(relationships)
            save_json(cache_path, {
                "cache_key": cache_key,
                "relationships": relationships.model_dump(mode="json"),
                "response_metadata": response_metadata,
            })
            map_report["cache_hit"] = False
        requested_ids = {item["fig_id"] for item in section_payloads}
        returned_ids = [item.fig_id for item in relationships.figures]
        if len(returned_ids) != len(set(returned_ids)):
            raise ValueError("VLM returned duplicate section figure IDs")
        ignored = sorted(set(returned_ids) - requested_ids)
        if ignored:
            # Answers for figures whose image was not sent (e.g. deferred by the image budget) are unreliable.
            map_report["ignored_unrequested_figures"] = ignored
            relationships.figures = [item for item in relationships.figures if item.fig_id in requested_ids]
        relationship_by_id = {item.fig_id: item for item in relationships.figures}
        map_report.update({
            "status": "relationships_extracted",
            "cache_key": cache_key,
            "response_metadata": response_metadata,
        })
    except Exception as error:
        map_report.update({"status": "relationship_request_error", "error": str(error)})
        return map_report

    spatial_reference = None
    try:
        extent = derive_map_area_bounds(task["map_entry"], config.assumed_crs_epsg)
        spatial_reference = {**extent, "lines": alignment_lines(task["map_entry"], extent)}
        map_report["spatial_reference"] = {
            "status": "derived",
            "crs_epsg_assumed": extent["crs_epsg_assumed"],
            "crs_is_verified": False,
            "bounds": extent["bounds"],
            "fit_residual_pixels": extent["fit_residual_pixels"],
            "alignment_coordinates": {
                key: value.tolist() for key, value in spatial_reference["lines"].items()
            },
        }
    except Exception as error:
        map_report["spatial_reference"] = {"status": "error", "error": str(error)}

    needs_area_fallback = False
    accepted_ids = {}
    borehole_client = context.get("borehole_client")
    nitg_state = {}

    def nitg_index():
        if spatial_reference is None or borehole_client is None:
            return None
        if "index" not in nitg_state:
            try:
                nitg_state["index"] = build_nitg_index(
                    borehole_client, spatial_reference, config,
                    hashlib.sha256((task["document"] + task["map_id"]).encode()).hexdigest()[:16],
                )
            except Exception as error:
                nitg_state["index"] = None
                map_report["borehole_index"] = {"status": "error", "error": str(error)}
                raise
            map_report["borehole_index"] = nitg_state["index"]["summary"]
        if nitg_state["index"] is None:
            raise ValueError(map_report["borehole_index"]["error"])
        return nitg_state["index"]

    def borehole_resolver(text):
        if borehole_client is None:
            return {"status": "request_error", "error": "No borehole client configured", "lookup_candidates": []}
        return resolve_borehole_label(text, borehole_client, nitg_index, config.max_id_edit_distance)

    for section_payload in section_payloads:
        fig_id = section_payload["fig_id"]
        record = map_report["sections"][fig_id]
        relationship = relationship_by_id.get(fig_id)
        if relationship is None:
            record.update({
                "status": "relationship_not_returned",
                "error": "The structured response did not include this requested section",
            })
            continue
        overlay_path = pathlib.Path(record["image_preview_path"]).with_name("section_labeled.png")
        record["label_overlay_path"] = save_label_overlay(
            record["image_preview_path"], relationship.cpt_labels, overlay_path,
        )
        _restore_relationship_bboxes(relationship, record["source_image"])
        record["relationship"] = relationship.model_dump(mode="json")
        record["cpt_labels"] = []
        record["section_text"] = relationship.section_text
        record["status"] = relationship.status
        rereads, record["label_reread"] = _reread_section_labels(
            client, vision, relationship.cpt_labels, source_images[fig_id],
            pathlib.Path(record["image_preview_path"]).parent / "labels",
            label_prompt, config, evidence_cache_key,
        )
        section_accepted = accepted_ids.setdefault(fig_id, set())
        for index, label in enumerate(relationship.cpt_labels):
            observation = label.model_dump(mode="json")
            reread = rereads.get(index)
            readings_text = [label.text] + ([] if reread is None else [reread.text, *reread.alternative_readings])
            kinds = {classify_label(text) for text in readings_text if text}
            kind = "borehole" if "borehole" in kinds and "cpt" not in kinds else classify_label(
                label.text, label.label_kind,
            )
            observation["label_kind_resolved"] = kind
            observation["label_index"] = index
            if kind == "borehole":
                lookup = _resolve_label_readings(
                    label, reread, None, spatial_reference, relationship.alignment_id, config,
                    resolver=borehole_resolver,
                )
                record["borehole_labels"].append({
                    "observation": observation,
                    "zoom_reread": None if reread is None else reread.model_dump(mode="json"),
                    "bro_lookup": lookup,
                })
                continue
            lookup = _resolve_label_readings(
                label, reread, cached_bro_lookup, spatial_reference,
                relationship.alignment_id, config,
            )
            if lookup["status"] == "found":
                section_accepted.add(lookup["bro_id"])
            else:
                needs_area_fallback = True
            record["cpt_labels"].append({
                "observation": observation,
                "zoom_reread": None if reread is None else reread.model_dump(mode="json"),
                "bro_lookup": lookup,
            })

    if needs_area_fallback:
        if spatial_reference is None:
            map_report["spatial_fallback"] = {
                "status": "error",
                "error": "Map spatial reference unavailable: "
                         + map_report["spatial_reference"].get("error", ""),
                "relationship_to_section": "not_established",
            }
        else:
            try:
                pathlib.Path(config.cpt_data_dir).mkdir(parents=True, exist_ok=True)
                area = area_search(
                    spatial_reference["bounds"],
                    pathlib.Path(config.cpt_data_dir) / (
                        "spatial_" + hashlib.sha256(
                            (task["document"] + task["map_id"]).encode()
                        ).hexdigest()[:16]
                    ),
                )
                map_report["spatial_fallback"] = {
                    "crs_epsg_assumed": spatial_reference["crs_epsg_assumed"],
                    "bounds": spatial_reference["bounds"],
                    **area,
                    "relationship_to_section": "spatial_candidates_only_review_required",
                }
                _apply_area_suggestions(
                    map_report, area.get("candidates") or [], accepted_ids,
                    spatial_reference, cached_bro_lookup, config,
                )
            except Exception as error:
                map_report["spatial_fallback"] = {
                    "status": "error",
                    "error": str(error),
                    "relationship_to_section": "not_established",
                }
    else:
        map_report["spatial_fallback"] = {
            "status": "not_needed",
            "reason": "All CPT labels resolved to BRO records consistent with the map area",
        }
    _attach_alignment_fit(map_report, spatial_reference, geometry, config)
    return map_report


def _section_points(record):
    """Coordinates of every label that resolved to a BRO record, location-consistent or not."""
    points = {}
    for item in record.get("cpt_labels", []) + record.get("borehole_labels", []):
        lookup = item["bro_lookup"]
        for attempt in lookup.get("reading_attempts", []):
            if attempt.get("status") == "found" and attempt.get("bro_id") not in points:
                coordinates = _record_coordinates(attempt)
                if coordinates is not None:
                    points[attempt["bro_id"]] = coordinates[:2]
                break
    return points


def _attach_alignment_fit(map_report, spatial_reference, geometry, config):
    trace_status = {item.get("alignment_id"): item.get("trace_status") for item in geometry.get("alignments", [])}
    for record in map_report["sections"].values():
        relationship = record.get("relationship")
        if relationship is None:
            continue
        points = _section_points(record)
        record["alignment_fit"] = {
            **alignment_fit(list(points.values()), spatial_reference, relationship.get("alignment_id"),
                            trace_status, config),
            "bro_ids": sorted(points),
        }


def run_review(config=None, client=None, bro_lookup=None, area_search=None):
    config = RUN_CONFIG if config is None else config
    validate_review_config(config)
    if not config.map_results_path.is_file() or not config.manifest_path.is_file():
        raise FileNotFoundError("Map results and candidate manifest must both exist")

    map_results = json.loads(config.map_results_path.read_text(encoding="utf-8"))
    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    tasks = collect_linked_sections(map_results, manifest)
    if not tasks:
        raise ValueError("No section figures are linked to the map alignment results")

    context = build_review_context(config, client, bro_lookup, area_search)
    output = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "map_results_path": str(config.map_results_path),
            "manifest_path": str(config.manifest_path),
            "assumed_crs_epsg": config.assumed_crs_epsg,
            "crs_is_verified": False,
            "section_dpi": config.section_dpi,
        },
        "maps": [],
    }
    for task in tasks:
        output["maps"].append(review_map_sections(task, context))
        save_json(config.output_path, output)
    return output


def _record_coordinates(lookup):
    if lookup.get("coordinates") is not None:
        return lookup["coordinates"]
    record_path = lookup.get("record_path")
    if record_path and pathlib.Path(record_path).is_file():
        return json.loads(pathlib.Path(record_path).read_text(encoding="utf-8")).get("coordinates")
    return None


def _reread_section_labels(client, vision, labels, source_bytes, crop_dir, prompt, config, cache_key_function):
    """Ask the VLM to re-read each label from an enlarged, two-orientation crop."""
    from PIL import Image

    if not labels:
        return {}, {"status": "no_labels"}
    if not hasattr(client, "reread_labels"):
        return {}, {"status": "not_available", "reason": "Client does not support label re-reading"}
    try:
        with Image.open(io.BytesIO(source_bytes)) as source:
            image = source.convert("RGB")
        crop_dir.mkdir(parents=True, exist_ok=True)
        crops = []
        for index, label in enumerate(labels):
            crop_bytes, crop_info = crop_label_image(
                image, label.bbox, config.label_crop_padding, config.label_min_text_height_px,
            )
            crop_path = crop_dir / f"label_{index:02d}.png"
            crop_path.write_bytes(crop_bytes)
            crops.append({"label_index": index, **crop_info, "crop_path": str(crop_path), "image": crop_bytes})
        identity = {
            "client": client.cache_identity() if hasattr(client, "cache_identity") else "injected-test-client",
            "prompt": prompt,
            "schema": vision.LabelRereads.model_json_schema(),
            "crops": [{key: value for key, value in crop.items() if key not in {"image", "crop_path"}} for crop in crops],
        }
        cache_key = cache_key_function("linked_section_label_reread_v1", [crop["image"] for crop in crops], identity)
        cache_path = pathlib.Path(config.cache_dir) / f"labels_{cache_key}.json"
        if cache_path.is_file() and not config.refresh:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            result = vision.LabelRereads.model_validate(cached["rereads"])
            metadata, cache_hit = cached.get("response_metadata"), True
        else:
            payload = [{key: value for key, value in crop.items() if key != "crop_path"} for crop in crops]
            result, metadata = client.reread_labels(payload, prompt)
            result = vision.LabelRereads.model_validate(result)
            save_json(cache_path, {
                "cache_key": cache_key,
                "rereads": result.model_dump(mode="json"),
                "response_metadata": metadata,
            })
            cache_hit = False
        indices = [item.label_index for item in result.labels]
        if len(indices) != len(set(indices)) or not set(indices) <= set(range(len(labels))):
            raise ValueError("VLM returned duplicate or unknown label indices")
        return {item.label_index: item for item in result.labels}, {
            "status": "completed",
            "cache_hit": cache_hit,
            "response_metadata": metadata,
            "crops": [{key: value for key, value in crop.items() if key != "image"} for crop in crops],
        }
    except Exception as error:
        return {}, {"status": "error", "error": str(error)}


def _resolve_label_readings(label, reread, bro_lookup, spatial_reference, alignment_id, config, resolver=None):
    """Try zoomed, first-pass and alternative readings; accept a location-consistent match."""
    if resolver is None:
        def resolver(text):
            return resolve_bro_label(text, bro_lookup)
    readings = []

    def add(source, text):
        text = (text or "").strip()
        if text and "?" not in text and text not in [item[1] for item in readings]:
            readings.append((source, text))

    if reread is not None and reread.legibility != "unreadable":
        add("zoom_reread", reread.text)
    add("first_pass", label.text)
    if reread is not None:
        for alternative in reread.alternative_readings:
            add("zoom_alternative", alternative)

    attempts = []
    accepted = None
    for source, text in readings:
        try:
            lookup = resolver(text)
        except Exception as error:
            lookup = {"status": "request_error", "error": str(error), "lookup_candidates": []}
        attempt = {"reading": text, "reading_source": source, **lookup}
        if lookup["status"] == "found":
            attempt["location_check"] = check_cpt_location(
                _record_coordinates(lookup), spatial_reference, alignment_id, config,
            )
            if attempt["location_check"]["status"] in {"consistent", "unchecked"}:
                accepted = attempt
        attempts.append(attempt)
        if accepted is not None:
            break

    zoom_text = None if reread is None or reread.legibility == "unreadable" else reread.text.strip()
    readings_agree = zoom_text is None or zoom_text == label.text.strip()
    uncertain = label.legibility != "clear" or (reread is not None and reread.legibility != "clear")
    result = {
        "readings_agree": readings_agree,
        "reading_attempts": attempts,
    }
    if accepted is not None:
        result.update({
            "status": "found",
            "bro_id": accepted["bro_id"],
            "record_path": accepted.get("record_path"),
            "accepted_reading": accepted["reading"],
            "reading_source": accepted["reading_source"],
            "location_check": accepted["location_check"],
            **({"nitg_code": accepted["nitg_code"]} if accepted.get("nitg_code") else {}),
            "review_required": (
                uncertain or not readings_agree or accepted["location_check"]["status"] == "unchecked"
            ),
        })
    elif any(item["status"] == "found" for item in attempts):
        result.update({"status": "found_location_inconsistent", "review_required": True})
    elif any(item["status"] == "found_unusable" for item in attempts):
        result.update({"status": "found_unusable", "review_required": True})
    elif not readings:
        result.update({"status": "uncertain_label", "review_required": True})
    elif all(item["status"].startswith("not_a_bro_") for item in attempts):
        result.update({"status": attempts[0]["status"], "review_required": True})
    elif any(item["status"] == "request_error" for item in attempts):
        result.update({"status": "request_error", "review_required": True})
    elif any(item["status"] == "no_search_area" for item in attempts):
        result.update({"status": "no_search_area", "review_required": True})
    else:
        result.update({"status": "not_found", "review_required": True})
        suggestions = [entry for item in attempts for entry in item.get("nitg_suggestions", [])]
        if suggestions:
            result["nitg_suggestions"] = list({entry["bro_id"]: entry for entry in suggestions}.values())
    return result


def _apply_area_suggestions(map_report, area_candidates, accepted_ids, spatial_reference, bro_lookup, config):
    """Attach near-matching map-area IDs to unresolved labels as review candidates."""
    for fig_id, record in map_report["sections"].items():
        alignment_id = (record.get("relationship") or {}).get("alignment_id")
        excluded = set(accepted_ids.get(fig_id, set()))
        for item in record.get("cpt_labels", []):
            lookup = item["bro_lookup"]
            if lookup["status"] == "found":
                continue
            readings = [attempt["reading"] for attempt in lookup.get("reading_attempts", [])]
            suggestions = suggest_area_ids(
                readings, area_candidates, excluded, spatial_reference, alignment_id, config,
            )
            lookup["area_suggestions"] = suggestions
            best = next(
                (entry for entry in suggestions if entry["location_check"]["status"] == "consistent"),
                None,
            )
            if best is None:
                continue
            excluded.add(best["bro_id"])
            try:
                record_lookup = bro_lookup(best["bro_id"])
            except Exception as error:
                record_lookup = {"status": "request_error", "error": str(error)}
            lookup.update({
                "status": "suggested_from_map_area",
                "suggested_bro_id": best["bro_id"],
                "suggestion_edit_distance": best["edit_distance"],
                "suggestion_location_check": best["location_check"],
                "suggestion_record_status": record_lookup.get("status"),
                "suggestion_record_path": record_lookup.get("record_path"),
                "review_required": True,
            })


def main():
    report = run_review()
    sections = sum(len(item["sections"]) for item in report["maps"])
    statuses = {}
    for item in report["maps"]:
        for section in item["sections"].values():
            for label in section.get("cpt_labels", []):
                status = label["bro_lookup"].get("status")
                statuses[status] = statuses.get(status, 0) + 1
    print(f"Sections reviewed: {sections}; CPT label outcomes: {statuses}.")
    for item in report["maps"]:
        for fig_id, section in item["sections"].items():
            for label in section.get("cpt_labels", []):
                lookup = label["bro_lookup"]
                if lookup.get("review_required"):
                    print(
                        f"  review {fig_id}: printed {label['observation']['text']!r} -> "
                        f"{lookup.get('status')} {lookup.get('bro_id') or lookup.get('suggested_bro_id') or ''}"
                    )
    print(f"Review report: {RUN_CONFIG.output_path}")
    failed = any(
        map_item["status"] in {
            "no_sections_prepared", "map_image_missing", "map_image_error",
            "relationship_request_error",
        }
        or map_item.get("spatial_fallback", {}).get("status") == "error"
        or any(
            section["status"] in {
                "missing_manifest_figure", "figure_preparation_error",
                "relationship_not_returned",
            }
            or any(label["bro_lookup"].get("status") == "request_error"
                   for label in section.get("cpt_labels", []))
            for section in map_item["sections"].values()
        )
        for map_item in report["maps"]
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
