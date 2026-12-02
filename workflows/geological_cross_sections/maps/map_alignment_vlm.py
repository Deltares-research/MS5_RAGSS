"""Validated map interpretation and approximate, grid-based georeferencing."""

import base64
import hashlib
import json
import math
import os
import pathlib
from typing import Annotated, Literal
from urllib.parse import quote, urlparse

import numpy as np
import requests
from pydantic import BaseModel, ConfigDict, Field


SCHEMA_VERSION = 2
PROMPT_PATH = pathlib.Path(__file__).resolve().parents[1] / "prompts" / "extract_map_alignments_v2.md"
LINK_PROMPT_PATH = pathlib.Path(__file__).resolve().parents[1] / "prompts" / "link_map_sections_v4.md"
LABEL_REREAD_PROMPT_PATH = pathlib.Path(__file__).resolve().parents[1] / "prompts" / "reread_cpt_labels_v1.md"
AXIS_TICK_PROMPT_PATH = pathlib.Path(__file__).resolve().parents[1] / "prompts" / "read_map_axis_ticks_v1.md"
Pixel = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Number = Annotated[float, Field(allow_inf_nan=False)]
PixelPair = Annotated[list[Pixel], Field(min_length=2, max_length=2)]
CoordinatePair = Annotated[list[Number], Field(min_length=2, max_length=2)]


class EvidenceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class GridAnchor(EvidenceModel):
    pixel: PixelPair
    coordinate: CoordinatePair
    evidence: str


class Alignment(EvidenceModel):
    label: str | None
    start_label: str | None
    end_label: str | None
    vertices: Annotated[list[PixelPair], Field(min_length=2)]
    trace_status: Literal["endpoints_only", "partial", "complete"]
    direction_text: str | None
    evidence: str
    ambiguities: list[str]


class MapInterpretation(EvidenceModel):
    is_location_map: bool
    map_frame: Annotated[list[Pixel], Field(min_length=4, max_length=4)] | None = None
    map_frame_evidence: str | None = None
    crs_epsg: Annotated[int, Field(gt=0)] | None
    crs_evidence: str | None
    coordinate_units: Literal["metres", "degrees", "unknown"]
    anchors: list[GridAnchor]
    alignments: list[Alignment]
    ambiguities: list[str]


class VisibleCPTLabel(EvidenceModel):
    text: Annotated[str, Field(min_length=1)]
    bbox: Annotated[list[Pixel], Field(min_length=4, max_length=4)]
    legibility: Literal["clear", "uncertain"]
    evidence: str
    label_kind: Literal["cpt", "borehole", "other", "unknown"] = "unknown"


class FigureRelationship(EvidenceModel):
    fig_id: str
    status: Literal["matched_alignment", "map_context_only", "unrelated", "unresolved"]
    alignment_id: str | None
    evidence: list[str]
    ambiguities: list[str]
    cpt_labels: list[VisibleCPTLabel] = Field(default_factory=list)
    cpt_reading_status: Literal["readable", "partial", "none_visible", "unreadable"] = "unreadable"
    cpt_ambiguities: list[str] = Field(default_factory=list)
    section_text: list[str] = Field(default_factory=list)


class MapSectionRelationships(EvidenceModel):
    figures: list[FigureRelationship]


class LabelReading(EvidenceModel):
    label_index: int
    text: str
    legibility: Literal["clear", "uncertain", "unreadable"]
    alternative_readings: list[str] = Field(default_factory=list)
    evidence: str


class LabelRereads(EvidenceModel):
    labels: list[LabelReading]


class AxisTick(EvidenceModel):
    axis: Literal["x", "y"]
    pixel: Pixel
    value: Number
    evidence: str


class MapAxisTicks(EvidenceModel):
    """Coordinate values printed along the map edges (no interior grid intersections needed)."""
    axis_ticks: list[AxisTick]
    ambiguities: list[str]


def anchors_from_axis_ticks(ticks, width, height, max_residual_pixels=5.0, min_span_fraction=0.25):
    """Fit easting = f(pixel x) and northing = g(pixel y) from edge ticks; return synthetic corner anchors.

    Assumes an axis-aligned (north-up, unrotated) coordinate grid, which is what edge tick labels imply.
    """
    report = {"status": "unresolved", "x_ticks": 0, "y_ticks": 0, "assumption": "axis_aligned_north_up_grid"}
    fits = {}
    for axis, size in (("x", width), ("y", height)):
        values = {}
        for tick in ticks:
            if tick.axis == axis:
                values.setdefault(round(float(tick.value), 6), []).append(float(tick.pixel))
        report[f"{axis}_ticks"] = len(values)
        if len(values) < 2:
            report["reason"] = f"Fewer than two distinct {axis}-axis tick values"
            return None, report
        coordinates = np.array(list(values), dtype=float)
        pixels = np.array([np.mean(item) for item in values.values()], dtype=float)
        if np.ptp(pixels) < min_span_fraction * size:
            report["reason"] = f"{axis}-axis ticks span too little of the image"
            return None, report
        slope, offset = np.polyfit(pixels, coordinates, 1)
        if axis == "x" and slope <= 0 or axis == "y" and slope >= 0:
            report["reason"] = f"{axis}-axis values run the wrong way (expected east-right, north-up)"
            return None, report
        residual = float(np.max(np.abs((coordinates - (slope * pixels + offset)) / slope)))
        if residual > max_residual_pixels:
            report["reason"] = f"{axis}-axis ticks are not evenly spaced (max residual {residual:.1f}px)"
            return None, report
        fits[axis] = (slope, offset, float(pixels.min()), float(pixels.max()))
        report[f"{axis}_metres_per_pixel"] = float(abs(slope))
        report[f"{axis}_max_residual_pixels"] = residual
    (sx, ox, x_min, x_max), (sy, oy, y_min, y_max) = fits["x"], fits["y"]
    if not 0.5 <= abs(sx / sy) <= 2:
        report["reason"] = "x and y scales differ strongly; the grid may be rotated or mis-read"
        return None, report
    anchors = [
        GridAnchor(pixel=[px, py], coordinate=[sx * px + ox, sy * py + oy],
                   evidence="synthesised from edge axis ticks (axis-aligned grid assumed)")
        for px in (x_min, x_max) for py in (y_min, y_max)
    ]
    report["status"] = "derived"
    return anchors, report


def normalize_label(label):
    text = (label or "").upper().translate(str.maketrans({
        "\u2032": "'", "\u2019": "'", "\u2018": "'", "\u2013": "-", "\u2014": "-",
    }))
    return "".join(character for character in text if not character.isspace() and character != "-")


def validate_pixels(interpretation, width, height):
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    if interpretation.map_frame is not None:
        left, top, right, bottom = interpretation.map_frame
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("Map frame must be an ordered bounding box inside the image")
        if not interpretation.is_location_map:
            raise ValueError("Non-map response cannot contain a map frame")
    positions = [anchor.pixel for anchor in interpretation.anchors]
    positions.extend(point for alignment in interpretation.alignments for point in alignment.vertices)
    if any(not (0 <= point[0] < width and 0 <= point[1] < height) for point in positions):
        raise ValueError("Model returned a position outside the supplied image")
    for alignment in interpretation.alignments:
        if len({tuple(point) for point in alignment.vertices}) < 2:
            raise ValueError("Alignment needs at least two distinct vertices")
    if not interpretation.is_location_map and interpretation.alignments:
        raise ValueError("Non-map response cannot contain alignments")


def derive_geometry(interpretation, width, height, max_residual_pixels=5.0):
    """Fit an affine grid transform; residuals measure consistency, not accuracy."""
    validate_pixels(interpretation, width, height)
    if not math.isfinite(max_residual_pixels) or max_residual_pixels <= 0:
        raise ValueError("Residual tolerance must be finite and positive")
    reason = None
    coefficients = None
    maximum_residual = None
    crs_matches = False
    if interpretation.crs_epsg:
        from pyproj import CRS
        from pyproj.exceptions import CRSError

        try:
            crs = CRS.from_epsg(interpretation.crs_epsg)
            crs_matches = (
                crs.is_geographic and interpretation.coordinate_units == "degrees"
                or crs.is_projected and interpretation.coordinate_units == "metres"
                and all(axis.unit_name in {"metre", "meter"} for axis in crs.axis_info)
            )
        except CRSError:
            pass
    if not interpretation.crs_epsg or not interpretation.crs_evidence:
        reason = "CRS not explicitly supported by evidence"
    elif not crs_matches:
        reason = "Unknown CRS or coordinate units inconsistent with CRS"
    elif interpretation.coordinate_units == "degrees" and any(
        not (-180 <= anchor.coordinate[0] <= 180 and -90 <= anchor.coordinate[1] <= 90)
        for anchor in interpretation.anchors
    ):
        reason = "Grid anchors outside geographic coordinate range"
    elif len(interpretation.anchors) < 4:
        reason = "At least four distributed grid intersections are required"
    else:
        pixels = np.array([anchor.pixel for anchor in interpretation.anchors], dtype=float)
        coordinates = np.array([anchor.coordinate for anchor in interpretation.anchors], dtype=float)
        design = np.column_stack((pixels[:, 0] / width, pixels[:, 1] / height, np.ones(len(pixels))))
        coefficients, _, rank, _ = np.linalg.lstsq(design, coordinates, rcond=None)
        linear = coefficients[:2, :]
        if rank < 3 or np.linalg.matrix_rank(linear) < 2 or np.linalg.cond(design) > 100 or np.linalg.cond(linear) > 1000:
            reason = "Degenerate or poorly distributed grid anchors"
        else:
            errors = (design @ coefficients - coordinates) @ np.linalg.inv(linear)
            errors *= np.array([width, height])
            maximum_residual = float(np.max(np.linalg.norm(errors, axis=1)))
            if maximum_residual > max_residual_pixels:
                reason = "Grid anchors exceed pixel residual tolerance"
        if reason:
            coefficients = None
    map_extent = {
        "pixel_bounds": interpretation.map_frame,
        "evidence": interpretation.map_frame_evidence,
        "footprint": None, "bounds": None, "geometry_status": "unresolved",
        "reason": reason if coefficients is None else "Map frame not identified",
        "review_required": True,
    }
    if interpretation.map_frame is not None and coefficients is not None:
        left, top, right, bottom = interpretation.map_frame
        corners = np.array([[left / width, top / height, 1], [right / width, top / height, 1],
                            [right / width, bottom / height, 1], [left / width, bottom / height, 1]])
        footprint = corners @ coefficients
        map_extent.update({
            "footprint": footprint.tolist(),
            "bounds": [float(footprint[:, 0].min()), float(footprint[:, 1].min()),
                       float(footprint[:, 0].max()), float(footprint[:, 1].max())],
            "geometry_status": "approximate", "reason": None,
        })
    alignments = []
    for alignment_index, alignment in enumerate(interpretation.alignments):
        entry = alignment.model_dump(mode="json")
        entry.update({
            "alignment_id": f"alignment_{alignment_index}",
            "normalized_label": normalize_label(alignment.label),
            "coordinates": None,
            "bounds": None,
            "bounds_scope": "complete_trace" if alignment.trace_status == "complete" else "observed_vertices_only",
            "geometry_status": "unresolved",
            "review_required": True,
        })
        if coefficients is not None:
            vertices = np.array([[point[0] / width, point[1] / height, 1] for point in alignment.vertices])
            coordinates = vertices @ coefficients
            entry["coordinates"] = coordinates.tolist()
            entry["bounds"] = [
                float(coordinates[:, 0].min()), float(coordinates[:, 1].min()),
                float(coordinates[:, 0].max()), float(coordinates[:, 1].max()),
            ]
            entry["geometry_status"] = "approximate"
            if interpretation.coordinate_units == "metres":
                displacement = coordinates[-1] - coordinates[0]
                entry["grid_bearing_degrees"] = float(np.degrees(np.arctan2(displacement[0], displacement[1])) % 360)
        alignments.append(entry)
    return {
        "crs_epsg": interpretation.crs_epsg,
        "crs_evidence": interpretation.crs_evidence,
        "coordinate_units": interpretation.coordinate_units,
        "map_extent": map_extent,
        "georeferencing": {
            "status": "approximate" if coefficients is not None else "unresolved",
            "reason": reason,
            "method": "affine_grid_fit",
            "max_residual_pixels": maximum_residual,
            "tolerance_pixels": max_residual_pixels,
            "accuracy_verified": False,
        },
        "alignments": alignments,
    }


def render_map(info, dpi=200, max_image_pixels=12_000_000):
    import fitz

    if info.get("image_path"):
        pixmap = fitz.Pixmap(str(info["image_path"]))
    else:
        pdf_path = info.get("document_location")
        bbox = info.get("bbox")
        page_no = info.get("page_no_0based")
        if not pdf_path or not bbox or not isinstance(page_no, int) or page_no < 0:
            raise ValueError("Map needs an image_path or PDF, bbox and zero-based page number")
        with fitz.open(pdf_path) as document:
            page = document[page_no]
            origin = str(bbox.get("coord_origin", ""))
            if origin.endswith("BOTTOMLEFT"):
                rectangle = fitz.Rect(bbox["l"], page.rect.height - bbox["t"], bbox["r"], page.rect.height - bbox["b"])
            elif origin.endswith("TOPLEFT"):
                rectangle = fitz.Rect(bbox["l"], bbox["t"], bbox["r"], bbox["b"])
            else:
                raise ValueError("Unknown bounding-box coordinate origin")
            rectangle.normalize()
            rectangle &= page.rect
            if rectangle.is_empty or rectangle.is_infinite:
                raise ValueError("Map crop does not intersect the PDF page")
            if rectangle.width * rectangle.height * (dpi / 72) ** 2 > max_image_pixels:
                raise ValueError("Map image exceeds pixel limit; reduce --dpi")
            pixmap = page.get_pixmap(clip=rectangle, dpi=dpi, alpha=False)
    if pixmap.width * pixmap.height > max_image_pixels:
        raise ValueError("Map image exceeds pixel limit")
    if pixmap.colorspace is None:
        raise ValueError("Map image has no color space")
    if pixmap.colorspace.n != 3:
        pixmap = fitz.Pixmap(fitz.csRGB, pixmap)
    return pixmap.tobytes("png"), pixmap.width, pixmap.height


class AzureMapClient:
    def __init__(self, endpoint, deployment, api_version, api_key=None, token=None, timeout=120, max_completion_tokens=4096):
        parsed = urlparse(endpoint)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path.strip("/"):
            raise ValueError("AZURE_OPENAI_ENDPOINT must be an HTTPS resource root URL")
        if not deployment or not api_version or not (api_key or token):
            raise ValueError("Azure deployment, API version and credentials are required")
        self.endpoint = endpoint.rstrip("/")
        self.deployment = deployment
        self.api_version = api_version
        self.headers = {"api-key": api_key} if api_key else {"Authorization": f"Bearer {token}"}
        self.timeout = timeout
        self.max_completion_tokens = max_completion_tokens

    @classmethod
    def from_environment(cls, env_file=None, **kwargs):
        dotenv_path = pathlib.Path(env_file) if env_file is not None else pathlib.Path(__file__).resolve().parents[3] / ".env"
        if dotenv_path.is_file():
            try:
                from dotenv import load_dotenv
            except ImportError:
                raise ValueError("Loading .env requires python-dotenv; install it with python -m pip install python-dotenv") from None
            load_dotenv(dotenv_path=dotenv_path, override=False)
        return cls(
            os.environ.get("AZURE_OPENAI_ENDPOINT", ""),
            os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME", ""),
            os.environ.get("AZURE_OPENAI_API_VERSION", ""),
            api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
            **kwargs,
        )

    def cache_identity(self):
        return {
            "endpoint": self.endpoint, "deployment": self.deployment,
            "api_version": self.api_version, "max_completion_tokens": self.max_completion_tokens,
        }

    def extract(self, image_bytes, caption, width, height, prompt):
        content = [
            {"type": "text", "text": json.dumps({"caption": caption, "width": width, "height": height})},
            self._image_content(image_bytes),
        ]
        return self._request(content, prompt, MapInterpretation, "map_interpretation")

    @staticmethod
    def _image_content(image_bytes):
        return {"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii"), "detail": "high",
        }}

    def link_sections(self, map_image, map_context, sections, prompt):
        content = [{"type": "text", "text": json.dumps({"source": "location_map", **map_context})},
                   self._image_content(map_image)]
        for section in sections:
            content.extend([
                {"type": "text", "text": json.dumps({key: value for key, value in section.items() if key != "image"})},
                self._image_content(section["image"]),
            ])
        return self._request(content, prompt, MapSectionRelationships, "map_section_relationships")

    def reread_labels(self, crops, prompt):
        content = []
        for crop in crops:
            content.extend([
                {"type": "text", "text": json.dumps({key: value for key, value in crop.items() if key != "image"})},
                self._image_content(crop["image"]),
            ])
        return self._request(content, prompt, LabelRereads, "cpt_label_rereads")

    def read_axis_ticks(self, image_bytes, caption, width, height, prompt):
        content = [
            {"type": "text", "text": json.dumps({"caption": caption, "width": width, "height": height})},
            self._image_content(image_bytes),
        ]
        return self._request(content, prompt, MapAxisTicks, "map_axis_ticks")

    def chat_text(self, system_prompt, user_text, max_completion_tokens=1500):
        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "max_completion_tokens": max_completion_tokens,
        }
        url = f"{self.endpoint}/openai/deployments/{quote(self.deployment, safe='')}/chat/completions"
        try:
            response = requests.post(url, params={"api-version": self.api_version}, headers=self.headers, json=payload, timeout=self.timeout)
        except requests.RequestException:
            raise RuntimeError("Azure connection failed; no automatic retry was made") from None
        if not response.ok:
            raise RuntimeError(f"Azure returned HTTP {response.status_code}; no automatic retry was made")
        choice = response.json()["choices"][0]
        return choice["message"].get("content") or ""

    def _request(self, content, prompt, response_type, schema_name):
        schema = response_type.model_json_schema()

        def provider_schema(node):
            if isinstance(node, dict):
                result = {key: provider_schema(value) for key, value in node.items()
                          if key not in {"minimum", "maximum", "minItems", "maxItems", "default"}}
                if result.get("type") == "object" and "properties" in result:
                    result["required"] = list(result["properties"])
                return result
            if isinstance(node, list):
                return [provider_schema(value) for value in node]
            return node

        payload = {
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": content},
            ],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": schema_name, "strict": True, "schema": provider_schema(schema),
            }},
            "max_completion_tokens": self.max_completion_tokens,
        }
        url = f"{self.endpoint}/openai/deployments/{quote(self.deployment, safe='')}/chat/completions"
        try:
            response = requests.post(url, params={"api-version": self.api_version}, headers=self.headers, json=payload, timeout=self.timeout)
        except requests.RequestException:
            raise RuntimeError("Azure connection failed; no automatic retry was made") from None
        if not response.ok:
            raise RuntimeError(f"Azure returned HTTP {response.status_code}; no automatic retry was made")
        body = response.json()
        choice = body["choices"][0]
        message = choice["message"]
        if message.get("refusal") or choice.get("finish_reason") != "stop":
            raise ValueError("Azure refused or did not complete the structured response")
        interpretation = response_type.model_validate_json(message.get("content") or "")
        return interpretation, {"model": body.get("model"), "usage": body.get("usage", {})}


def cache_key(image_bytes, caption, identity, prompt):
    specification = json.dumps({
        "caption": caption, "identity": identity, "prompt": prompt,
        "schema_version": SCHEMA_VERSION, "schema": MapInterpretation.model_json_schema(),
    }, sort_keys=True)
    return hashlib.sha256(image_bytes + specification.encode("utf-8")).hexdigest()