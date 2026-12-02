"""Run map-alignment extraction, then linked-section CPT review, into one JSON.

Stage 1 extracts alignments from selected maps in the reviewed manifest
(see extract_map_alignments.py). Stage 2 reviews every cross-section figure
linked to an extracted alignment: section relationship, CPT labels with a zoomed
re-read, BRO lookups, location checks and map-area suggestions (see
test_linked_section_figures.py). Section results are nested under the alignment
they match in map_alignments.json. Both stages reuse their VLM caches.
"""

import pathlib as _pl
import sys as _sys

_XS = _pl.Path(__file__).resolve().parents[1]
_sys.path.extend(str(p) for p in (_XS, *_XS.iterdir()) if p.is_dir() and p.name != "__pycache__" and str(p) not in _sys.path)
import copy
import dataclasses
import pathlib
from dataclasses import dataclass

if __package__:
    from . import extract_map_alignments as alignments
    from . import map_alignment_vlm as vision
    from . import test_linked_section_figures as sections
else:
    import extract_map_alignments as alignments
    import map_alignment_vlm as vision
    import test_linked_section_figures as sections


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]


@dataclass
class RunConfig:
    """Edit these settings, then run this script without command-line arguments."""

    manifest_path: pathlib.Path = PROJECT_ROOT / "map_candidates_repaired.json"
    output_path: pathlib.Path = PROJECT_ROOT / "map_alignments.json"
    map_cache_dir: pathlib.Path = PROJECT_ROOT / "map_alignment_cache"
    section_cache_dir: pathlib.Path = PROJECT_ROOT / "linked_section_cpt_cache"
    section_image_dir: pathlib.Path = PROJECT_ROOT / "linked_section_cpt_images"
    cpt_data_dir: pathlib.Path = PROJECT_ROOT / "cpts"
    # Map-alignment extraction
    max_requests: int = 200
    max_per_document: int = 200
    map_dpi: int = 200
    max_residual_pixels: float = 5.0
    map_max_completion_tokens: int = 4096
    # Linked-section CPT review
    section_dpi: int = 250
    max_section_pixels: int = 12_000_000
    section_max_completion_tokens: int = 8192
    assumed_crs_epsg: int = 28992
    label_crop_padding: float = 0.6
    label_min_text_height_px: int = 48
    max_alignment_offset_m: float = 150.0
    map_area_buffer_m: float = 250.0
    max_id_edit_distance: int = 1
    max_area_suggestions: int = 5
    borehole_data_dir: pathlib.Path = PROJECT_ROOT / "boreholes"
    borehole_candidate_buffer_m: float = 500.0
    max_borehole_fetches: int = 400
    partial_trace_extension_m: float = 2000.0
    # Shared
    timeout: float = 120
    refresh: bool = False
    # Case-insensitive document-name substrings, e.g. ("Terneuzen", "Sloehaven"). Empty = all documents.
    # Other documents already in output_path are kept unchanged.
    documents: tuple[str, ...] = ()


RUN_CONFIG = RunConfig()

_SECTION_RECORD_RENAMES = {"cpt_labels": "cpts", "borehole_labels": "boreholes"}


def section_review_config(config):
    """Translate pipeline settings into the section-review RunConfig."""
    return dataclasses.replace(
        sections.RunConfig(),
        manifest_path=config.manifest_path,
        map_results_path=config.output_path,
        cache_dir=config.section_cache_dir,
        cpt_data_dir=config.cpt_data_dir,
        section_preview_dir=config.section_image_dir,
        section_dpi=config.section_dpi,
        max_section_pixels=config.max_section_pixels,
        timeout=config.timeout,
        max_completion_tokens=config.section_max_completion_tokens,
        assumed_crs_epsg=config.assumed_crs_epsg,
        label_crop_padding=config.label_crop_padding,
        label_min_text_height_px=config.label_min_text_height_px,
        max_alignment_offset_m=config.max_alignment_offset_m,
        map_area_buffer_m=config.map_area_buffer_m,
        max_id_edit_distance=config.max_id_edit_distance,
        max_area_suggestions=config.max_area_suggestions,
        borehole_data_dir=config.borehole_data_dir,
        borehole_candidate_buffer_m=config.borehole_candidate_buffer_m,
        max_borehole_fetches=config.max_borehole_fetches,
        partial_trace_extension_m=config.partial_trace_extension_m,
        refresh=config.refresh,
    )


def merge_section_review(map_entry, map_report):
    """Nest reviewed sections and CPTs under the alignment each section matches."""
    map_report = copy.deepcopy(map_report)
    spatial_reference = map_report.get("spatial_reference") or {}
    alignment_coordinates = spatial_reference.pop("alignment_coordinates", {}) or {}
    map_entry["section_review"] = {
        key: map_report[key]
        for key in ("status", "error", "cache_key", "cache_hit", "response_metadata")
        if key in map_report
    }
    map_entry["spatial_reference"] = {**spatial_reference, "crs_is_verified": False} if spatial_reference else {}
    map_entry["spatial_fallback"] = map_report.get("spatial_fallback", {"status": "not_run"})
    if "borehole_index" in map_report:
        map_entry["borehole_index"] = map_report["borehole_index"]

    by_id = {}
    for alignment in (map_entry.get("geometry") or {}).get("alignments", []):
        alignment["sections"] = {}
        alignment_id = alignment.get("alignment_id")
        if alignment_id in alignment_coordinates:
            alignment["coordinates_assumed_crs"] = alignment_coordinates[alignment_id]
        by_id[alignment_id] = alignment

    unassigned = {}
    for fig_id, record in map_report.get("sections", {}).items():
        record = {_SECTION_RECORD_RENAMES.get(key, key): value for key, value in record.items()}
        relationship = record.get("relationship") or {}
        alignment_id = relationship.get("alignment_id")
        if relationship.get("status") == "matched_alignment" and alignment_id in by_id:
            if record.get("cpts") or record.get("boreholes"):
                by_id[alignment_id]["sections"][fig_id] = record
                continue
            # Only sections with investigation points are linked (model sections such as REGIS/GeoTOP have none).
            record["unassigned_reason"] = (
                f"Matched {alignment_id!r} but shows no CPT/borehole labels (e.g. a model section)"
            )
            unassigned[fig_id] = record
        else:
            if relationship.get("status") == "matched_alignment":
                record["unassigned_reason"] = f"VLM named unknown alignment {alignment_id!r}"
            unassigned[fig_id] = record
    map_entry["unassigned_sections"] = unassigned
    return map_entry


def run_pipeline(config=None, map_client=None, section_client=None, bro_lookup=None, area_search=None,
                 borehole_client=None):
    config = RUN_CONFIG if config is None else config
    manifest_path = pathlib.Path(config.manifest_path)
    output_path = pathlib.Path(config.output_path)
    if manifest_path.resolve() == output_path.resolve():
        raise ValueError("Manifest and output must be different files")
    if config.timeout <= 0 or config.map_max_completion_tokens <= 0:
        raise ValueError("Timeout and completion-token limits must be positive")
    review_config = section_review_config(config)
    sections.validate_review_config(review_config)

    manifest = alignments.load_manifest(manifest_path)
    if map_client is None:
        map_client = vision.AzureMapClient.from_environment(
            timeout=config.timeout, max_completion_tokens=config.map_max_completion_tokens,
        )
    result = alignments.run_extraction(
        manifest, output_path, config.map_cache_dir, map_client,
        max_requests=config.max_requests, max_per_document=config.max_per_document,
        dpi=config.map_dpi, max_residual_pixels=config.max_residual_pixels, refresh=config.refresh,
        documents=tuple(config.documents),
    )

    selected = {name for name in result["documents"] if alignments.document_matches(name, config.documents)}
    tasks = [task for task in sections.collect_linked_sections(result, manifest) if task["document"] in selected]
    linked_maps = {(task["document"], task["map_id"]) for task in tasks}
    for document_name, document in result["documents"].items():
        if document_name not in selected:
            continue
        for map_id, map_entry in document["maps"].items():
            if (document_name, map_id) not in linked_maps:
                map_entry["section_review"] = {
                    "status": "no_linked_sections" if map_entry.get("geometry") else "map_not_extracted",
                }
    result["section_review_configuration"] = {
        "assumed_crs_epsg": config.assumed_crs_epsg,
        "crs_is_verified": False,
        "section_dpi": config.section_dpi,
        "max_alignment_offset_m": config.max_alignment_offset_m,
        "map_area_buffer_m": config.map_area_buffer_m,
        "max_id_edit_distance": config.max_id_edit_distance,
    }
    alignments.save_json(output_path, result)
    if not tasks:
        return result

    context = sections.build_review_context(review_config, section_client, bro_lookup, area_search, borehole_client)
    for task in tasks:
        try:
            report = sections.review_map_sections(task, context)
        except Exception as error:
            report = {"status": "section_review_error", "error": str(error), "sections": {}}
        merge_section_review(task["map_entry"], report)
        alignments.save_json(output_path, result)
    return result


def summarize(result, documents=()):
    """Print a short per-alignment summary; return 1 if any stage failed."""
    failed = False
    for document_name, document in result["documents"].items():
        if not alignments.document_matches(document_name, documents):
            continue
        for map_id, map_entry in document["maps"].items():
            review = map_entry.get("section_review", {})
            print(f"{document_name} {map_id}: map {map_entry.get('status')}, sections {review.get('status')}")
            failed |= map_entry.get("status") == "error" or review.get("status") in {
                "section_review_error", "relationship_request_error", "no_sections_prepared",
                "map_image_missing", "map_image_error",
            }
            failed |= (map_entry.get("spatial_fallback") or {}).get("status") == "error"
            for alignment in (map_entry.get("geometry") or {}).get("alignments", []):
                label = alignment.get("label") or (
                    f"{alignment.get('start_label') or '?'}-{alignment.get('end_label') or '?'}"
                )
                for fig_id, section in alignment.get("sections", {}).items():
                    parts = []
                    for kind in ("cpts", "boreholes"):
                        items = section.get(kind, [])
                        if items or kind == "cpts":
                            found = sum(item["bro_lookup"].get("status") == "found" for item in items)
                            review_count = sum(bool(item["bro_lookup"].get("review_required")) for item in items)
                            parts.append(f"{found}/{len(items)} {kind} resolved ({review_count} to review)")
                            failed |= any(item["bro_lookup"].get("status") == "request_error" for item in items)
                    fit = (section.get("alignment_fit") or {}).get("status")
                    print(f"  {label} -> {fig_id}: {', '.join(parts)}; alignment fit {fit}")
            for fig_id, section in map_entry.get("unassigned_sections", {}).items():
                print(f"  unassigned {fig_id}: {section.get('status')}")
    return 1 if failed else 0


def main(config=None):
    config = RUN_CONFIG if config is None else config
    result = run_pipeline(config)
    print(f"Azure map attempts: {result['request_count']}; map cache hits: {result['cache_hits']}.")
    status = summarize(result, config.documents)
    print(f"Output: {config.output_path}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
