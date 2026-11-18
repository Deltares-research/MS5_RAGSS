import json
import math
from pathlib import Path

import fitz
import pytest
from PIL import Image

from workflows.geological_cross_sections import map_alignment_vlm as vision
from workflows.geological_cross_sections import test_linked_section_figures as review


def test_bro_id_candidates_only_add_leading_zeroes():
    assert review.bro_id_candidates("CPT217506") == [
        "CPT217506",
        "CPT000000217506",
    ]
    assert review.bro_id_candidates("cpt-000000217506") == ["CPT000000217506"]
    assert review.bro_id_candidates("CPT217506A") == []
    assert review.bro_id_candidates("CPT1234567890123") == []


def test_bro_record_serialization_converts_nonfinite_values_to_null():
    assert review._jsonable({"value": math.nan, "nested": [math.inf, 1.0]}) == {
        "value": None,
        "nested": [None, 1.0],
    }


def test_resolve_bro_label_checks_exact_before_zero_padded():
    attempts = []

    def lookup(bro_id):
        attempts.append(bro_id)
        if bro_id == "CPT000000217506":
            return {"status": "found", "record_path": "record.json"}
        return {"status": "not_found"}

    result = review.resolve_bro_label("CPT217506", lookup)

    assert attempts == ["CPT217506", "CPT000000217506"]
    assert result["status"] == "found"
    assert result["bro_id"] == "CPT000000217506"
    assert result["lookup_candidates"] == attempts


def test_bro_object_client_reuses_cached_xml_and_verifies_returned_id(tmp_path, monkeypatch):
    from geodatareader.BroReader import read_BRO

    bro_id = "CPT000000217506"
    xml_path = tmp_path / f"{bro_id}.xml"
    xml_path.write_text(
        f"<root><broId>{bro_id}</broId></root>",
        encoding="utf-8",
    )

    class FakeBroXmlCpt:
        def read(self, _path):
            return None

        def __iter__(self):
            return iter([
                ("coordinates", [38000.0, 385000.0]),
                ("depth", [0.0, 1.0]),
            ])

    monkeypatch.setattr(read_BRO, "BroXmlCpt", FakeBroXmlCpt)
    client = review.BroCptObjectClient(
        tmp_path,
        get=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected HTTP call")),
    )

    result = client.lookup(bro_id)

    assert result["status"] == "found"
    assert result["cache_hit"] is True
    assert json.loads(Path(result["record_path"]).read_text(encoding="utf-8"))["coordinates"] == [
        38000.0, 385000.0,
    ]


def test_restore_rotated_bbox_to_original_image_coordinates():
    image_info = {
        "source_width": 40,
        "source_height": 80,
        "width": 80,
        "height": 40,
        "rotation_clockwise_degrees": 90,
    }

    assert review.restore_label_bbox([10, 5, 30, 20], image_info) == [5, 50, 20, 70]


def test_derive_map_area_bounds_from_grid_anchors():
    entry = {
        "interpretation": {
            "crs_epsg": None,
            "map_frame": [0, 0, 100, 100],
            "anchors": [
                {"pixel": [0, 0], "coordinate": [38000, 385000]},
                {"pixel": [100, 0], "coordinate": [40000, 385000]},
                {"pixel": [0, 100], "coordinate": [38000, 384000]},
                {"pixel": [100, 100], "coordinate": [40000, 384000]},
            ],
        },
        "image": {"width": 100, "height": 100},
    }

    result = review.derive_map_area_bounds(entry)

    assert result["crs_epsg_assumed"] == 28992
    assert result["bounds"] == pytest.approx([38000, 384000, 40000, 385000])
    assert result["fit_residual_pixels"] < 1e-8


def test_collect_linked_sections_deduplicates_alignment_candidates():
    map_results = {"documents": {"doc": {"maps": {
        "map": {
            "geometry": {"alignments": [
                {"alignment_id": "alignment_0", "start_label": "A", "end_label": "A'",
                 "figure_candidates": [{"fig_id": "section", "status": "candidate", "reasons": ["label"]}]},
                {"alignment_id": "alignment_1", "start_label": "B", "end_label": "B'",
                 "figure_candidates": [{"fig_id": "section", "status": "candidate", "reasons": ["reference"]}]},
            ]},
            "link_candidates": [{"target_fig_id": "section", "reason": "explicit_reference"}],
        },
        "map_without_alignment": {
            "geometry": {"alignments": []},
            "link_candidates": [{"target_fig_id": "section", "reason": "explicit_reference"}],
        },
    }}}}
    manifest = {"documents": {"doc": {"figures": {
        "map": {}, "map_without_alignment": {}, "section": {"caption": "Figure 1"},
    }}}}

    tasks = review.collect_linked_sections(map_results, manifest)

    assert len(tasks) == 1
    assert [item["fig_id"] for item in tasks[0]["sections"]] == ["section"]
    assert len(tasks[0]["sections"][0]["alignment_candidates"]) == 2


def test_run_review_writes_relationships_bro_lookup_and_spatial_fallback(tmp_path, monkeypatch):
    document_name = "doc"
    map_id = "#/pictures/map"
    section_ids = ["#/pictures/section_a", "#/pictures/section_b"]
    source_pdf = tmp_path / "source.pdf"
    pdf = fitz.open()
    page = pdf.new_page(width=300, height=300)
    page.insert_text((20, 30), "Nearby context about the site.")
    pdf.save(source_pdf)
    pdf.close()

    image_buffer = tmp_path / "map.png"
    Image.new("RGB", (100, 100), "white").save(image_buffer, format="PNG")
    section_png = tmp_path / "section.png"
    Image.new("RGB", (40, 80), "white").save(section_png, format="PNG")
    image_bytes = section_png.read_bytes()

    map_entry = {
        "status": "cached",
        "source": {"caption": "Location map"},
        "image": {"path": str(image_buffer), "width": 100, "height": 100},
        "interpretation": {
            "crs_epsg": None,
            "map_frame": [0, 0, 100, 100],
            "anchors": [
                {"pixel": [0, 0], "coordinate": [38000, 385000]},
                {"pixel": [100, 0], "coordinate": [40000, 385000]},
                {"pixel": [0, 100], "coordinate": [38000, 384000]},
                {"pixel": [100, 100], "coordinate": [40000, 384000]},
            ],
        },
        "geometry": {"alignments": [{
            "alignment_id": "alignment_0",
            "start_label": "A",
            "end_label": "A'",
            "figure_candidates": [
                {"fig_id": fig_id, "status": "candidate", "reasons": ["matching_label"]}
                for fig_id in section_ids
            ],
        }]},
    }
    source = {
        "caption": "Geological cross section",
        "document_location": str(source_pdf),
        "page_no_0based": 0,
        "bbox": {"l": 50, "t": 100, "r": 250, "b": 200, "coord_origin": "TOPLEFT"},
    }
    map_results = {"documents": {document_name: {"maps": {map_id: map_entry}}}}
    manifest = {"documents": {document_name: {"figures": {map_id: source}}}}
    manifest["documents"][document_name]["figures"].update({fig_id: source for fig_id in section_ids})
    map_path = tmp_path / "map_alignments.json"
    manifest_path = tmp_path / "map_candidates_repaired.json"
    map_path.write_text(json.dumps(map_results), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def render_map(_info, dpi, max_image_pixels=None):
        return image_bytes, 40, 80

    monkeypatch.setattr(vision, "render_map", render_map)

    class FakeClient:
        def cache_identity(self):
            return {"model": "test"}

        def link_sections(self, _map_image, _context, sections, _prompt):
            return vision.MapSectionRelationships(figures=[
                vision.FigureRelationship(
                    fig_id=section["fig_id"],
                    status="matched_alignment",
                    alignment_id="alignment_0",
                    evidence=["section endpoints match"],
                    ambiguities=[],
                    cpt_labels=[vision.VisibleCPTLabel(
                        text="CPT217506",
                        bbox=[10, 5, 30, 20],
                        legibility="clear",
                        evidence="Label directly above a sounding curve.",
                    )],
                    cpt_reading_status="readable",
                    section_text=["Depth (m NAP)", "Koewacht Formation"],
                )
                for section in sections
            ]), {"model": "test"}

    lookup_attempts = []

    def fake_bro_lookup(bro_id):
        lookup_attempts.append(bro_id)
        return {"status": "not_found"}

    area_calls = []

    def fake_area_search(bounds, output_dir):
        area_calls.append((bounds, output_dir))
        return {"status": "candidates_found", "candidate_count": 1, "candidates": [{"bro_id": "CPT000000000001"}]}

    config = review.RunConfig(
        map_results_path=map_path,
        manifest_path=manifest_path,
        output_path=tmp_path / "review.json",
        cache_dir=tmp_path / "cache",
        cpt_data_dir=tmp_path / "cpts",
        section_preview_dir=tmp_path / "previews",
    )
    result = review.run_review(
        config,
        client=FakeClient(),
        bro_lookup=fake_bro_lookup,
        area_search=fake_area_search,
    )

    report = result["maps"][0]
    assert report["status"] == "relationships_extracted"
    assert set(report["sections"]) == set(section_ids)
    section = report["sections"][section_ids[0]]
    assert section["relationship"]["alignment_id"] == "alignment_0"
    assert section["cpt_labels"][0]["observation"]["bbox"] == [5, 50, 20, 70]
    assert Path(section["label_overlay_path"]).is_file()
    assert section["cpt_labels"][0]["bro_lookup"]["status"] == "not_found"
    assert section["section_text"] == ["Depth (m NAP)", "Koewacht Formation"]
    assert lookup_attempts == ["CPT217506", "CPT000000217506"]
    assert len(area_calls) == 1
    assert report["spatial_fallback"]["relationship_to_section"] == "spatial_candidates_only_review_required"
    assert (tmp_path / "review.json").is_file()

def _spatial_reference():
    import numpy as np

    return {
        "crs_epsg_assumed": 28992,
        "bounds": [38000.0, 384000.0, 40000.0, 385000.0],
        "lines": {"alignment_1": np.asarray([[38000.0, 384500.0], [40000.0, 384500.0]])},
    }


def test_id_edit_distance_counts_swaps_and_ignores_zero_padding():
    assert review.id_edit_distance("CPT000000038657", "CPT000000038567") == 1
    assert review.id_edit_distance("CPT000000130428", "CPT000000138428") == 1
    assert review.id_edit_distance("CPT38567", "CPT000000038567") == 0
    assert review.id_edit_distance("CPT000000052315", "CPT000000052346") == 2


def test_crop_label_image_enlarges_and_shows_both_orientations():
    image = Image.new("RGB", (200, 100), "white")
    crop_bytes, info = review.crop_label_image(image, [50, 40, 110, 52], padding=0.5, min_text_height=48)

    with Image.open(__import__("io").BytesIO(crop_bytes)) as crop:
        width, height = crop.size
    assert info["text_vertical"] is False
    assert info["scale"] == 4
    assert info["crop_box"] == [44, 34, 116, 58]
    assert width == 72 * 4
    assert height == 24 * 4 * 2 + 8


def test_resolve_label_readings_rejects_distant_match_and_accepts_zoom_reading():
    records = {
        "CPT000000038657": [234198.0, 461450.0],
        "CPT000000038567": [39000.0, 384510.0],
    }

    def lookup(bro_id):
        if bro_id in records:
            return {"status": "found", "coordinates": records[bro_id]}
        return {"status": "not_found"}

    label = vision.VisibleCPTLabel(text="CPT000000038657", bbox=[0, 0, 10, 2], legibility="clear", evidence="e")
    reread = vision.LabelReading(label_index=0, text="CPT000000038567", legibility="clear", evidence="zoom")

    result = review._resolve_label_readings(
        label, reread, lookup, _spatial_reference(), "alignment_1", review.RunConfig(),
    )

    assert result["status"] == "found"
    assert result["bro_id"] == "CPT000000038567"
    assert result["reading_source"] == "zoom_reread"
    assert result["readings_agree"] is False
    assert result["review_required"] is True

    first_only = review._resolve_label_readings(
        label, None, lookup, _spatial_reference(), "alignment_1", review.RunConfig(),
    )
    assert first_only["status"] == "found_location_inconsistent"
    assert first_only["reading_attempts"][0]["location_check"]["status"] == "outside_map_area"


def test_area_suggestions_rank_by_edit_distance_then_alignment_offset():
    map_report = {"sections": {"fig": {
        "relationship": {"alignment_id": "alignment_1"},
        "cpt_labels": [{"bro_lookup": {
            "status": "found_location_inconsistent",
            "reading_attempts": [{"reading": "CPT000000038657"}],
        }}],
    }}}
    candidates = [
        {"bro_id": "CPT000000038627", "coordinates": [39000.0, 384800.0]},
        {"bro_id": "CPT000000038567", "coordinates": [39000.0, 384507.0]},
        {"bro_id": "CPT000000038557", "coordinates": [39000.0, 384554.0]},
        {"bro_id": "CPT000000038622", "coordinates": [39100.0, 384502.0]},
        {"bro_id": "CPT000000099999", "coordinates": [39000.0, 384500.0]},
    ]

    review._apply_area_suggestions(
        map_report, candidates, {"fig": {"CPT000000038622"}}, _spatial_reference(),
        lambda bro_id: {"status": "found", "record_path": f"{bro_id}.json"}, review.RunConfig(),
    )

    lookup = map_report["sections"]["fig"]["cpt_labels"][0]["bro_lookup"]
    assert lookup["status"] == "suggested_from_map_area"
    assert lookup["suggested_bro_id"] == "CPT000000038567"
    assert lookup["review_required"] is True
    assert [item["bro_id"] for item in lookup["area_suggestions"]] == [
        "CPT000000038567", "CPT000000038557", "CPT000000038627",
    ]
    assert lookup["area_suggestions"][2]["location_check"]["status"] == "far_from_alignment"


# --- Borehole labels and alignment fit ---

def test_borehole_labels_are_classified_by_pattern():
    assert review.nitg_code("B54B0085") == "B54B0085"
    assert review.nitg_code("b 54b 0085") == "B54B0085"
    assert review.nitg_code("B54Z0085") is None
    assert review.classify_label("CPT9464") == "cpt"
    assert review.classify_label("B48G0160", vlm_kind="cpt") == "borehole"
    assert review.classify_label("BHR000000394172") == "borehole"
    assert review.classify_label("AZ2158", vlm_kind="other") == "other"
    assert review.classify_label("AZ2158", vlm_kind="nonsense") == "unknown"


_BHR_XML = b"""<?xml version="1.0"?>
<dispatchDocument xmlns:gml="http://www.opengis.net/gml/3.2">
  <BHR_O><broId>BHR000000394172</broId><NITGCode>B54E1646</NITGCode>
    <deliveredLocation><location><gml:Point srsName="urn:ogc:def:crs:EPSG::28992">
      <gml:pos>46348.0 373388.0</gml:pos></gml:Point></location></deliveredLocation>
    <finalDepthBoring>30.5</finalDepthBoring>
  </BHR_O>
</dispatchDocument>"""


def test_borehole_xml_parsing_and_cached_lookup(tmp_path):
    record = review.BroBoreholeClient.parse_xml(_BHR_XML, "BHR000000394172")
    assert record["nitg_code"] == "B54E1646"
    assert record["coordinates"] == [46348.0, 373388.0]
    assert record["final_depth_m"] == 30.5

    class Response:
        def __init__(self, status, content=b""):
            self.status_code, self.content = status, content

        def raise_for_status(self):
            pass

    urls = []

    def get(url, timeout):
        urls.append(url)
        return Response(200, _BHR_XML)

    client = review.BroBoreholeClient(tmp_path, get=get)
    first = client.lookup("BHR000000394172")
    second = client.lookup("BHR000000394172")
    assert first["status"] == second["status"] == "found"
    assert second["cache_hit"] is True and len(urls) == 1
    assert (tmp_path / "BHR000000394172.xml").is_file()


def test_nitg_labels_resolve_through_area_index_with_suggestions():
    index = {
        "by_nitg": {"B54E1646": {"status": "found", "bro_id": "BHR1", "nitg_code": "B54E1646",
                                 "coordinates": [1.0, 2.0], "record_path": None}},
        "records": [{"bro_id": "BHR1", "nitg_code": "B54E1646"}, {"bro_id": "BHR2", "nitg_code": "B54E1999"}],
    }
    found = review.resolve_borehole_label("B54E1646", None, lambda: index)
    assert found["status"] == "found" and found["bro_id"] == "BHR1"
    missing = review.resolve_borehole_label("B54E1647", None, lambda: index)
    assert missing["status"] == "not_found"
    assert [item["bro_id"] for item in missing["nitg_suggestions"]] == ["BHR1"]
    assert review.resolve_borehole_label("B54E1646", None, lambda: None)["status"] == "no_search_area"
    assert review.resolve_borehole_label("CPT1", None, lambda: index)["status"] == "not_a_bro_borehole_label"


def test_alignment_fit_flags_swapped_sections_and_extends_partial_traces():
    import numpy as np

    config = review.RunConfig()
    reference = {"crs_epsg_assumed": 28992, "lines": {
        "a2": np.asarray([[0.0, 0.0], [0.0, 1000.0]]),
        "a3": np.asarray([[3500.0, 0.0], [3500.0, 1000.0]]),
    }}
    near_a3 = [[3490.0, 100.0], [3510.0, 500.0], [3505.0, 900.0]]
    swapped = review.alignment_fit(near_a3, reference, "a2", {}, config)
    assert swapped["status"] == "swap_suspected" and swapped["best_fit_alignment"] == "a3"
    assert review.alignment_fit(near_a3, reference, "a3", {}, config)["status"] == "consistent"
    assert review.alignment_fit(near_a3[:1], reference, "a3", {}, config)["status"] == "insufficient_points"

    beyond = [[0.0, 1500.0], [5.0, 1800.0]]
    partial = review.alignment_fit(beyond, reference, "a2", {"a2": "partial"}, config)
    assert partial["status"] == "consistent"
    assert partial["alignments"]["a2"]["beyond_partial_trace"] == 2
    assert partial["alignments"]["a2"]["median_distance_m"] < 10


def test_bro_400_for_unpadded_cpt_id_falls_through_to_padded_id(tmp_path):
    class Response:
        def __init__(self, status):
            self.status_code, self.content = status, b""

        def raise_for_status(self):
            raise AssertionError("400 must be treated as not found")

    client = review.BroCptObjectClient(tmp_path, get=lambda url, timeout: Response(400))
    assert client.lookup("CPT44624")["status"] == "not_found"


def test_section_priority_puts_named_geological_sections_before_model_sections():
    geometry = {"alignments": [{"figure_candidates": [
        {"fig_id": "model", "label_match": {"strength": 3}, "reasons": ["explicit_location_reference_to_map"]},
        {"fig_id": "geo", "label_match": {"strength": 3}, "reasons": ["explicit_location_reference_to_map"]},
        {"fig_id": "weak", "label_match": None, "reasons": ["explicit_location_reference_to_map"]},
    ]}]}
    sources = {
        "model": {"caption": "Figure 5-1 Southwest - northeast REGISII (top) and GeoTOP v1.6 (bottom)"},
        "geo": {"caption": "Figure 4-5 SW-NE cross section across Site S1"},
        "weak": {"caption": "Figure 4-3 Geological cross section"},
    }
    order = sorted(sources, key=lambda fig_id: review.section_priority(sources[fig_id], fig_id, geometry))
    assert order == ["geo", "weak", "model"]


def test_alignment_fit_flags_points_far_from_every_alignment():
    import numpy as np

    reference = {"crs_epsg_assumed": 28992, "lines": {
        "a1": np.asarray([[0.0, 0.0], [0.0, 5000.0]]), "a0": np.asarray([[-3000.0, 0.0], [3000.0, 0.0]]),
    }}
    projected = [[-1200.0, 2000.0], [-1300.0, 2400.0], [-1250.0, 2600.0]]
    fit = review.alignment_fit(projected, reference, "a1", {}, review.RunConfig())
    assert fit["status"] == "far_from_all_alignments"
