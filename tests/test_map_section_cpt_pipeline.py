import json

import fitz
from PIL import Image

from workflows.geological_cross_sections import map_alignment_vlm as vision
from workflows.geological_cross_sections import map_section_cpt_pipeline as pipeline


def test_save_json_retries_while_destination_is_briefly_locked(tmp_path, monkeypatch):
    import pathlib
    from workflows.geological_cross_sections import extract_map_alignments as alignments

    original = pathlib.Path.replace
    calls = []

    def flaky_replace(self, target):
        calls.append(target)
        if len(calls) < 3:
            raise PermissionError("locked")
        return original(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", flaky_replace)
    monkeypatch.setattr(alignments.time, "sleep", lambda _seconds: None)
    output = tmp_path / "out.json"

    alignments.save_json(output, {"ok": True})

    assert json.loads(output.read_text(encoding="utf-8")) == {"ok": True}
    assert len(calls) == 3


def _map_entry():
    return {
        "status": "cached",
        "geometry": {"alignments": [
            {"alignment_id": "alignment_0", "start_label": "A", "end_label": "A'", "figure_candidates": []},
            {"alignment_id": "alignment_1", "start_label": "B", "end_label": "B'", "figure_candidates": []},
        ]},
    }


def _section(alignment_id, status="matched_alignment"):
    return {
        "status": status,
        "relationship": {"status": status, "alignment_id": alignment_id},
        "cpt_labels": [{"observation": {"text": "CPT1"}, "bro_lookup": {"status": "found"}}],
        "section_text": ["Depth"],
    }


def test_merge_section_review_nests_sections_under_matching_alignment():
    entry = _map_entry()
    report = {
        "status": "relationships_extracted",
        "cache_key": "key",
        "spatial_reference": {
            "status": "derived",
            "bounds": [0, 0, 1, 1],
            "alignment_coordinates": {"alignment_1": [[0, 0], [1, 1]]},
        },
        "spatial_fallback": {"status": "not_needed"},
        "sections": {
            "#/pictures/40": _section("alignment_1"),
            "#/pictures/41": _section(None, status="unresolved"),
            "#/pictures/42": _section("alignment_9"),
        },
    }

    pipeline.merge_section_review(entry, report)

    first, second = entry["geometry"]["alignments"]
    assert first["sections"] == {}
    assert list(second["sections"]) == ["#/pictures/40"]
    assert second["sections"]["#/pictures/40"]["cpts"][0]["observation"]["text"] == "CPT1"
    assert "cpt_labels" not in second["sections"]["#/pictures/40"]
    assert second["coordinates_assumed_crs"] == [[0, 0], [1, 1]]
    assert "coordinates_assumed_crs" not in first
    assert set(entry["unassigned_sections"]) == {"#/pictures/41", "#/pictures/42"}
    assert "alignment_9" in entry["unassigned_sections"]["#/pictures/42"]["unassigned_reason"]
    assert entry["section_review"] == {"status": "relationships_extracted", "cache_key": "key"}
    assert entry["spatial_reference"]["crs_is_verified"] is False
    assert "alignment_coordinates" not in entry["spatial_reference"]
    assert entry["spatial_fallback"] == {"status": "not_needed"}
    assert "alignment_coordinates" in report["spatial_reference"]


def test_pipeline_writes_sections_and_cpts_into_map_alignments(tmp_path, monkeypatch):
    source_pdf = tmp_path / "source.pdf"
    pdf = fitz.open()
    pdf.new_page(width=300, height=300).insert_text((20, 30), "Site context.")
    pdf.save(source_pdf)
    pdf.close()
    bbox = {"l": 50, "t": 100, "r": 250, "b": 200, "coord_origin": "TOPLEFT"}

    def figure(caption, selected):
        return {
            "selected": selected, "caption": caption, "references": [],
            "document_location": str(source_pdf), "page_no_0based": 0, "bbox": bbox,
        }

    manifest = {"schema_version": 1, "documents": {"doc": {"figures": {
        "#/pictures/map": figure("Location map of the site", True),
        "#/pictures/sa": figure("Geological cross section A-A'", False),
        "#/pictures/sb": figure("Geological cross section B-B'", False),
    }}}}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    map_png = tmp_path / "map.png"
    Image.new("RGB", (100, 100), "white").save(map_png)
    section_png = tmp_path / "section.png"
    Image.new("RGB", (40, 80), "white").save(section_png)

    def render_map(info, dpi=200, max_image_pixels=None):
        if info["caption"].startswith("Location"):
            return map_png.read_bytes(), 100, 100
        return section_png.read_bytes(), 40, 80

    monkeypatch.setattr(vision, "render_map", render_map)

    class FakeMapClient:
        def cache_identity(self):
            return {"model": "map-test"}

        def extract(self, _image, _caption, _width, _height, _prompt):
            anchor = lambda pixel, coordinate: vision.GridAnchor(pixel=pixel, coordinate=coordinate, evidence="grid")
            line = lambda start, end, vertices: vision.Alignment(
                label=None, start_label=start, end_label=end, vertices=vertices,
                trace_status="complete", direction_text=None, evidence="line", ambiguities=[],
            )
            return vision.MapInterpretation(
                is_location_map=True, map_frame=[0, 0, 99, 99], map_frame_evidence="frame",
                crs_epsg=None, crs_evidence=None, coordinate_units="unknown",
                anchors=[
                    anchor([0, 0], [38000, 385000]), anchor([99, 0], [40000, 385000]),
                    anchor([0, 99], [38000, 384000]), anchor([99, 99], [40000, 384000]),
                ],
                alignments=[line("A", "A'", [[10, 50], [90, 50]]), line("B", "B'", [[50, 10], [50, 90]])],
                ambiguities=[],
            ), {"model": "map-test"}

    class FakeSectionClient:
        def cache_identity(self):
            return {"model": "section-test"}

        def link_sections(self, _map_image, _context, payloads, _prompt):
            figures = []
            for payload in payloads:
                matched = payload["fig_id"] == "#/pictures/sa"
                figures.append(vision.FigureRelationship(
                    fig_id=payload["fig_id"],
                    status="matched_alignment" if matched else "unresolved",
                    alignment_id="alignment_0" if matched else None,
                    evidence=["endpoint labels"], ambiguities=[],
                    cpt_labels=[vision.VisibleCPTLabel(
                        text="CPT000000000001", bbox=[10, 5, 30, 20], legibility="clear", evidence="label",
                    )] if matched else [],
                    cpt_reading_status="readable" if matched else "none_visible",
                    section_text=["Depth (m NAP)"],
                ))
            return vision.MapSectionRelationships(figures=figures), {"model": "section-test"}

        def reread_labels(self, crops, _prompt):
            return vision.LabelRereads(labels=[
                vision.LabelReading(
                    label_index=crop["label_index"], text="CPT000000000002",
                    legibility="clear", evidence="zoomed",
                )
                for crop in crops
            ]), {"model": "section-test"}

    records = {"CPT000000000001": [234198.0, 461450.0], "CPT000000000002": [39000.0, 384510.0]}

    def bro_lookup(bro_id):
        if bro_id in records:
            return {"status": "found", "coordinates": records[bro_id], "record_path": None}
        return {"status": "not_found"}

    output_path = tmp_path / "map_alignments.json"
    config = pipeline.RunConfig(
        manifest_path=manifest_path,
        output_path=output_path,
        map_cache_dir=tmp_path / "map_cache",
        section_cache_dir=tmp_path / "section_cache",
        section_image_dir=tmp_path / "section_images",
        cpt_data_dir=tmp_path / "cpts",
    )

    pipeline.run_pipeline(
        config, map_client=FakeMapClient(), section_client=FakeSectionClient(),
        bro_lookup=bro_lookup,
        area_search=lambda *_args: (_ for _ in ()).throw(AssertionError("fallback not expected")),
    )

    written = json.loads(output_path.read_text(encoding="utf-8"))
    entry = written["documents"]["doc"]["maps"]["#/pictures/map"]
    first, second = entry["geometry"]["alignments"]
    section = first["sections"]["#/pictures/sa"]
    cpt = section["cpts"][0]
    assert cpt["observation"]["text"] == "CPT000000000001"
    assert cpt["bro_lookup"]["bro_id"] == "CPT000000000002"
    assert cpt["bro_lookup"]["location_check"]["status"] == "consistent"
    assert cpt["bro_lookup"]["review_required"] is True
    assert section["section_text"] == ["Depth (m NAP)"]
    assert len(first["coordinates_assumed_crs"]) == 2
    assert second["sections"] == {}
    assert list(entry["unassigned_sections"]) == ["#/pictures/sb"]
    assert entry["section_review"]["status"] == "relationships_extracted"
    assert entry["spatial_fallback"]["status"] == "not_needed"
    assert entry["spatial_reference"]["crs_is_verified"] is False
    assert written["section_review_configuration"]["crs_is_verified"] is False
    assert pipeline.summarize(written) == 0


def test_merge_section_review_keeps_boreholes_and_borehole_index():
    entry = _map_entry()
    record = _section("alignment_0")
    record["borehole_labels"] = [{"observation": {"text": "B54B0085"}, "bro_lookup": {"status": "found"}}]
    record["alignment_fit"] = {"status": "consistent"}
    report = {"status": "relationships_extracted", "sections": {"#/pictures/40": record},
              "borehole_index": {"status": "built", "with_nitg_code": 3}}

    pipeline.merge_section_review(entry, report)

    section = entry["geometry"]["alignments"][0]["sections"]["#/pictures/40"]
    assert section["boreholes"][0]["observation"]["text"] == "B54B0085"
    assert "borehole_labels" not in section
    assert section["alignment_fit"] == {"status": "consistent"}
    assert entry["borehole_index"]["with_nitg_code"] == 3


def test_matched_section_without_investigation_points_is_left_unassigned():
    entry = _map_entry()
    model = _section("alignment_0")
    model["cpt_labels"] = []
    pipeline.merge_section_review(entry, {"status": "relationships_extracted", "sections": {"#/pictures/70": model}})
    assert entry["geometry"]["alignments"][0]["sections"] == {}
    assert "no CPT/borehole labels" in entry["unassigned_sections"]["#/pictures/70"]["unassigned_reason"]
