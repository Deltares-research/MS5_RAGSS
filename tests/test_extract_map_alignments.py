import json

import pytest

from workflows.geological_cross_sections import extract_map_alignments as maps
from workflows.geological_cross_sections import map_alignment_vlm as vision
from workflows.geological_cross_sections import figure_caption_association as captions


def borssele_metadata():
    return {"Borssele": {"figures": {
        "#/pictures/1": {"caption": "Figure 2-1 Location map of the Borssele II site"},
        "#/pictures/2": {"caption": "Figure 4-1 Northwest-southeast cross-section (A - A') (location indicated in Figure 2-1)."},
        "#/pictures/3": {"caption": "Figure 4-2 Southwest-northeast cross-section (B - B') (location indicated in Figure 2-1)."},
        "#/pictures/4": {"caption": "Figure 5-1 Core photographs"},
    }}}


def test_discovery_selects_shared_map_not_cross_sections():
    manifest = maps.discover_maps(borssele_metadata())
    figures = manifest["documents"]["Borssele"]["figures"]
    assert [fig_id for fig_id, info in figures.items() if info["selected"]] == ["#/pictures/1"]
    assert figures["#/pictures/1"]["selection_reasons"] == [
        "map_hint_in_caption", "referenced_as_location_figure",
    ]
    assert len(figures["#/pictures/1"]["references"]) == 2


def test_text_reference_finds_map_with_uninformative_caption():
    documents = {"report": {"figures": {
        "map": {"caption": "Figure 2.1 Overview"},
        "photo": {"caption": "Figure 9 Photo"},
    }, "texts": ["The locations of the profiles are shown in Figure 2-1."]}}
    figures = maps.discover_maps(documents)["documents"]["report"]["figures"]
    assert figures["map"]["selected"]
    assert not figures["photo"]["selected"]


def test_caption_text_does_not_turn_cross_section_into_location_target():
    documents = borssele_metadata()
    documents["Borssele"]["texts"] = [
        info["caption"] for info in documents["Borssele"]["figures"].values()
    ]
    figures = maps.discover_maps(documents)["documents"]["Borssele"]["figures"]
    assert not figures["#/pictures/2"]["selected"]
    assert not figures["#/pictures/3"]["selected"]
    assert {reference["fig_id"] for reference in figures["#/pictures/1"]["references"]} == {
        "#/pictures/2", "#/pictures/3",
    }


def test_location_reference_does_not_leak_across_sentences():
    assert maps.location_targets(
        "Figure 4-1 Cross-section (location indicated in Figure 2-1). "
        "Figure 7-1 repeats the section."
    ) == ["2-1"]


def test_layout_recovers_map_and_sections_without_touching_input(tmp_path):
    import fitz

    pdf_path = tmp_path / "report.pdf"
    with fitz.open() as document:
        for number, text in [
            ("2-1", "Location map of the site"),
            ("4-1", "Cross-section A-A' (location indicated in Figure 2-1)."),
            ("4-2", "Cross-section B-B' (location indicated in Figure 2-1)."),
        ]:
            page = document.new_page(width=600, height=800)
            page.insert_text((100, 620), f"Figure {number} {text}", fontsize=9)
        document.save(pdf_path)
    figures = {}
    for index in range(3):
        figures[f"image{index}"] = {
            "caption": "", "document_location": str(pdf_path), "page_no_0based": index,
            "bbox": {"l": 100, "t": 100, "r": 500, "b": 600, "coord_origin": "TOPLEFT"},
        }
        figures[f"logo{index}"] = {
            "caption": "Figure 4-1 Incorrect existing association" if index == 1 else "",
            "document_location": str(pdf_path), "page_no_0based": index,
            "bbox": {"l": 480, "t": 750, "r": 590, "b": 790, "coord_origin": "TOPLEFT"},
        }
    documents = {"report": {"figures": figures}}
    def forbidden_judge(request):
        pytest.fail("An unambiguous layout must not invoke the optional judge")

    repaired = captions.repair_caption_associations(documents, judge=forbidden_judge)
    recovered = repaired["report"]["figures"]
    assert recovered["image0"]["caption"].startswith("Figure 2-1")
    assert recovered["image1"]["caption"].startswith("Figure 4-1")
    assert recovered["image2"]["caption"].startswith("Figure 4-2")
    assert recovered["logo1"]["caption"] == ""
    assert recovered["logo1"]["original_caption"].startswith("Figure 4-1")
    assert figures["image0"]["caption"] == ""
    selected = maps.discover_maps(repaired)["documents"]["report"]["figures"]
    assert {reference["fig_id"] for reference in selected["image0"]["references"]} == {"image1", "image2"}


def test_layout_only_uses_judge_for_ambiguous_candidates(tmp_path):
    import fitz

    pdf_path = tmp_path / "ambiguous.pdf"
    with fitz.open() as document:
        page = document.new_page(width=600, height=800)
        page.insert_text((100, 620), "Figure 1 Location map", fontsize=9)
        document.save(pdf_path)
    figures = {name: {"caption": "", "document_location": str(pdf_path), "page_no_0based": 0,
                       "bbox": {"l": 100, "t": 100, "r": 500, "b": 600, "coord_origin": "TOPLEFT"}}
               for name in ["first", "second"]}
    documents = {"report": {"figures": figures}}
    unresolved = captions.repair_caption_associations(documents)
    assert unresolved["report"]["caption_associations"][0]["status"] == "unresolved"
    calls = []

    def judge(request):
        calls.append(request)
        return {"fig_id": "second", "reason": "Reviewed candidate evidence"}

    repaired = captions.repair_caption_associations(documents, judge=judge)
    assert len(calls) == 1
    assert repaired["report"]["figures"]["second"]["caption"].startswith("Figure 1")
    assert repaired["report"]["figures"]["first"]["caption"] == ""


def test_sections_are_not_promoted_by_reverse_location_mentions():
    documents = borssele_metadata()
    documents["Borssele"]["figures"]["3d"] = {
        "caption": "Figure 4-3 Oblique view. Orange lines indicate the locations of the cross-sections of Figure 4-1 and Figure 4-2.",
    }
    figures = maps.discover_maps(documents)["documents"]["Borssele"]["figures"]
    assert figures["#/pictures/1"]["selected"]
    assert not figures["#/pictures/2"]["selected"]
    assert not figures["#/pictures/3"]["selected"]


def test_negated_map_annotation_does_not_select_flowchart():
    documents = {"report": {"figures": {
        "chart": {"caption": "Figure 1 Flow chart", "annotation": "The image does not contain any maps."},
        "unknown": {"annotation": "The image is not a map, photo or cross-section."},
    }}}
    figures = maps.discover_maps(documents)["documents"]["report"]["figures"]
    assert not any(info["selected"] for info in figures.values())


def test_config_can_repair_existing_manifest_without_overwriting_it(tmp_path):
    original = tmp_path / "original.json"
    output = tmp_path / "repaired.json"
    maps.save_json(original, maps.discover_maps(borssele_metadata()))
    before = original.read_bytes()
    assert maps.main(maps.RunConfig(input_path=original, output_path=output, repair_captions=True)) == 0
    assert original.read_bytes() == before
    assert output.exists()


def test_repeated_figure_numbers_do_not_create_unscoped_links():
    documents = {"report": {"figures": {
        "first": {"caption": "Figure 2 Regional map"},
        "second": {"caption": "Figure 2 Appendix map"},
    }, "texts": ["The locations are indicated in Figure 2."]}}
    result = maps.discover_maps(documents)["documents"]["report"]
    assert not result["figures"]["first"]["references"]
    assert not result["figures"]["second"]["references"]
    assert result["reference_ambiguities"][0]["candidate_fig_ids"] == ["first", "second"]


def test_uncaptioned_annotation_hint_is_low_trust():
    documents = {"report": {"figures": {
        "map": {"annotation": "A map with orange cross-section lines"},
        "unknown": {},
    }}}
    figures = maps.discover_maps(documents)["documents"]["report"]["figures"]
    assert figures["map"]["selection_reasons"] == ["map_hint_in_unverified_annotation"]
    assert not figures["unknown"]["selected"]


def test_no_argument_entrypoint_defaults_to_discovery(tmp_path, capsys, monkeypatch):
    source = tmp_path / "figures.json"
    output = tmp_path / "manifest.json"
    source.write_text(json.dumps(borssele_metadata()), encoding="utf-8")
    monkeypatch.setattr(maps, "RUN_CONFIG", maps.RunConfig(input_path=source, output_path=output))
    maps.main()
    assert "no model calls" in capsys.readouterr().out
    assert json.loads(output.read_text())["schema_version"] == 1


def interpretation():
    return vision.MapInterpretation.model_validate({
        "is_location_map": True, "crs_epsg": 28992,
        "crs_evidence": "EPSG:28992 printed on map", "coordinate_units": "metres",
        "anchors": [
            {"pixel": [10, 10], "coordinate": [38000, 385000], "evidence": "grid"},
            {"pixel": [90, 10], "coordinate": [38800, 385000], "evidence": "grid"},
            {"pixel": [10, 90], "coordinate": [38000, 384200], "evidence": "grid"},
            {"pixel": [90, 90], "coordinate": [38800, 384200], "evidence": "grid"},
        ],
        "alignments": [{
            "label": "A - A\u2032", "start_label": "A", "end_label": "A\u2032",
            "vertices": [[20, 20], [50, 60], [80, 80]], "trace_status": "complete",
            "direction_text": None, "evidence": "orange trace", "ambiguities": [],
        }], "ambiguities": [],
    })


def test_affine_conversion_preserves_bends_and_bounds():
    result = vision.derive_geometry(interpretation(), 100, 100)
    alignment = result["alignments"][0]
    assert alignment["normalized_label"] == "AA'"
    assert alignment["bounds"] == pytest.approx([38100, 384300, 38700, 384900])
    assert alignment["coordinates"][1] == pytest.approx([38400, 384500])
    assert alignment["geometry_status"] == "approximate"
    assert alignment["review_required"]
    assert not result["georeferencing"]["accuracy_verified"]


@pytest.mark.parametrize("change", ["unknown_crs", "few_anchors", "inconsistent_grid", "collinear"])
def test_unreliable_georeferencing_stays_unresolved(change):
    evidence = interpretation()
    if change == "unknown_crs":
        evidence.crs_epsg = None
        evidence.crs_evidence = None
    elif change == "few_anchors":
        evidence.anchors = evidence.anchors[:3]
    elif change == "inconsistent_grid":
        evidence.anchors[0].coordinate = (39000, 386000)
    else:
        for index, anchor in enumerate(evidence.anchors):
            anchor.pixel = (10 + index * 10, 10 + index * 10)
    result = vision.derive_geometry(evidence, 100, 100)
    assert result["georeferencing"]["status"] == "unresolved"
    assert result["alignments"][0]["coordinates"] is None


def test_partial_trace_does_not_claim_full_bounds():
    evidence = interpretation()
    evidence.alignments[0].trace_status = "partial"
    result = vision.derive_geometry(evidence, 100, 100)
    assert result["alignments"][0]["bounds_scope"] == "observed_vertices_only"


def test_out_of_frame_pixels_are_rejected():
    evidence = interpretation()
    evidence.alignments[0].vertices[0] = (100, 0)
    with pytest.raises(ValueError, match="outside"):
        vision.derive_geometry(evidence, 100, 100)


def test_cache_identity_includes_image_caption_deployment_and_prompt():
    original = vision.cache_key(b"image", "caption", {"deployment": "model"}, "prompt")
    assert original != vision.cache_key(b"image2", "caption", {"deployment": "model"}, "prompt")
    assert original != vision.cache_key(b"image", "caption2", {"deployment": "model"}, "prompt")
    assert original != vision.cache_key(b"image", "caption", {"deployment": "other"}, "prompt")
    assert original != vision.cache_key(b"image", "caption", {"deployment": "model"}, "prompt2")


@pytest.mark.parametrize("origin,bbox", [
    ("TOPLEFT", {"l": 20, "t": 30, "r": 80, "b": 70}),
    ("BOTTOMLEFT", {"l": 20, "t": 70, "r": 80, "b": 30}),
])
def test_pdf_crop_origins_match(tmp_path, origin, bbox):
    import fitz

    pdf_path = tmp_path / "map.pdf"
    with fitz.open() as document:
        page = document.new_page(width=100, height=100)
        page.draw_rect(fitz.Rect(20, 30, 80, 70), color=(1, 0, 0), fill=(1, 0, 0))
        document.save(pdf_path)
    bbox["coord_origin"] = origin
    image, width, height = vision.render_map({
        "document_location": str(pdf_path), "page_no_0based": 0, "bbox": bbox,
    }, dpi=72)
    assert (width, height) == (60, 40)
    pixmap = fitz.Pixmap(image)
    assert pixmap.pixel(30, 20)[:3] == (255, 0, 0)


def test_azure_request_is_structured_and_records_usage(monkeypatch):
    captured = {}

    def post(url, **kwargs):
        captured.update({"url": url, **kwargs})
        class Response:
            ok = True

            def json(self):
                return {"choices": [{"finish_reason": "stop", "message": {
                    "content": interpretation().model_dump_json(),
                }}], "model": "deployed-version", "usage": {"total_tokens": 123}}
        return Response()

    monkeypatch.setattr(vision.requests, "post", post)
    client = vision.AzureMapClient("https://example.openai.azure.com", "vision", "version", api_key="test-only")
    evidence, metadata = client.extract(b"png", "caption", 100, 100, "prompt")
    assert evidence.is_location_map
    assert metadata["usage"]["total_tokens"] == 123
    assert captured["json"]["response_format"]["json_schema"]["strict"]
    assert "prefixItems" not in json.dumps(captured["json"]["response_format"])
    assert "test-only" not in json.dumps(client.cache_identity())


class FakeClient:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def cache_identity(self):
        return {"deployment": "test-vision"}

    def extract(self, image, caption, width, height, prompt):
        self.calls += 1
        if self.fail:
            raise RuntimeError("Azure returned HTTP 429; no automatic retry was made")
        return interpretation(), {"model": "test", "usage": {"total_tokens": 50}}


@pytest.mark.parametrize("existing_endpoint", [None, "https://terminal.openai.azure.com"])
def test_azure_loads_dotenv_without_overriding_environment(tmp_path, monkeypatch, existing_endpoint):
    import os

    settings = {
        "AZURE_OPENAI_ENDPOINT": "https://file.openai.azure.com",
        "AZURE_OPENAI_DEPLOYMENT_NAME": "test-vision",
        "AZURE_OPENAI_API_VERSION": "test-version",
        "AZURE_OPENAI_API_KEY": "test-only-not-a-real-key",
    }
    for name in [*settings, "AZURE_OPENAI_AD_TOKEN"]:
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("\n".join(f"{name}={value}" for name, value in settings.items()), encoding="utf-8")
    if existing_endpoint:
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", existing_endpoint)
    try:
        client = vision.AzureMapClient.from_environment(env_file=env_file)
        assert client.endpoint == (existing_endpoint or settings["AZURE_OPENAI_ENDPOINT"])
        assert client.deployment == "test-vision"
        assert client.headers["api-key"] == settings["AZURE_OPENAI_API_KEY"]
    finally:
        for name in settings:
            os.environ.pop(name, None)


def test_azure_default_dotenv_path_is_repository_root(tmp_path, monkeypatch):
    from dotenv import load_dotenv

    fake_module = tmp_path / "workflows" / "geological_cross_sections" / "map_alignment_vlm.py"
    monkeypatch.setattr(vision, "__file__", str(fake_module))
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")
    loaded = []

    def record_load(**kwargs):
        loaded.append(kwargs)
        return load_dotenv(**kwargs)

    monkeypatch.setattr("dotenv.load_dotenv", record_load)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://test.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT_NAME", "test")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "test")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-only")
    vision.AzureMapClient.from_environment()
    assert loaded == [{"dotenv_path": env_file, "override": False}]


def test_extraction_reuses_cache_without_paid_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "render_map", lambda *args, **kwargs: (b"png", 100, 100))
    manifest = maps.discover_maps(borssele_metadata())
    client = FakeClient()
    first = maps.run_extraction(manifest, tmp_path / "first.json", tmp_path / "cache", client)
    second = maps.run_extraction(manifest, tmp_path / "second.json", tmp_path / "cache", client, max_requests=0)
    assert client.calls == 1
    assert first["request_count"] == 1
    assert second["cache_hits"] == 1
    entry = second["documents"]["Borssele"]["maps"]["#/pictures/1"]
    assert entry["status"] == "cached"
    assert len(entry["link_candidates"]) == 2
    assert all(link["status"] == "candidate" for link in entry["link_candidates"])


def test_request_limits_and_manual_exclusion(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "render_map", lambda info, **kwargs: (info["caption"].encode(), 100, 100))
    manifest = maps.discover_maps({"report": {"figures": {
        "first": {"caption": "Figure 1 Map"},
        "second": {"caption": "Figure 2 Map"},
        "excluded": {"caption": "Figure 3 Map"},
    }}})
    manifest["documents"]["report"]["figures"]["excluded"]["selected"] = False
    client = FakeClient()
    result = maps.run_extraction(manifest, tmp_path / "results.json", tmp_path / "cache", client, max_requests=1)
    assert client.calls == 1
    entries = result["documents"]["report"]["maps"]
    assert entries["second"]["status"] == "deferred_request_limit"
    assert "excluded" not in entries


def test_explicitly_referenced_map_is_prioritized_over_generic_map(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "render_map", lambda info, **kwargs: (info["caption"].encode(), 100, 100))
    manifest = maps.discover_maps({"report": {"figures": {
        "regional": {"caption": "Figure 1 Regional map"},
        "alignment_map": {"caption": "Figure 2 Location map"},
        "section": {"caption": "Figure 3 Cross-section (location indicated in Figure 2)."},
    }}})
    result = maps.run_extraction(manifest, tmp_path / "output.json", tmp_path / "cache", FakeClient(), max_requests=1)
    entries = result["documents"]["report"]["maps"]
    assert entries["alignment_map"]["status"] == "extracted"
    assert entries["regional"]["status"] == "deferred_request_limit"


def test_failure_is_checkpointed_without_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "render_map", lambda *args, **kwargs: (b"png", 100, 100))
    client = FakeClient(fail=True)
    output = tmp_path / "results.json"
    result = maps.run_extraction(maps.discover_maps(borssele_metadata()), output, tmp_path / "cache", client)
    assert client.calls == 1
    assert result["request_count"] == 1
    assert json.loads(output.read_text())["documents"]["Borssele"]["maps"]["#/pictures/1"]["status"] == "error"
    assert not list((tmp_path / "cache").glob("*.json"))


def test_pickle_requires_explicit_trust(tmp_path):
    source = tmp_path / "untrusted.pkl"
    source.write_bytes(b"not a pickle")
    with pytest.raises(ValueError, match="trust-pickle"):
        maps.load_documents(source)


def test_ndjson_and_relative_image_path(tmp_path):
    source = tmp_path / "figures.ndjson"
    source.write_text(json.dumps({"report": {"map": {"caption": "Map", "image_path": "map.png"}}}) + "\n")
    documents = maps.load_documents(source)
    assert documents["report"]["figures"]["map"]["image_path"] == str((tmp_path / "map.png").resolve())


def test_manifest_rejects_truthy_string_selection(tmp_path):
    manifest = maps.discover_maps(borssele_metadata())
    manifest["documents"]["Borssele"]["figures"]["#/pictures/1"]["selected"] = "false"
    path = tmp_path / "manifest.json"
    maps.save_json(path, manifest)
    with pytest.raises(ValueError, match="selected"):
        maps.load_manifest(path)


def test_shared_map_alignments_are_linked_to_distinct_section_labels():
    manifest = maps.discover_maps(borssele_metadata())
    geometry = vision.derive_geometry(interpretation(), 100, 100)
    other = dict(geometry["alignments"][0])
    other.update({"label": "B-B'", "start_label": "B", "end_label": "B'"})
    geometry["alignments"].append(other)
    maps.link_alignment_candidates(manifest["documents"]["Borssele"], "#/pictures/1", geometry)
    first, second = geometry["alignments"]
    assert [candidate["fig_id"] for candidate in first["figure_candidates"]] == ["#/pictures/2"]
    assert [candidate["fig_id"] for candidate in second["figure_candidates"]] == ["#/pictures/3"]


@pytest.mark.parametrize("text,axis", [("NW-SE", 135), ("southeast - northwest", 135), ("NE-SW", 45), ("SW-NE", 45), ("N-E", None)])
def test_direction_axis_is_order_independent(text, axis):
    assert maps.direction_axis(text) == axis


def test_crs_units_mismatch_prevents_conversion():
    evidence = interpretation()
    evidence.crs_epsg = 4326
    result = vision.derive_geometry(evidence, 100, 100)
    assert result["georeferencing"]["status"] == "unresolved"


def test_reviewed_crs_can_enable_conversion_without_changing_raw_evidence(tmp_path, monkeypatch):
    evidence = interpretation()
    evidence.crs_epsg = None
    evidence.crs_evidence = None
    monkeypatch.setattr(vision, "render_map", lambda *args, **kwargs: (b"png", 100, 100))
    client = FakeClient()
    monkeypatch.setattr(client, "extract", lambda *args: (evidence, {"model": "test", "usage": {}}))
    manifest = maps.discover_maps(borssele_metadata())
    manifest["documents"]["Borssele"]["figures"]["#/pictures/1"]["verified_crs"] = {
        "epsg": 28992, "evidence": "Reviewed project coordinate system",
    }
    result = maps.run_extraction(manifest, tmp_path / "output.json", tmp_path / "cache", client)
    entry = result["documents"]["Borssele"]["maps"]["#/pictures/1"]
    assert entry["interpretation"]["crs_epsg"] is None
    assert entry["geometry"]["crs_epsg"] == 28992
    assert entry["geometry"]["georeferencing"]["status"] == "approximate"


def test_per_document_limit_does_not_block_next_document(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "render_map", lambda info, **kwargs: (info["caption"].encode(), 100, 100))
    manifest = maps.discover_maps({
        "first": {"figures": {"one": {"caption": "Map one"}, "two": {"caption": "Map two"}}},
        "second": {"figures": {"three": {"caption": "Map three"}}},
    })
    client = FakeClient()
    result = maps.run_extraction(manifest, tmp_path / "result.json", tmp_path / "cache", client,
                                 max_per_document=1, max_requests=2)
    assert client.calls == 2
    assert result["documents"]["first"]["maps"]["two"]["status"] == "deferred_request_limit"
    assert result["documents"]["second"]["maps"]["three"]["status"] == "extracted"


def test_invalid_model_pixels_are_not_cached(tmp_path, monkeypatch):
    evidence = interpretation()
    evidence.alignments[0].vertices[0] = [1000, 1000]
    monkeypatch.setattr(vision, "render_map", lambda *args, **kwargs: (b"png", 100, 100))
    client = FakeClient()
    monkeypatch.setattr(client, "extract", lambda *args: (evidence, {}))
    result = maps.run_extraction(maps.discover_maps(borssele_metadata()), tmp_path / "result.json", tmp_path / "cache", client)
    entry = result["documents"]["Borssele"]["maps"]["#/pictures/1"]
    assert entry["status"] == "error"
    assert "outside" in entry["error"]
    assert not list((tmp_path / "cache").glob("*.json"))


def test_explicit_manual_inclusion_and_cache_refresh(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "render_map", lambda *args, **kwargs: (b"png", 100, 100))
    manifest = maps.discover_maps({"report": {"figures": {"unnamed": {}}}})
    manifest["documents"]["report"]["figures"]["unnamed"]["selected"] = True
    client = FakeClient()
    maps.run_extraction(manifest, tmp_path / "one.json", tmp_path / "cache", client)
    maps.run_extraction(manifest, tmp_path / "two.json", tmp_path / "cache", client, refresh=True)
    assert client.calls == 2


@pytest.mark.parametrize("finish_reason,refusal", [("length", None), ("stop", "refused")])
def test_azure_incomplete_or_refused_results_are_rejected(monkeypatch, finish_reason, refusal):
    class Response:
        ok = True

        def json(self):
            return {"choices": [{"finish_reason": finish_reason, "message": {"refusal": refusal}}]}

    monkeypatch.setattr(vision.requests, "post", lambda *args, **kwargs: Response())
    client = vision.AzureMapClient("https://example.openai.azure.com", "vision", "version", api_key="test-only")
    with pytest.raises(ValueError, match="refused or did not complete"):
        client.extract(b"png", "caption", 100, 100, "prompt")


def test_config_requires_review_before_azure(tmp_path):
    with pytest.raises(ValueError, match="reviewed manifest_path"):
        maps.main(maps.RunConfig(mode="extract", manifest_path=None, output_path=tmp_path / "result.json"))
    assert not (tmp_path / "result.json").exists()


def test_no_argument_extraction_uses_repaired_manifest_and_one_request(tmp_path, monkeypatch):
    manifest_path = tmp_path / "map_candidates_repaired.json"
    maps.save_json(manifest_path, maps.discover_maps(borssele_metadata()))
    monkeypatch.setattr(maps, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(maps, "RUN_CONFIG", maps.RunConfig(mode="extract", manifest_path=manifest_path, max_requests=1, max_per_document=1))
    monkeypatch.setattr(vision, "render_map", lambda *args, **kwargs: (b"png", 100, 100))
    client = FakeClient()
    monkeypatch.setattr(vision.AzureMapClient, "from_environment", lambda **kwargs: client)
    assert maps.main() == 0
    assert client.calls == 1
    result = json.loads((tmp_path / "map_alignments.json").read_text())
    assert result["configuration"]["max_requests"] == 1
    assert result["configuration"]["max_per_document"] == 1


def test_config_rejects_overwriting_source(tmp_path):
    source = tmp_path / "manifest.json"
    with pytest.raises(ValueError, match="different files"):
        maps.main(maps.RunConfig(input_path=source, output_path=source))


def test_pickle_version_mismatch_has_actionable_error(tmp_path, monkeypatch):
    import pickle

    def incompatible(source):
        raise ModuleNotFoundError("docling_core.types.doc.common")

    monkeypatch.setattr(pickle, "load", incompatible)
    source = tmp_path / "document.pkl"
    source.write_bytes(b"test-only")
    with pytest.raises(ValueError, match="Use the environment that created this PKL"):
        maps.load_documents(source, trust_pickle=True)

# --- Generic alignment/section linking (dash figure numbers, three label styles, text mentions) ---

def test_en_dash_figure_numbers_are_captions_and_references():
    assert captions.normalize_figure_number("4\u20131") == "4-1"
    assert captions.normalize_figure_number("2.1") == "2-1"
    assert maps.figure_numbers("Figure 4\u20131 Northwest \u2013 southeast section (as indicated in Figure 2\u20131)") == ["4-1", "2-1"]
    class Page:  # base-14 PDF fonts cannot round-trip an en dash, so feed the text layout directly
        def get_text(self, *_args, **_kwargs):
            return {"blocks": [{"lines": [{"bbox": [40, 50, 300, 62], "spans": [
                {"text": "Figure 4\u20131 Geological cross section"}]}]}]}

    page = Page()
    numbers = [item["number"] for item in captions.pdf_captions(page)]
    assert "4-1" in numbers


@pytest.mark.parametrize("caption", [
    "Figure 4-1 Cross section W-E. See Figure 2-1 for the location of the section.",
    "Figure 4-1 Northwest - southeast cross section (as indicated in Figure 2-1).",
    "Figure 4-2 SW-NE section across Site S2 (location indicated in Figure 2-1)",
    "Figuur 4-1 Dwarsdoorsnede, zie Figuur 2-1 voor de ligging.",
    "Figuur 4-1 Profiel (aangegeven in Figuur 2-1)",
])
def test_location_phrases_in_english_and_dutch(caption):
    assert maps.location_targets(caption) == ["2-1"]


def _alignment(alignment_id, label=None, start=None, end=None, vertices=((10, 50), (90, 50))):
    return {"alignment_id": alignment_id, "label": label, "start_label": start, "end_label": end,
            "vertices": [list(item) for item in vertices], "direction_text": None}


def test_named_and_direction_labels_match_only_their_own_captions():
    profile_1 = _alignment("a0", "Profile 1")
    assert maps.match_alignment_label(profile_1, "Cross section W - E (Profile 1)")["strength"] == 3
    assert maps.match_alignment_label(profile_1, "Profiel 1 (zuid)")
    assert maps.match_alignment_label(profile_1, "see Profile 10") is None
    assert maps.match_alignment_label(profile_1, "Profile 1.5") is None

    site_1 = _alignment("a1", "SW-NE S1")
    site_2 = _alignment("a2", "SW-NE S2")
    plain = _alignment("a3", "NW-SE")
    caption_42 = "Figure 4-2 Southwest \u2013 northeast cross section across Site S2"
    assert maps.match_alignment_label(site_2, caption_42)["strength"] == 3
    assert maps.match_alignment_label(site_1, caption_42) is None
    assert maps.match_alignment_label(plain, "Figure 4-1 Northwest \u2013 southeast cross section")["strength"] == 2
    assert maps.match_alignment_label(plain, caption_42) is None
    assert maps.match_alignment_label(_alignment("a4", None, "A", "A'"), "section A\u2013A\u2032")


def _linking_document():
    return {"figures": {
        "map": {"caption": "Figure 2-1 Location of the site and the profiles", "references": []},
        "s1": {"caption": "Figure 4-1 Northwest \u2013 southeast cross section (as indicated in Figure 2-1)"},
        "s2": {"caption": "Figure 4-2 Southwest \u2013 northeast cross section across Site S2 (location indicated in Figure 2-1)"},
        "s5": {"caption": "Figure 4-5 SW-NE cross section across Site S1 (location indicated in Figure 2-1)"},
        "model": {"caption": "Figure 5-1 Model cross section similar as Figure 4-1"},
    }}


def test_caption_reference_fallback_and_direction_qualifier_linking():
    geometry = {"alignments": [
        _alignment("a0", "NW-SE"), _alignment("a1", "SW-NE S2"), _alignment("a2", "SW-NE S1"),
    ]}
    maps.link_alignment_candidates(_linking_document(), "map", geometry, page_texts=())
    linked = [[item["fig_id"] for item in alignment["figure_candidates"] if item["label_match"]]
              for alignment in geometry["alignments"]]
    assert linked == [["s1"], ["s2"], ["s5"]]
    first = geometry["alignments"][0]["figure_candidates"][0]
    assert "explicit_location_reference_to_map" in first["reasons"]
    assert all(item["fig_id"] != "model" for alignment in geometry["alignments"]
               for item in alignment["figure_candidates"])


def test_text_mentions_give_direction_but_never_create_candidates():
    document = {"figures": {
        "map": {"caption": "Figure 2-1 Overview of the site", "references": []},
        "s1": {"caption": "Figure 4-1 Geological cross section W-E. See Figure 2-1 for the location."},
        "s2": {"caption": "Figure 4-2 Geological cross section S-N. See Figure 2-1 for the location."},
        "model": {"caption": "Figure 5-1 Model cross section"},
    }}
    profile_1 = _alignment("a0", "Profile 1", vertices=((50, 10), (50, 90)))
    geometry = {"alignments": [profile_1]}
    pages = ("5.2.1 Cross section W - E (Profile 1), see Figure 5-1",)
    maps.link_alignment_candidates(document, "map", geometry, page_texts=pages)
    assert profile_1["direction_axis"] == {"degrees": 90, "source": "text_mentions"}
    candidates = {item["fig_id"]: item for item in profile_1["figure_candidates"]}
    assert set(candidates) == {"s1", "s2"}
    assert candidates["s2"]["direction_conflict"] is True
    assert profile_1["figure_candidates"][0]["fig_id"] == "s1"


def test_merge_manifest_keeps_other_documents_and_verified_crs():
    existing = {"created_at": "old", "documents": {
        "Borssele": {"figures": {"m": {"selected": True}}},
        "Sloehaven": {"figures": {"m": {"selected": True, "verified_crs": {"epsg": 28992}}}},
    }}
    fresh = {"created_at": "new", "documents": {"Sloehaven": {"figures": {
        "m": {"selected": True}, "n": {"selected": False},
    }}}}
    merged = maps.merge_manifest(existing, fresh)
    assert merged["documents"]["Borssele"] == existing["documents"]["Borssele"]
    assert merged["documents"]["Sloehaven"]["figures"]["m"]["verified_crs"] == {"epsg": 28992}
    assert "n" in merged["documents"]["Sloehaven"]["figures"]
    assert "verified_crs" not in existing["documents"]["Borssele"]["figures"]["m"]
    assert maps.document_matches("11209639-013-GEO-0002 Sloehaven", ["sloehaven"])
    assert not maps.document_matches("Borssele", ["Sloehaven"])


def test_extraction_document_filter_keeps_other_documents(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "render_map", lambda *args, **kwargs: (b"png", 100, 100))
    output = tmp_path / "results.json"
    output.write_text(json.dumps({"documents": {"Other": {"maps": {"x": {"status": "cached"}}}}}), encoding="utf-8")
    manifest = maps.discover_maps(borssele_metadata())
    result = maps.run_extraction(manifest, output, tmp_path / "cache", FakeClient(), documents=("borssele",))
    assert set(result["documents"]) == {"Other", "Borssele"}
    assert json.loads(output.read_text(encoding="utf-8"))["documents"]["Other"] == {"maps": {"x": {"status": "cached"}}}

def _ticks(xs=((10, 1000), (50, 2000), (90, 3000)), ys=((10, 9000), (50, 8000), (90, 7000))):
    return [vision.AxisTick(axis="x", pixel=p, value=v, evidence=str(v)) for p, v in xs] + [
        vision.AxisTick(axis="y", pixel=p, value=v, evidence=str(v)) for p, v in ys]


def test_axis_ticks_synthesise_corner_anchors():
    anchors, report = vision.anchors_from_axis_ticks(_ticks(), 100, 100)
    assert report["status"] == "derived" and len(anchors) == 4
    corners = {tuple(a.pixel): tuple(a.coordinate) for a in anchors}
    assert corners[(10, 10)] == pytest.approx((1000, 9000))
    assert corners[(90, 90)] == pytest.approx((3000, 7000))
    assert report["x_metres_per_pixel"] == pytest.approx(25)


@pytest.mark.parametrize("ticks, reason", [
    (_ticks(xs=((10, 1000),)), "Fewer than two"),
    (_ticks(ys=((10, 7000), (90, 9000))), "wrong way"),
    (_ticks(xs=((10, 1000), (30, 2000), (90, 3000))), "evenly spaced"),
    (_ticks(xs=((10, 1000), (15, 2000))), "span too little"),
])
def test_axis_ticks_reject_unreliable_readings(ticks, reason):
    anchors, report = vision.anchors_from_axis_ticks(ticks, 100, 100)
    assert anchors is None and reason in report["reason"]


class TickClient(FakeClient):
    def __init__(self):
        super().__init__()
        self.tick_calls = 0

    def extract(self, image, caption, width, height, prompt):
        self.calls += 1
        return interpretation().model_copy(update={"anchors": []}), {"model": "test"}

    def read_axis_ticks(self, image, caption, width, height, prompt):
        self.tick_calls += 1
        return vision.MapAxisTicks(axis_ticks=_ticks(), ambiguities=[]), {"model": "test"}


def test_extraction_georeferences_from_axis_ticks_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "render_map", lambda *args, **kwargs: (b"png", 100, 100))
    manifest = maps.discover_maps(borssele_metadata())
    client = TickClient()
    first = maps.run_extraction(manifest, tmp_path / "one.json", tmp_path / "cache", client)
    second = maps.run_extraction(manifest, tmp_path / "two.json", tmp_path / "cache", client, max_requests=0)
    assert client.calls == 1 and client.tick_calls == 1 and first["request_count"] == 2
    entry = second["documents"]["Borssele"]["maps"]["#/pictures/1"]
    assert entry["axis_tick_georeference"]["status"] == "derived"
    assert entry["axis_tick_georeference"]["cache_hit"] is True
    assert len(entry["interpretation"]["anchors"]) == 4


def test_extraction_skips_tick_read_when_grid_anchors_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "render_map", lambda *args, **kwargs: (b"png", 100, 100))
    client = TickClient()
    client.extract = lambda *args: (interpretation(), {"model": "test"})
    result = maps.run_extraction(maps.discover_maps(borssele_metadata()), tmp_path / "r.json", tmp_path / "cache", client)
    assert client.tick_calls == 0
    assert "axis_tick_georeference" not in result["documents"]["Borssele"]["maps"]["#/pictures/1"]
