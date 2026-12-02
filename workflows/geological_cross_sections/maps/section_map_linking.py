"""Trained cross-section classification and evidence-backed map relationships."""

import pathlib as _pl
import sys as _sys

_XS = _pl.Path(__file__).resolve().parents[1]
_sys.path.extend(str(p) for p in (_XS, *_XS.iterdir()) if p.is_dir() and p.name != "__pycache__" and str(p) not in _sys.path)
import hashlib
import importlib
import io
import json
import pathlib


class SectionLinkBudgetExceeded(RuntimeError):
    pass


def evidence_cache_key(stage, images, context):
    digest = hashlib.sha256(json.dumps({"stage": stage, "context": context}, sort_keys=True).encode("utf-8"))
    for image in images:
        digest.update(len(image).to_bytes(8, "big"))
        digest.update(image)
    return digest.hexdigest()


class TrainedSectionClassifier:
    def __init__(self, checkpoint_path, base_url, model_name, cache_dir, save_json,
                 threshold=0.55, high_threshold=0.85, max_llm_calls=4):
        self.checkpoint_path = pathlib.Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"DINO checkpoint not found: {self.checkpoint_path}")
        self.base_url = base_url
        self.model_name = model_name
        self.cache_dir = pathlib.Path(cache_dir)
        self.save_json = save_json
        self.threshold = threshold
        self.high_threshold = high_threshold
        self.max_llm_calls = max_llm_calls
        self.llm_calls = 0
        self.inference_count = 0
        self.cache_hits = 0
        self.bundle = None
        self.classifier = None
        self.llm = None
        self._identity = None
        if not 0 <= threshold <= high_threshold <= 1 or max_llm_calls < 0:
            raise ValueError("Invalid classifier thresholds or text-LLM call limit")

    def identity(self):
        if self._identity is None:
            digest = hashlib.sha256()
            with self.checkpoint_path.open("rb") as checkpoint:
                for block in iter(lambda: checkpoint.read(1024 * 1024), b""):
                    digest.update(block)
            directory = pathlib.Path(__file__).resolve().parents[1]
            source_files = [directory / "database" / "collect_cross_section_figures.py", directory / "database" / "dino_geo_inference.py",
                            directory / "database" / "figure_filters.py", directory / "prompts" / "cross_section_prompts.py",
                            directory / "prompts" / "stability_keywords.txt", directory / "prompts" / "stability_software.txt"]
            source_hash = hashlib.sha256(b"".join(path.read_bytes() for path in source_files)).hexdigest()
            self._identity = {"checkpoint_sha256": digest.hexdigest(), "classifier_sha256": source_hash,
                              "threshold": self.threshold, "high_threshold": self.high_threshold,
                              "text_llm": self.model_name, "text_llm_url": self.base_url}
        return self._identity

    def _load(self):
        if self.bundle is not None:
            return
        prefix = f"{__package__}." if __package__ else ""
        self.classifier = importlib.import_module(prefix + "collect_cross_section_figures")
        if not self.classifier._DINO_AVAILABLE:
            raise RuntimeError("DINO dependencies unavailable; classification remains unresolved")
        self.bundle = self.classifier.load_dino_geo_classifier(str(self.checkpoint_path))
        underlying = self.classifier.DeltaresOllamaLLM(base_url=self.base_url, model_name=self.model_name)
        owner = self

        class CountedLLM:
            def _generate(self, *args, **kwargs):
                if owner.llm_calls >= owner.max_llm_calls:
                    raise RuntimeError("Classifier text-LLM request limit reached")
                owner.llm_calls += 1
                return underlying._generate(*args, **kwargs)

        self.llm = CountedLLM()

    def classify(self, fig_info, image_bytes):
        if __package__:
            from .figure_filters import is_stability_figure
        else:
            from figure_filters import is_stability_figure

        if is_stability_figure(fig_info):
            return {"status": "rejected", "accepted": False, "reason": "stability_model_exclusion"}
        identity = self.identity()
        context = {"classifier": identity, "caption": fig_info.get("caption"),
                   "annotation": fig_info.get("annotation"), "annotation_json": fig_info.get("annotation_json")}
        key = evidence_cache_key("trained_section_v1", [image_bytes], context)
        cache_path = self.cache_dir / f"classification_{key}.json"
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("cache_key") != key:
                raise ValueError("Classification cache identity mismatch")
            self.cache_hits += 1
            return {**cached["result"], "cache_hit": True}
        evidence = {"classifier_identity": identity, "cache_key": key}
        try:
            self._load()
            self.inference_count += 1
            accepted = self.classifier.is_figure_a_cross_section(
                fig_info, self.llm, dino_bundle=self.bundle, dino_threshold=self.threshold,
                dino_high_threshold=self.high_threshold, logging=True, classification_evidence=evidence,
            )
            if (evidence.get("dino") or {}).get("error"):
                raise RuntimeError(evidence["dino"]["error"])
            evidence.update({"accepted": bool(accepted), "status": "accepted" if accepted else "rejected"})
            self.save_json(cache_path, {"cache_key": key, "result": evidence})
        except Exception as error:
            evidence.update({"accepted": False, "status": "unresolved", "error": str(error)})
        return evidence

    def statistics(self):
        return {"inference_count": self.inference_count, "cache_hits": self.cache_hits,
                "text_llm_requests": self.llm_calls, "text_llm_limit": self.max_llm_calls}


def assign_section_locations(relationships, geometry, accepted_ids, map_id):
    alignments = {item["alignment_id"]: item for item in geometry["alignments"]}
    decisions = {}
    for relation in relationships.figures:
        if relation.fig_id not in accepted_ids or relation.fig_id in decisions:
            raise ValueError("Relationship response contains an unknown or duplicate figure ID")
        if relation.status == "matched_alignment":
            if relation.alignment_id not in alignments:
                raise ValueError("Relationship response refers to an unknown alignment")
        elif relation.alignment_id is not None:
            raise ValueError("Only matched_alignment can carry an alignment ID")
        decisions[relation.fig_id] = relation
    locations = {}
    for fig_id in accepted_ids:
        relation = decisions.get(fig_id)
        entry = {"source_map_id": map_id, "status": "unresolved", "section_geometry": None,
                 "search_area": None, "relationship": relation.model_dump(mode="json") if relation else None,
                 "review_required": True}
        if relation is None:
            entry["reason"] = "No decision returned for the supplied figure"
        elif relation.status == "unrelated":
            entry["status"] = "unrelated"
        elif relation.status in {"matched_alignment", "map_context_only"} and relation.evidence:
            if relation.status == "matched_alignment" and relation.ambiguities:
                entry["reason"] = "Alignment match contains unresolved ambiguities"
                locations[fig_id] = entry
                continue
            entry["status"] = "relationship_verified"
            alignment = alignments.get(relation.alignment_id)
            if alignment and alignment.get("coordinates"):
                entry["section_geometry"] = {
                    "alignment_id": relation.alignment_id, "coordinates": alignment["coordinates"],
                    "bounds": alignment["bounds"], "bounds_scope": alignment["bounds_scope"],
                    "trace_status": alignment["trace_status"], "crs_epsg": geometry["crs_epsg"],
                    "accuracy": "approximate",
                }
            elif geometry.get("map_extent", {}).get("bounds"):
                entry["search_area"] = {
                    "bounds": geometry["map_extent"]["bounds"],
                    "footprint": geometry["map_extent"]["footprint"], "crs_epsg": geometry["crs_epsg"],
                    "scope": "map_coverage_not_section_geometry", "accuracy": "approximate",
                }
            else:
                entry["reason"] = "Relationship verified, geographic coordinates unresolved"
        locations[fig_id] = entry
    return locations


def verify_map_sections(document, map_id, entry, map_image, classifier, cache_dir, save_json,
                        request_links, checkpoint, max_candidates=6, max_image_pixels=12_000_000,
                        section_dpi=150, refresh=False):
    if __package__:
        from . import map_alignment_vlm as vision
    else:
        import map_alignment_vlm as vision

    if max_candidates < 1 or max_image_pixels < 1:
        raise ValueError("Section candidate and image limits must be positive")
    report = {"status": "pending", "sections": {}, "map_relevant": None}
    entry["section_verification"] = report
    if not entry["interpretation"]["is_location_map"]:
        report.update({"status": "not_a_map", "map_relevant": False})
        return report
    candidates = list(dict.fromkeys([
        reference["fig_id"] for reference in document["figures"][map_id].get("references", [])
        if reference.get("fig_id") and reference["fig_id"] != map_id
    ] + [candidate["fig_id"] for alignment in entry["geometry"]["alignments"]
         for candidate in alignment.get("figure_candidates", [])]))
    if not candidates:
        report["status"] = "no_related_candidates"
        return report
    if classifier is None:
        report["status"] = "classifier_not_configured"
        return report
    sections = []
    pixel_count = entry["image"]["width"] * entry["image"]["height"]
    for index, fig_id in enumerate(candidates):
        section = {"status": "pending", "source": document["figures"].get(fig_id)}
        report["sections"][fig_id] = section
        if index >= max_candidates:
            section["status"] = "deferred_candidate_limit"
            continue
        try:
            if section["source"] is None:
                raise ValueError("Candidate figure metadata missing")
            image, width, height = vision.render_map(section["source"], dpi=section_dpi)
            if pixel_count + width * height > max_image_pixels:
                section["status"] = "deferred_image_limit"
                continue
            classification = classifier.classify(section["source"], image)
            section["classification"] = classification
            section["status"] = classification["status"]
            if classification["status"] != "accepted":
                continue
            pixel_count += width * height
            sections.append({"fig_id": fig_id, "caption": section["source"].get("caption") or "",
                             "width": width, "height": height, "image": image})
            image_path = pathlib.Path(entry["image"]["path"]).parent / f"section_{hashlib.sha256(fig_id.encode()).hexdigest()[:20]}.png"
            image_path.write_bytes(image)
            section["image_path"] = str(image_path)
        except Exception as error:
            section.update({"status": "unresolved", "error": str(error)})
        finally:
            checkpoint()
    report["classifier_statistics"] = classifier.statistics()
    if not sections:
        report["status"] = "no_accepted_sections"
        if all(item["status"] == "rejected" for item in report["sections"].values()):
            report["map_relevant"] = False
        return report
    prompt = vision.LINK_PROMPT_PATH.read_text(encoding="utf-8")
    context = {
        "map_id": map_id, "caption": entry["source"]["caption"],
        "alignments": [{key: value for key, value in item.items() if key != "figure_candidates"}
                       for item in entry["geometry"]["alignments"]],
        "references": entry["source"].get("references", []),
    }
    identity = {"map_context": context, "sections": [{key: value for key, value in item.items() if key != "image"} for item in sections],
                "classification": {item["fig_id"]: report["sections"][item["fig_id"]]["classification"].get("classifier_identity") for item in sections},
                "prompt": prompt, "schema": vision.MapSectionRelationships.model_json_schema(),
                "azure": entry["azure_identity"]}
    key = evidence_cache_key("map_section_link_v1", [map_image] + [section["image"] for section in sections], identity)
    cache_path = pathlib.Path(cache_dir) / f"relationships_{key}.json"
    try:
        if cache_path.is_file() and not refresh:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("cache_key") != key:
                raise ValueError("Relationship cache identity mismatch")
            relationships = vision.MapSectionRelationships.model_validate(cached["relationships"])
            metadata = cached["response_metadata"]
            report["cache_hit"] = True
        else:
            relationships, metadata = request_links(map_image, context, sections, prompt)
            report["cache_hit"] = False
        locations = assign_section_locations(relationships, entry["geometry"], [section["fig_id"] for section in sections], map_id)
        if not report["cache_hit"]:
            save_json(cache_path, {"cache_key": key, "relationships": relationships.model_dump(mode="json"), "response_metadata": metadata})
        for fig_id, location in locations.items():
            report["sections"][fig_id].update({"status": location["status"], "location": location})
        report.update({"status": "verified", "response_metadata": metadata, "cache_key": key})
        if any(location["status"] == "relationship_verified" for location in locations.values()):
            report["map_relevant"] = True
        elif all(item["status"] in {"rejected", "unrelated"} for item in report["sections"].values()):
            report["map_relevant"] = False
    except SectionLinkBudgetExceeded:
        report["status"] = "deferred_request_limit"
    except Exception as error:
        report.update({"status": "unresolved", "error": str(error)})
    checkpoint()
    return report


def save_map_overlay(image_bytes, interpretation, output_path):
    from PIL import Image, ImageDraw

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    drawing = ImageDraw.Draw(image)
    if interpretation.map_frame:
        drawing.rectangle(interpretation.map_frame, outline="cyan", width=3)
    colors = ["red", "blue", "magenta", "green"]
    for index, alignment in enumerate(interpretation.alignments):
        points = [tuple(point) for point in alignment.vertices]
        color = colors[index % len(colors)]
        drawing.line(points, fill=color, width=3)
        label = (alignment.label or f"alignment_{index}").encode("ascii", errors="replace").decode("ascii")
        drawing.text(points[0], label, fill=color, stroke_width=1, stroke_fill="white")
    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)