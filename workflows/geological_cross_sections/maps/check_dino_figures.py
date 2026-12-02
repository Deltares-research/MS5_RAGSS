"""Inspect DINO crops and rotation sensitivity; no Azure or text-LLM calls.

Edit CONFIG below, then run this file directly. The existing DINO loader may
fetch its backbone code through torch.hub if it is not already cached.
"""

import pathlib as _pl
import sys as _sys

_XS = _pl.Path(__file__).resolve().parents[1]
_sys.path.extend(str(p) for p in (_XS, *_XS.iterdir()) if p.is_dir() and p.name != "__pycache__" and str(p) not in _sys.path)
import json
import pathlib
import platform
from dataclasses import dataclass
from datetime import datetime, timezone


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]


@dataclass
class DiagnosticConfig:
    manifest_path: pathlib.Path = PROJECT_ROOT / "map_candidates_repaired.json"
    document_name_contains: str = "Borssele"
    figure_numbers: tuple[str, ...] = ("2-1", "4-1", "4-2")
    model_path: pathlib.Path = pathlib.Path(
        r"P:\11212711-ragsms5\dino_classifier\trained_dino_classifier\best_dino_geo.pth"
        if platform.system() == "Windows" else "/p/11212711-ragsms5/dino_classifier/trained_dino_classifier/best_dino_geo.pth"
    )
    output_dir: pathlib.Path = PROJECT_ROOT / "dino_figure_diagnostics"
    rotations: tuple[int, ...] = (0, 90, 180, 270)
    threshold: float = 0.55
    high_threshold: float = 0.85
    crop_dpi: int = 300


CONFIG = DiagnosticConfig()


def predict_rotations(image, bundle, config):
    import torch

    rotated_images = [image.rotate(angle, expand=True) for angle in config.rotations]
    inputs = torch.stack([bundle["transform"](rotated) for rotated in rotated_images]).to(bundle["device"])
    with torch.inference_mode():
        probabilities = torch.softmax(bundle["model"](inputs), dim=1).cpu()
    results = []
    for angle, scores in zip(config.rotations, probabilities):
        class_probabilities = {bundle["idx_to_class"].get(index, str(index)): float(score)
                               for index, score in enumerate(scores)}
        predicted_class = max(class_probabilities, key=class_probabilities.get)
        geological_probability = class_probabilities.get("geological_sections", 0.0)
        results.append({
            "rotation_counterclockwise_degrees": angle,
            "predicted_class": predicted_class,
            "predicted_probability": class_probabilities[predicted_class],
            "geological_probability": geological_probability,
            "passes_dino_threshold": geological_probability >= config.threshold,
            "passes_high_threshold": geological_probability >= config.high_threshold,
            "class_probabilities": class_probabilities,
        })
    return rotated_images, results


def save_comparison(images, results, bundle, title, output_path):
    from PIL import Image, ImageDraw, ImageOps

    tile_width = 300
    canvas = Image.new("RGB", (tile_width * len(images), 620), "white")
    drawing = ImageDraw.Draw(canvas)
    drawing.text((10, 8), title.encode("ascii", "replace").decode("ascii"), fill="black")
    for index, (image, result) in enumerate(zip(images, results)):
        left = index * tile_width
        preview = ImageOps.contain(image, (280, 240))
        canvas.paste(preview, (left + (tile_width - preview.width) // 2, 48 + (240 - preview.height) // 2))
        model_preview = bundle["transform"].transforms[0](image)
        model_preview = ImageOps.contain(model_preview, (224, 224))
        canvas.paste(model_preview, (left + (tile_width - model_preview.width) // 2, 322))
        drawing.text((left + 10, 30), f"{result['rotation_counterclockwise_degrees']} deg counterclockwise", fill="black")
        drawing.text((left + 10, 302), "Model resize before normalization", fill="black")
        drawing.text((left + 10, 558), result["predicted_class"], fill="black")
        drawing.text((left + 10, 578), f"Geological: {result['geological_probability']:.4f}",
                     fill="green" if result["passes_dino_threshold"] else "red")
        drawing.text((left + 10, 598), "DINO pass" if result["passes_dino_threshold"] else "DINO reject", fill="black")
    canvas.save(output_path)


def main(config=None):
    config = CONFIG if config is None else config
    if not config.rotations:
        raise ValueError("Configure at least one rotation")
    if not 0 <= config.threshold <= config.high_threshold <= 1:
        raise ValueError("Invalid DINO thresholds")
    if __package__:
        from .dino_geo_inference import load_dino_geo_classifier, resolve_document_location
        from .extract_map_alignments import load_manifest, save_json
    else:
        from dino_geo_inference import load_dino_geo_classifier, resolve_document_location
        from extract_map_alignments import load_manifest, save_json
    from ms5_ragss.data_processing.images import extract_figure_from_bbox
    from PIL import Image

    manifest = load_manifest(config.manifest_path)
    documents = [(name, document) for name, document in manifest["documents"].items()
                 if config.document_name_contains.casefold() in name.casefold()]
    if len(documents) != 1:
        raise ValueError(f"Expected one matching document, found {len(documents)}; adjust document_name_contains")
    doc_name, document = documents[0]
    selected = []
    for number in config.figure_numbers:
        matches = [(fig_id, info) for fig_id, info in document["figures"].items()
                   if number in info.get("figure_numbers", [])]
        if len(matches) != 1:
            raise ValueError(f"Figure {number}: expected one match, found {len(matches)}")
        selected.append((number, *matches[0]))
    if not config.model_path.is_file():
        raise FileNotFoundError(f"DINO checkpoint not found: {config.model_path}")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    print("Loading DINO once. No Azure or text-LLM requests will be made.")
    bundle = load_dino_geo_classifier(str(config.model_path))
    result = {"created_at": datetime.now(timezone.utc).isoformat(), "document": doc_name,
              "model_path": str(config.model_path), "device": str(bundle["device"]),
              "threshold": config.threshold, "high_threshold": config.high_threshold,
              "crop_dpi": config.crop_dpi, "rotation_policy": "diagnostic_only_no_pipeline_override", "figures": {}}
    results_path = config.output_dir / "results.json"
    for number, fig_id, info in selected:
        stem = "figure_" + number.replace("-", "_").replace(".", "_")
        crop_path = config.output_dir / f"{stem}_original.png"
        comparison_path = config.output_dir / f"{stem}_rotations.png"
        extract_figure_from_bbox(resolve_document_location(info), info["page_no_0based"], info["bbox"], str(crop_path), dpi=config.crop_dpi)
        with Image.open(crop_path) as source:
            image = source.convert("RGB")
        rotated_images, predictions = predict_rotations(image, bundle, config)
        save_comparison(rotated_images, predictions, bundle, f"Figure {number} | {fig_id}", comparison_path)
        result["figures"][fig_id] = {
            "figure_number": number, "caption": info.get("caption"), "source": info,
            "original_image_size": list(image.size), "original_image": str(crop_path),
            "comparison_image": str(comparison_path), "predictions": predictions,
        }
        save_json(results_path, result)
        for prediction in predictions:
            print(f"Figure {number:>3} | {prediction['rotation_counterclockwise_degrees']:>3} deg | "
                  f"{prediction['predicted_class']:<22} | geological={prediction['geological_probability']:.4f} | "
                  f"pass={prediction['passes_dino_threshold']}")
    print(f"Saved crops, rotation comparisons and all class probabilities to {config.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())