import pathlib

import platform

import tempfile

import torch

import torch.nn as nn

from PIL import Image

from torchvision import transforms

from ms5_ragss.data_processing.images import extract_figure_from_bbox

DEFAULT_DINO_CLASSES = [
    "boreholes",
    "geological_sections",
    "maps",
    "other",
    "seismic_sections",
]

class DinoGeoClassifier(nn.Module):
    """Inference architecture matching retrain_dino.py."""

    def __init__(self, model_name: str, num_classes: int):
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", model_name)
        embed_dim = self.backbone.embed_dim
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)

def get_inference_transform(image_size=224):

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

def load_dino_geo_classifier(
    checkpoint_path="best_dino_geo.pth", model_name="dinov2_vitb14"
):
    """Load DINO geological-figure classifier checkpoint for inference."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "config" in checkpoint:

        model_name = checkpoint["config"].get("model_name", model_name)
    class_to_idx = None
    if isinstance(checkpoint, dict):

        class_to_idx = checkpoint.get("class_to_idx")
    if not class_to_idx:

        class_to_idx = {name: i for i, name in enumerate(DEFAULT_DINO_CLASSES)}
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    num_classes = len(class_to_idx)
    model = DinoGeoClassifier(model_name=model_name, num_classes=num_classes)
    state_dict = checkpoint
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

        state_dict = checkpoint["model_state_dict"]
    model.load_state_dict(state_dict, strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return {
        "model": model,
        "device": device,
        "transform": get_inference_transform(image_size=224),
        "idx_to_class": idx_to_class,
    }

def resolve_document_location(fig_info):
    """Build a local PDF path from metadata fields used in this workflow."""
    document_location = fig_info["document_location"]
    if document_location == "None":

        pkl_file = fig_info["pkl_file"]
        pkl_file = pkl_file.replace("converted_docs_new_vllm_prompt", "")
        document_location = pkl_file.replace(".pkl", ".pdf")
    if platform.system() == "Windows":

        return document_location.replace("/p/", "P:/").replace("\\", "/")
    # Linux/cluster: convert Windows P: drive paths back to /p/ mount

    return (
        document_location.replace("P:\\", "/p/")
        .replace("P:/", "/p/")
        .replace("\\", "/")
    )

@torch.no_grad()
def is_geological_cross_section_dino(fig_info, dino_bundle, threshold=0.55):
    """Use the highest geological-section score across four right-angle rotations."""
    tmp_path = None
    try:

        document_location = resolve_document_location(fig_info)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:

            tmp_path = tmp_file.name
        page_no = fig_info.get("page_no_0based", fig_info.get("page_no", 0))
        extract_figure_from_bbox(
            document_location,
            page_no,
            fig_info["bbox"],
            tmp_path,
        )
        with Image.open(tmp_path) as source:
            image = source.convert("RGB")
        rotations = (0, 90, 180, 270)
        tensor = torch.stack([
            dino_bundle["transform"](image.rotate(angle, expand=True))
            for angle in rotations
        ]).to(dino_bundle["device"])
        logits = dino_bundle["model"](tensor)
        rotation_probs = torch.softmax(logits, dim=1).cpu()
        idx_to_class = dino_bundle["idx_to_class"]
        geo_idx = None
        for idx, class_name in idx_to_class.items():

            if class_name == "geological_sections":

                geo_idx = idx
                break
        best_rotation_index = int(torch.argmax(rotation_probs[:, geo_idx]).item()) if geo_idx is not None else 0
        probs = rotation_probs[best_rotation_index]
        predicted_idx = int(torch.argmax(probs).item())
        predicted_class = idx_to_class.get(predicted_idx, str(predicted_idx))
        geological_prob = float(probs[geo_idx].item()) if geo_idx is not None else 0.0
        rotation_results = []
        for angle, scores in zip(rotations, rotation_probs):
            class_index = int(torch.argmax(scores).item())
            rotation_results.append({
                "rotation_degrees": angle,
                "predicted_class": idx_to_class.get(class_index, str(class_index)),
                "predicted_prob": float(scores[class_index].item()),
                "geological_prob": float(scores[geo_idx].item()) if geo_idx is not None else 0.0,
            })
        is_geo = geological_prob >= threshold
        return {
            "is_geo": is_geo,
            "predicted_class": predicted_class,
            "predicted_prob": float(probs[predicted_idx].item()),
            "geological_prob": geological_prob,
            "rotation_degrees": rotations[best_rotation_index],
            "rotation_direction": "counterclockwise",
            "rotation_results": rotation_results,
        }
    except Exception as exc:

        return {
            "is_geo": False,
            "predicted_class": None,
            "predicted_prob": 0.0,
            "geological_prob": 0.0,
            "error": str(exc),
        }
    finally:

        if tmp_path:

            pathlib.Path(tmp_path).unlink(missing_ok=True)
