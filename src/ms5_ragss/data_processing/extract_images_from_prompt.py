# filter_geology.py
from pathlib import Path
import torch
import clip
from PIL import Image
import numpy as np



def sort_files_relevant_to_topic(source_folder, text_prompts, threshold=0.28):
    """
    Sort files in the source folder based on their relevance to the given text prompts.
    Files that have a similarity score above the threshold will be copied to the output folder.
    In this case we use CLIP (https://github.com/openai/CLIP) to compare images against text prompts.

    :param source_folder: Path to the folder containing source files.
    :param output_folder: Path to the folder where relevant files will be copied.
    :param text_prompts: List of text prompts to compare against.
    :param threshold: Similarity score threshold for relevance.
    """

    source = Path(source_folder)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    relevant_images = {}

    with torch.no_grad():
        tokens = clip.tokenize(text_prompts).to(device)
        text_embeds = model.encode_text(tokens)
        text_embeds /= text_embeds.norm(dim=-1, keepdim=True)

    # Walk through the source folder
    allowed_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    for img_path in source.rglob("*"):
        
        if not img_path.is_file(): 
            continue
        if img_path.suffix.lower() not in allowed_exts:
            continue

        # Embed this image
        img = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            img_embed = model.encode_image(img)
            img_embed /= img_embed.norm(dim=-1, keepdim=True)

        sims = (img_embed @ text_embeds.T).squeeze(0).cpu().numpy()
        if np.any(sims >= threshold):
            relevant_images[img_path] = sims
    return relevant_images

if __name__ == "__main__":
    source_folder = "P:/11211476-ragss/database"
    text_prompts = [
        "2D geological schematic",
        "geology cross-section diagram",
        "stratigraphic column drawing",
        "rock layer sketch, black and white",
        "geological map, line drawing"
    ]
    threshold = 0.28

    relevant_images = sort_files_relevant_to_topic(source_folder, text_prompts, threshold)
    # save as json
    import json
    output_file = "relevant_images.json"
    with open(output_file, "w") as f:
        json.dump({str(k): v.tolist() for k, v in relevant_images.items()}, f, indent=4)