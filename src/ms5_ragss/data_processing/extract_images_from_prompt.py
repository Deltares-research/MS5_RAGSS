# filter_geology.py
from pathlib import Path
import torch
import clip
from PIL import Image
import numpy as np
import random
import json
import os
import matplotlib.pyplot as plt
from transformers import BlipProcessor, BlipForConditionalGeneration
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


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
    image_paths = list(source.rglob("*.jpeg"))
    for img_path in image_paths:
        # Embed this image
        img = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            img_embed = model.encode_image(img)
            img_embed /= img_embed.norm(dim=-1, keepdim=True)

        sims = (img_embed @ text_embeds.T).squeeze(0).cpu().numpy()
        if np.any(sims >= threshold):
            relevant_images[img_path] = sims
    return relevant_images


def sort_files_relevant_to_topic_hf(source_folder, target_descriptions, threshold=0.3, 
                                   caption_model="Salesforce/blip-image-captioning-base",
                                   embedding_model="all-MiniLM-L6-v2", 
                                   save_caption_db=True, 
                                   caption_db_file="image_captions_db.json"):
    """
    Alternative approach using Hugging Face models for image captioning and text similarity.
    
    1. Generate captions for all images using BLIP
    2. Create embeddings for captions and target descriptions using sentence transformers
    3. Compare similarity between image captions and geological cross-section descriptions
    
    :param source_folder: Path to the folder containing source files.
    :param target_descriptions: List of text descriptions to compare against (e.g., geological terms).
    :param threshold: Similarity score threshold for relevance.
    :param caption_model: Hugging Face model for image captioning.
    :param embedding_model: Sentence transformer model for text embeddings.
    :param save_caption_db: Whether to save the caption database.
    :param caption_db_file: File to save the caption database.
    :return: Dictionary of relevant images with their paths, captions, and similarity scores.
    """
    
    source = Path(source_folder)
    
    # Initialize models
    print("Loading image captioning model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = BlipProcessor.from_pretrained(caption_model, use_fast=True)
    caption_model_instance = BlipForConditionalGeneration.from_pretrained(caption_model).to(device)
    
    print("Loading sentence transformer model...")
    sentence_model = SentenceTransformer(embedding_model)
    
    # Create caption database
    image_caption_db = {}
    
    # Walk through the source folder and generate captions
    image_paths = list(source.rglob("*.jpeg")) + list(source.rglob("*.jpg")) + list(source.rglob("*.png"))
    print(f"Processing {len(image_paths)} images for captioning...")
    
    for i, img_path in enumerate(image_paths[:100]):
        print(f"Processing image {i+1}/{len(image_paths)}")
        
        try:
            # Load and preprocess image
            image = Image.open(img_path).convert("RGB")
            inputs = processor(image, return_tensors="pt").to(device)
            
            # Generate caption
            with torch.no_grad():
                out = caption_model_instance.generate(**inputs, max_length=50, num_beams=5)
                caption = processor.decode(out[0], skip_special_tokens=True)
            
            image_caption_db[str(img_path)] = {
                "caption": caption,
                "path": str(img_path)
            }
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    # Save caption database if requested
    if save_caption_db:
        print(f"Saving caption database to {caption_db_file}")
        with open(caption_db_file, 'w') as f:
            json.dump(image_caption_db, f, indent=4)
    
    # Create embeddings for target descriptions
    print("Creating embeddings for target descriptions...")
    target_embeddings = sentence_model.encode(target_descriptions)
    
    # Create embeddings for all captions
    print("Creating embeddings for image captions...")
    captions = [data["caption"] for data in image_caption_db.values()]
    caption_embeddings = sentence_model.encode(captions)
    
    # Calculate similarities
    print("Calculating similarities...")
    relevant_images = {}
    
    for i, (img_path, img_data) in enumerate(image_caption_db.items()):
        caption_embedding = caption_embeddings[i].reshape(1, -1)
        similarities = cosine_similarity(caption_embedding, target_embeddings)[0]
        
        # Check if any similarity exceeds threshold
        if np.any(similarities >= threshold):
            relevant_images[img_path] = {
                "caption": img_data["caption"],
                "similarities": similarities.tolist(),
                "max_similarity": float(np.max(similarities)),
                "best_match_idx": int(np.argmax(similarities)),
                "best_match_description": target_descriptions[np.argmax(similarities)]
            }
    
    print(f"Found {len(relevant_images)} relevant images above threshold {threshold}")
    return relevant_images, image_caption_db


def load_and_analyze_caption_db(caption_db_file, target_descriptions, threshold=0.3, 
                               embedding_model="all-MiniLM-L6-v2"):
    """
    Load existing caption database and analyze against target descriptions.
    Useful when you already have captions and want to try different target descriptions or thresholds.
    
    :param caption_db_file: Path to existing caption database JSON file.
    :param target_descriptions: List of text descriptions to compare against.
    :param threshold: Similarity score threshold for relevance.
    :param embedding_model: Sentence transformer model for text embeddings.
    :return: Dictionary of relevant images with their paths, captions, and similarity scores.
    """
    
    print(f"Loading caption database from {caption_db_file}")
    with open(caption_db_file, 'r') as f:
        image_caption_db = json.load(f)
    
    print("Loading sentence transformer model...")
    sentence_model = SentenceTransformer(embedding_model)
    
    # Create embeddings for target descriptions
    print("Creating embeddings for target descriptions...")
    target_embeddings = sentence_model.encode(target_descriptions)
    
    # Create embeddings for all captions
    print("Creating embeddings for image captions...")
    captions = [data["caption"] for data in image_caption_db.values()]
    caption_embeddings = sentence_model.encode(captions)
    
    # Calculate similarities
    print("Calculating similarities...")
    relevant_images = {}
    
    for i, (img_path, img_data) in enumerate(image_caption_db.items()):
        caption_embedding = caption_embeddings[i].reshape(1, -1)
        similarities = cosine_similarity(caption_embedding, target_embeddings)[0]
        
        # Check if any similarity exceeds threshold
        if np.any(similarities >= threshold):
            relevant_images[img_path] = {
                "caption": img_data["caption"],
                "similarities": similarities.tolist(),
                "max_similarity": float(np.max(similarities)),
                "best_match_idx": int(np.argmax(similarities)),
                "best_match_description": target_descriptions[np.argmax(similarities)]
            }
    
    print(f"Found {len(relevant_images)} relevant images above threshold {threshold}")
    return relevant_images

def inspect_random_images_from_json(json_file, num_images=5):
    """
    Inspect random images from a JSON file containing image paths and their similarity scores.

    :param json_file: Path to the JSON file containing image data.
    :param num_images: Number of random images to inspect.
    """

    with open(json_file, 'r') as f:
        all_data = json.load(f)

    # get the 5 most relevant images on the basis of the similarity score 
    # of the 2nd text prompt
    data = {k: v for k, v in sorted(all_data.items(), key=lambda item: item[1][0], reverse=True)}

    relevant_images = list(data.keys())[:num_images]
    # print the paths of the relevant images
    print(f"Inspecting {num_images} random images from {json_file}:")
    for img_path in relevant_images:
        print(f"Image Path: {img_path}, Score: {data[img_path][0]}")
        # startfile = Path(img_path)
        img_path = Path(img_path)
        if '\\p\\' in str(img_path)[:3]:
            img_path = Path(str(img_path).replace('\\p\\', 'P:\\'))
        os.startfile(img_path)  # Open the image file using the default viewer

    #  plot a histograms in subplot per prompt
    text_prompts = [
        "geological cross-section"
    ]
    fig, ax = plt.subplots( figsize=(5, 5))
    for i, prompt in enumerate(text_prompts):
        scores = [v[i] for v in data.values()]
        ax.hist(scores, alpha=0.7, label=prompt)
    ax.legend()
    ax.set_xlabel('Similarity Score')
    ax.set_ylabel('Frequency')
    plt.tight_layout()
    plt.show()

def copy_images_to_folder(json_file, output_folder):
    """
    Copy relevant images to the output folder.

    :param relevant_images: Dictionary of relevant images with their paths and similarity scores.
    :param output_folder: Path to the folder where relevant files will be copied.
    """
    with open(json_file, 'r') as f:
        relevant_images = json.load(f)

    output = Path(output_folder)
    output.mkdir(parents=True, exist_ok=True)
    # Copy images to the output folder
    print(f"Copying {len(relevant_images)} relevant images to {output}")
    counter = 0
    for img_path in relevant_images.keys():
        counter += 1
        print(f"Copying image {counter}/{len(relevant_images)}")
        img_path = Path(img_path)
        if '\\p\\' in str(img_path)[:3]:
            img_path = Path(str(img_path).replace('\\p\\', 'P:\\'))
        if img_path.exists():
            # rename the image so that the title of teh document is shown
            name = '_'.join(img_path.parts[3:-1]) + f"_{img_path.name}"
            img_dest = output / name
            img_dest.write_bytes(img_path.read_bytes())
        else:
            print(f"Image {img_path} does not exist.")
