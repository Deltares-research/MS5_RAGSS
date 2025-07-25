"""
Example script demonstrating the Hugging Face-based approach for 
geological image analysis using image captioning and text similarity.

This script shows how to:
1. Generate captions for images using BLIP
2. Create a searchable database of images with captions
3. Find images similar to geological cross-sections using text similarity
4. Compare results with the original CLIP-based approach
"""

import sys
from pathlib import Path

# Add src to path to import the functions
sys.path.append(str(Path(__file__).parent.parent / "src"))

from ms5_ragss.data_processing.extract_images_from_prompt import (
    sort_files_relevant_to_topic_hf,
    load_and_analyze_caption_db,
    sort_files_relevant_to_topic
)
import json


if __name__ == "__main__":
    # Configuration
    source_folder = "P:/11211476-ragss/image_database_2"  # Update this path as needed
    
    # Geological descriptions to search for
    geological_descriptions = [
        "2d geological cross-section showing layers and formations",
    ]
    
    print("=" * 60)
    print("GEOLOGICAL IMAGE ANALYSIS - HUGGING FACE APPROACH")
    print("=" * 60)
    
    # Step 1: Generate captions and find relevant images
    print("\n1. Generating image captions and finding relevant geological images...")
    
    relevant_images_hf = sort_files_relevant_to_topic_hf(
        source_folder=source_folder,
        target_descriptions=geological_descriptions,
        threshold=0.3,
        caption_model="Salesforce/blip-image-captioning-base",
        embedding_model="all-MiniLM-L6-v2",
        save_caption_db=True,
        caption_db_file="geological_image_captions.json"
    )
    
    # Save results
    with open("relevant_geological_images_hf.json", "w") as f:
        json.dump(relevant_images_hf, f, indent=4)
    
    print(f"\nFound {len(relevant_images_hf)} relevant geological images")
    
    # Step 2: Display sample results
    print("\n2. Sample results:")
    print("-" * 40)
    
    for i, (img_path, data) in enumerate(list(relevant_images_hf.items())[:10]):
        print(f"\nImage {i+1}: {Path(img_path).name}")
        print(f"Caption: {data['caption']}")
        print(f"Best match: {data['best_match_description']}")
        print(f"Similarity score: {data['max_similarity']:.3f}")
    