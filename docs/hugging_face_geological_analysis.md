# Geological Image Analysis with Hugging Face

This document describes the new Hugging Face-based approach for finding geological cross-sections and related images using image captioning and text similarity.

## Overview

The enhanced `extract_images_from_prompt.py` module now includes two approaches for finding relevant geological images:

1. **Original CLIP-based approach**: Direct image-to-text similarity using OpenAI's CLIP model
2. **New Hugging Face approach**: Image captioning followed by text-to-text similarity

## New Functions

### `sort_files_relevant_to_topic_hf()`

Main function that uses Hugging Face models to:
1. Generate captions for images using BLIP (Bootstrapping Language-Image Pre-training)
2. Create text embeddings for captions and target descriptions
3. Find images with captions most similar to geological descriptions

**Parameters:**
- `source_folder`: Path to folder containing images
- `target_descriptions`: List of geological descriptions to match against
- `threshold`: Similarity threshold (default: 0.3)
- `caption_model`: Hugging Face model for captioning (default: "Salesforce/blip-image-captioning-base")
- `embedding_model`: Sentence transformer model (default: "all-MiniLM-L6-v2")
- `save_caption_db`: Whether to save caption database (default: True)
- `caption_db_file`: Filename for caption database (default: "image_captions_db.json")

### `load_and_analyze_caption_db()`

Analyzes existing caption database with new target descriptions without re-generating captions.

**Parameters:**
- `caption_db_file`: Path to existing caption database
- `target_descriptions`: New descriptions to analyze against
- `threshold`: Similarity threshold
- `embedding_model`: Sentence transformer model

## Required Dependencies

Add these to your requirements:

```
transformers>=4.20.0
sentence-transformers>=2.2.0
scikit-learn>=1.0.0
torch>=1.12.0
Pillow>=8.0.0
```

## Usage Examples

### Basic Usage

```python
from ms5_ragss.data_processing.extract_images_from_prompt import sort_files_relevant_to_topic_hf

# Define geological descriptions
geological_descriptions = [
    "geological cross-section showing rock layers and formations",
    "stratigraphic diagram with sedimentary rock layers",
    "geological structure with folded rock strata",
    "cross-sectional view of underground rock formations"
]

# Find relevant images
relevant_images = sort_files_relevant_to_topic_hf(
    source_folder="path/to/images",
    target_descriptions=geological_descriptions,
    threshold=0.3
)

# Print results
for img_path, data in relevant_images.items():
    print(f"Image: {img_path}")
    print(f"Caption: {data['caption']}")
    print(f"Best match: {data['best_match_description']}")
    print(f"Similarity: {data['max_similarity']:.3f}")
```

### Re-analyzing Existing Captions

```python
from ms5_ragss.data_processing.extract_images_from_prompt import load_and_analyze_caption_db

# Try different geological terms without re-captioning
new_descriptions = [
    "sedimentary rock layers cross-section",
    "fault line geological structure",
    "metamorphic rock formation"
]

results = load_and_analyze_caption_db(
    "image_captions_db.json",
    new_descriptions,
    threshold=0.25
)
```

## Advantages of the Hugging Face Approach

1. **Interpretable Results**: Each match includes the generated caption, making it easy to understand why an image was selected
2. **Reusable Captions**: Caption database can be reused for different searches without re-processing images
3. **Flexible Descriptions**: Can use more complex, descriptive target text than simple keywords
4. **No Model Size Limitations**: Sentence transformers can handle longer, more detailed descriptions
5. **Language Understanding**: Better at understanding geological terminology and context

## Comparison with CLIP Approach

| Aspect | CLIP Approach | Hugging Face Approach |
|--------|---------------|----------------------|
| Speed | Faster (direct similarity) | Slower (two-step process) |
| Interpretability | Low (no explanations) | High (captions provided) |
| Reusability | Must re-run for new queries | Can reuse caption database |
| Description Length | Limited to CLIP's context | Unlimited description length |
| Accuracy | Good for simple prompts | Better for complex descriptions |

## Output Format

The Hugging Face approach returns a dictionary with this structure:

```json
{
    "image_path": {
        "caption": "generated image caption",
        "similarities": [0.45, 0.32, 0.28],
        "max_similarity": 0.45,
        "best_match_idx": 0,
        "best_match_description": "geological cross-section showing rock layers"
    }
}
```

## Example Script

Run the complete example:

```bash
cd examples
python geological_image_analysis_hf.py
```

This script demonstrates:
- Caption generation for geological images
- Finding relevant geological cross-sections
- Comparing different geological descriptions
- Analysis of results and statistics

## Tips for Best Results

1. **Use Descriptive Targets**: Instead of "geology", use "geological cross-section showing rock layers"
2. **Adjust Thresholds**: Start with 0.3, lower for more results, higher for more precision
3. **Save Caption Database**: Reuse captions for different searches to save time
4. **Multiple Descriptions**: Use various phrasings of the same concept to catch more matches
5. **Review Captions**: Check generated captions to understand model performance

## Troubleshooting

### Memory Issues
- Use smaller batch sizes in the code
- Process images in chunks
- Use CPU instead of GPU if needed

### Poor Caption Quality
- Try different caption models:
  - "Salesforce/blip-image-captioning-large" (better quality, slower)
  - "microsoft/git-base-coco" (alternative approach)

### Low Similarity Scores
- Lower the threshold
- Try different embedding models
- Use more varied target descriptions
- Check that captions are reasonable for your images
