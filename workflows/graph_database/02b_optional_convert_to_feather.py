"""
Step 2b (Optional): Convert JSON Metadata to Optimized Format

This script converts individual JSON metadata files from Step 2 into a single
optimized Parquet or Feather file. This provides 10-100x faster loading in Step 3.


Input:  output_metadata/*.json (or output_metadata_le/*.json)
Output: output_metadata.feather + output_metadata.parquet
"""

import pandas as pd
import pathlib
from tqdm import tqdm
import json
import time

# Configuration
INPUT_DIRECTORY = "output_metadata_le"  # Change to your metadata directory
OUTPUT_NAME = "all_embeddings_le"       # Output file prefix (without extension)
BATCH_SIZE = 20                         # Number of JSON files to process at once

# Expected fields in metadata JSON files
REQUIRED_FIELDS = [
    'document_name', 'title', 'authors', 'publication_year',
    'publication_type', 'geographical_location', 'survey_type', 'keywords',
    'type_of_chunk', 'text', 'vector', 'page_no', 'explanation',
    'pdf_location'
]


def convert_json_to_optimized_format(input_dir, output_name, batch_size=20):
    """
    Convert JSON files to Parquet and Feather formats.
    
    Args:
        input_dir: Directory containing JSON files
        output_name: Base name for output files (without extension)
        batch_size: Number of files to process per batch
    """
    json_files = list(pathlib.Path(input_dir).glob("*.json"))
    print(f"Found {len(json_files)} JSON files in {input_dir}/")
    
    if len(json_files) == 0:
        print(f"Error: No JSON files found in {input_dir}/")
        return None
    
    # Process in batches to avoid memory issues
    all_batches = []
    skipped_files = []
    
    for i in tqdm(range(0, len(json_files), batch_size), desc="Processing batches"):
        batch_data = []
        
        for json_file in json_files[i:i+batch_size]:
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    record = json.load(f)
                    
                    # Check that all required fields are available
                    if all(key in record for key in REQUIRED_FIELDS):
                        batch_data.append(record)
                    else:
                        missing = [k for k in REQUIRED_FIELDS if k not in record]
                        print(f"Skipping {json_file.name}: missing {missing}")
                        skipped_files.append(json_file.name)
                        
            except MemoryError:
                print(f"Skipping {json_file.name}: file too large")
                skipped_files.append(json_file.name)
            except Exception as e:
                print(f"Error loading {json_file.name}: {e}")
                skipped_files.append(json_file.name)
        
        if batch_data:
            batch_df = pd.DataFrame(batch_data)
            all_batches.append(batch_df)
            del batch_data  # Clear memory
    
    if not all_batches:
        print("Error: No valid data to process!")
        return None
    
    # Combine all batches
    print(f"Combining {len(all_batches)} batches...")
    df = pd.concat(all_batches, ignore_index=True)
    del all_batches
    
    # Data cleaning
    df.replace('', pd.NA, inplace=True)
    
    # Convert explanation dicts to JSON strings
    df['explanation'] = df['explanation'].apply(
        lambda x: json.dumps(x) if isinstance(x, dict) else x
    )
    
    print(f"Combined {len(df)} records")
    if skipped_files:
        print(f"Skipped {len(skipped_files)} files")
    
    # Save as Parquet
    parquet_path = f"{output_name}.parquet"
    print(f"Saving to {parquet_path}...")
    df.to_parquet(parquet_path, index=False)
    print(f"Saved {len(df)} records to {parquet_path}")
    
    # Save as Feather (faster loading)
    feather_path = f"{output_name}.feather"
    print(f"Saving to {feather_path}...")
    df.to_feather(feather_path)
    print(f"Saved {len(df)} records to {feather_path}")
    return df


if __name__ == "__main__":
    # Run conversion
    df = convert_json_to_optimized_format(
        input_dir=INPUT_DIRECTORY,
        output_name=OUTPUT_NAME,
        batch_size=BATCH_SIZE
    )