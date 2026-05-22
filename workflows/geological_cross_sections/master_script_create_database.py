"""
This script creates the database for the geological cross sections workflow. It should be run after creating docling pickle files.

1. Loop through all docling files
2. For each docling file, extract all images
3. Determine if an image is a geological cross section
4. if it is, extract the relevant information and store it in the database
    a. Location
    b. Data id's
    c. Data items
5. Store the information in the database
"""

import json
import pickle
import pathlib

from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM
from docling_extract_figures import extract_figures_from_document
from collect_cross_section_figures import is_figure_a_cross_section
from extract_figure_context import extract_figure_context
from data_extractor import extract_data_layered_approach
try:
    from dino_geo_inference import (
        load_dino_geo_classifier,
    )

    _DINO_AVAILABLE = True
except ImportError:
    _DINO_AVAILABLE = False

def set_up_LLM():
    """
    Set up the LLM for the geological cross sections workflow. This includes loading the model and any necessary
    resources.
    """
    llm = DeltaresOllamaLLM(
        base_url="https://chat-api.directory.intra",
        model_name="llama3.3:latest",
    )
    return llm

def set_up_dino():
    """
    Set up the DINO model for the geological cross sections workflow. This includes loading the model and any necessary
    resources.
    """
    dino_bundle = None
    if _DINO_AVAILABLE:
        try:
            dino_bundle = load_dino_geo_classifier(
                r"P:\11212711-ragsms5\dino_classifier\trained_dino_classifier\best_dino_geo.pth"
            )
            print("Loaded DINO geological classifier from best_dino_geo.pth")
        except Exception as exc:
            print(f"Could not load DINO classifier, continuing without it: {exc}")
    else:
        print("dino_geo_inference not available, running LLM-only.")
    return dino_bundle

if __name__ == "__main__":
    # Set up global resources
    directory_docling_pkls = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset"
    OUTPUT_NDJSON = pathlib.Path(directory_docling_pkls) / "cross_sections_database.ndjson"
    LOGGING = True
    PLOTTING = False
    # DINO threshold used in __main__ and exposed here for clarity.
    # Figures above DINO_HIGH_THRESHOLD pass even without LLM confirmation.
    DINO_THRESHOLD = 0.55
    DINO_HIGH_THRESHOLD = 0.85
    pkl_files = sorted(pathlib.Path(directory_docling_pkls).glob("*.pkl"))
    # Set up LLM and DINO
    llm = set_up_LLM()
    dino_bundle = set_up_dino()
    # Initialize storage values

    cross_section_figures = {}
    len_pkl_files = len(pkl_files)
    counter = 0
    ndjson_file = OUTPUT_NDJSON.open("w", encoding="utf-8")
    for pkl_file in [pkl_files[26]]:
        doc_figures = {}
        with open(pkl_file, "rb") as f:
            data = pickle.load(f)
        counter += 1
        if LOGGING:
            print(
                f"Processing {counter}/{len_pkl_files}: {data.name} processing {len(data.pictures)} pictures"
            )
        doc_figures = extract_figures_from_document(
            data, doc_figures, pkl_file, plot=PLOTTING
        )
        # Loop over all figures
        for doc_name, figures in doc_figures.items():
            print(
                f"Processing document: {doc_name}/{len(doc_figures)} with {len(figures)} figures"
            )
            for fig_id, fig_info in figures.items():
                if LOGGING:
                    print(f"Processing figure {fig_id} in document {doc_name}")
                if fig_id not in doc_figures[doc_name]:
                    print(
                        f"Figure {fig_id} not found in doc_figures for document {doc_name}, skipping."
                    )
                    continue
                fig_path = doc_figures[doc_name][fig_id]
                is_cross_section = is_figure_a_cross_section(
                    fig_info=fig_info, 
                    llm=llm, 
                    dino_bundle=dino_bundle, 
                    dino_threshold=DINO_THRESHOLD, 
                    dino_high_threshold=DINO_HIGH_THRESHOLD, 
                    logging=LOGGING
                )
                if is_cross_section:
                    cross_section_figures[(doc_name, fig_id)] = fig_path
                    record = extract_figure_context(doc_name, fig_id, fig_info, data, llm)
                    data_geo = extract_data_layered_approach(record, output_dir="extracted_data", radius_distance=0.25, plot=False, copy=False)
                    print(f"Extracted context for figure {fig_id} in document {doc_name}: {record}")
                    entry = {
                        "doc_name": doc_name,
                        "fig_id": fig_id,
                        "fig_path": str(fig_path),
                        **({} if record is None else record),
                        "extracted_data": data_geo
                    }
                    ndjson_file.write(json.dumps(entry) + "\n")
                    ndjson_file.flush()

    ndjson_file.close()
    print(f"Saved {len(cross_section_figures)} cross-section records to {OUTPUT_NDJSON}")
