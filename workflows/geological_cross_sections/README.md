# Geological Cross-Section Database — Workflow Guide

This document explains the steps to create the geological cross-section database used in this repository. It describes the order of scripts, important configuration values, and where outputs are written.

Recommended step order
1. Convert PDFs to Docling objects (Docling PKL exports)
   - Script: `workflows/geological_cross_sections/convert_pdfs_to_docling.py`)
   - Purpose: run Docling pipeline per PDF, request image descriptions, and save returned Docling document objects to PKL files in `picture_exports/`.
   - Notes: this step depends on Docling and the picture-description model being available and configured in the script.

2. Extract figures metadata from Docling PKLs
   - Script: `workflows/geological_cross_sections/extract_cross_section_figures.py`
   - Purpose: read PKL docling files, extract captions/annotations/bboxes/page numbers and produce `all_figures.json`.

3. Populate cross-section figures with coordinates (ChromaDB + LLM)
   - Script: `workflows/geological_cross_sections/populate_cross_sections_with_coordinates.py`
   - Purpose: chunk Docling documents (per figure), index chunks into ChromaDB, query for context, ask the LLM to infer bounding box and EPSG, and write `cross_section_figures_with_coordinates.json`.
   - Important configuration:
     - `P_DRIVE_PDFs` must correctly point to the root where PKL paths resolve to the actual PKL files.
     - embedding model (default in script: `sentence-transformers/all-MiniLM-L6-v2`) must be available for tokenization and embeddings.
     - LLM access: ensure `ms5_ragss.chat.ChatBot()` can reach an LLM service and appropriate model name is configured.
     - ChromaDB persistence path: `./chroma_db` (ensure disk writable).

Important notes
- Heavy resource needs: Docling conversions and embedding generation may be slow; run on a machine with sufficient CPU/RAM and consider batching.
