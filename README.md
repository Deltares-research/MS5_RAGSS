# MS5_RAGSS
This project is a Python library for Retrieval-augmented Generation for Subsurface 
Schematization (RAGSS). It is developed within SITO-IS Moonshot 5 / Resilient Infra /
Subsurface modelling.

This package is a Work-In-Progress. Contact the authors for questions.

## Installation (developer)
We use [Pixi](https://github.com/prefix-dev/pixi) for package management and workflows.

With pixi installed, navigate to the folder of the cloned repository and run the following 
to install all MS5_RAGSS dependencies:

    pixi install

See the [Pixi documentation](https://pixi.sh/latest/) for more information.

## Repository layout
- `ms5_ragss/`: library code: `APIs/` (GeoLab Suite, BRO), `LLMs/`, `data_processing/`, `ml/` (cross-section ML), chat/RAG utilities.
- `workflows/`: runnable scripts. `geological_cross_sections/` (Docling -> figures -> map alignments -> descriptions, see its
  [README](workflows/geological_cross_sections/README.md)), `gef/` (GeoLab/GEF tools), `graph_database/`, and the
  embedding/chatbot scripts.
- `tests/`: pytest suite (`python -m pytest tests`). A few tests need live services (GeoLab Suite API, Deltares Ollama/index
  endpoints) and fail without network access.

## Configuration
Secrets are read from a `.env` file in the repository root (never commit it):
`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT_NAME`, `AZURE_OPENAI_API_VERSION`, `AZURE_OPENAI_API_KEY` (or
`AZURE_OPENAI_AD_TOKEN`) for the Azure vision/LLM steps, and `TOKEN_GEOLAB` for the GeoLab Suite API.
`MS5_DATA_ROOT` points the ML scripts to the folder holding `map_alignments.json`, `cpts/` and
`linked_section_cpt_images/`. Run outputs (logs, caches, `map_alignments*.json`, `section_descriptions.json`, ...) are git-ignored.

## Full pipeline (Docling -> analysis -> ML training)
`run_full_pipeline.sh` chains all stages and is Slurm-ready (`sbatch run_full_pipeline.sh`, or `bash run_full_pipeline.sh`):

| Stage | Script | Output |
|---|---|---|
| `docling` | `workflows/geological_cross_sections/convert_pdfs_to_docling.py` | Docling `.pkl` / `.md` per PDF |
| `discover` | `workflows/geological_cross_sections/extract_map_alignments.py` | `map_candidates_repaired.json` |
| `alignments` | `workflows/geological_cross_sections/map_section_cpt_pipeline.py` | `map_alignments.json`, linked-section CPT review |
| `descriptions` | `workflows/geological_cross_sections/backfill_descriptions.py` | `section_descriptions.json` |
| `train` | `ms5_ragss/ml/train_figure.py` | trained figure generator, `ml_figure.png` |

Run a subset with `STAGES="descriptions train" bash run_full_pipeline.sh`. Override settings with environment variables
(`CONDA_ENV`, `DOCLING_DIR`, `DESCRIPTIONS`, `TRAIN_STEPS`, `TRAIN_BATCH`, `TRAIN_HOLDOUT`, `DEVICE`, ...; see the script header).
The `discover` and `alignments` stages are configured through `RunConfig` in their Python scripts; to review map selection by hand,
run `STAGES="docling discover"`, edit `selected` in `map_candidates_repaired.json`, then run the remaining stages.

## GEF / GeoLab tools (`workflows/gef`)
- `download_geolab_data.py`: collect and download experiment files from the GeoLab Suite API into `downloads/` (needs `TOKEN_GEOLAB`).
- `extract_gef_triax.py`: extract report tables and setup/specimen values from triaxial GEF files:
  `python workflows/gef/extract_gef_triax.py downloads -o gef_extract.json`.
- `explore_gef_parameters.ipynb`: notebook to explore the extracted parameters.

## Cross-section lithology ML (`ms5_ragss/ml`)
Pipeline: `map_alignments.json` + `cpts/` (BRO CPT JSON) + docling markdown reports
-> CPT Ic-based lithology classes (`cpt_lithology.py`), wells projected on their section line (`sections.py`),
geology text chunks (section / site / unit level) embedded with a frozen sentence model (`text.py`)
-> `SectionDataset` with whole-well masking (`dataset.py`) -> models in `ml/models`:
`baseline` (kernel interpolation), `perceiver`, `neural_field`, `grid_unet`.

Compare all models with leave-one-report-out evaluation (and a no-text vs text ablation):

    python -m ms5_ragss.ml.train --steps 400            # add --embedder hash to work offline

Figure generator: `train_figure.py` trains on N-1 section figures (conditioned on the section description embeddings and
the CPT lithology along the section) and generates the held-out figure:

    python -m ms5_ragss.ml.train_figure --descriptions section_descriptions.json --holdout 9 --steps 3000 --device cuda

Other tools: `inspect_text.py` (descriptions and embeddings), `visual.py` (real vs predicted lithology), `plots.py` (model comparison).

Known limits: only linked sections with >=3 resolvable CPTs are used; boreholes are not yet in the
samples; labels are CPT-derived (Robertson Ic) rather than interpreted section lithology.
