# MS5_RAGSS: Retrieval-Augmented Generation for Subsurface Schematization

MS5_RAGSS is developed within SITO-IS Moonshot 5 / Resilient Infra / Subsurface modelling at Deltares.
It is a work in progress; contact the authors with questions.

## The concept

Decades of geological and geotechnical knowledge sit in PDF reports: site investigations, desk studies
and design reports. The most valuable part is often a **geological cross-section** (a drawing of the
subsurface along a line), together with the text that explains it. This knowledge is hard to find, hard to
place on a map, and not machine-readable.

RAGSS turns these reports into structured, geo-referenced data and uses it to learn how to build
cross-sections (schematizations) of the subsurface:

1. **Read**: convert report PDFs into structured documents (text, tables, figures, captions) with Docling.
2. **Understand**: find the figures that are geological cross-sections, and use LLMs/vision models
   with retrieved context (the caption, paragraphs citing the figure, nearby text and annexes) to
   work out *where* each section is and *which data* it is based on (CPTs and boreholes).
3. **Locate**: find the location maps in the same report, extract their georeferencing, and link each
   cross-section to its map alignment. CPT labels in the figure are matched to BRO (the Dutch key
   registry of the subsurface) to get real coordinates.
4. **Describe**: write a short text description per section from all gathered evidence.
5. **Learn**: train a model that generates a section figure from the description and the CPTs along
   the line. CPT-derived lithology (Robertson Ic classes) provides the ground truth.

```
 PDF reports
     |  Docling
     v
 Docling documents (text, tables, figures)
     |  find cross-sections + retrieve context + LLM/VLM
     v
 Cross-section database: location, BRO CPT/borehole ids, caption, evidence
     |  map discovery -> map alignment (VLM) -> link sections to maps -> BRO CPT lookup
     v
 map_alignments.json: sections with geo-referenced CPT positions
     |  LLM section description
     v
 section_descriptions.json
     |  ms5_ragss/ml
     v
 Trained model that generates cross-section figures
```

Each step keeps the evidence it used, and the LLM/VLM calls are cached, so results can be audited and
reruns are cheap.

## Repository layout

| Path | Contents |
|---|---|
| `ms5_ragss/` | Library code: `APIs/` (GeoLab Suite, Deltares index, Ollama), `LLMs/` (Deltares LLM wrapper), `data_processing/` (Docling, chunking, vector store), `ml/` (cross-section ML), chat and RAG utilities |
| `workflows/geological_cross_sections/` | The cross-section pipeline (Docling to map alignments to descriptions). See its [README](workflows/geological_cross_sections/README.md) |
| `workflows/gef/` | GeoLab download and GEF triaxial extraction tools |
| `workflows/graph_database/` | Knowledge-graph building from the embedded documents |
| `workflows/` (top level) | PDF/web embedding and chatbot scripts (RAG over reports) |
| `tests/` | pytest suite |
| `run_full_pipeline.sh` | End-to-end Slurm/bash script: Docling to analysis to ML training |

## Installation (developer)

Create a Python environment (conda or venv) and install the requirements:

    pip install -r requirements_dev.txt
    pip install -r workflows/geological_cross_sections/requirements/requirements_extract_figure_context.txt   # cross-section pipeline

The cluster scripts activate a conda environment (`CONDA_ENV`, default `ms5_2`). Docling, PyTorch and
PyMuPDF are also needed for the pipeline stages that use them.

## Configuration

Secrets are read from a `.env` file in the repository root. Never commit it.

| Variable | Used for |
|---|---|
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT_NAME`, `AZURE_OPENAI_API_VERSION` | Azure vision/LLM steps (map alignment, section review) |
| `AZURE_OPENAI_API_KEY` or `AZURE_OPENAI_AD_TOKEN` | Azure authentication |
| `TOKEN_GEOLAB` | GeoLab Suite API |
| `MS5_DATA_ROOT` | Folder with `map_alignments.json`, `cpts/` and `linked_section_cpt_images/` for the ML scripts |

Run outputs (logs, caches, `map_alignments*.json`, `section_descriptions.json`, and so on) are git-ignored.

## Running the pipeline

`run_full_pipeline.sh` chains all stages (`sbatch run_full_pipeline.sh` or `bash run_full_pipeline.sh`):

| Stage | Script | Output |
|---|---|---|
| `docling` | `workflows/geological_cross_sections/pdf_conversion/convert_pdfs_to_docling.py` | Docling `.pkl` / `.md` per PDF |
| `discover` | `workflows/geological_cross_sections/maps/extract_map_alignments.py` | `map_candidates_repaired.json` |
| `alignments` | `workflows/geological_cross_sections/maps/map_section_cpt_pipeline.py` | `map_alignments.json`, linked-section CPT review |
| `descriptions` | `workflows/geological_cross_sections/descriptions/backfill_descriptions.py` | `section_descriptions.json` |
| `train` | `ms5_ragss/ml/train_figure.py` | Trained figure generator, `ml_figure.png` |

- Run a subset with `STAGES="descriptions train" bash run_full_pipeline.sh`.
- Override settings with environment variables (`CONDA_ENV`, `DOCLING_DIR`, `DESCRIPTIONS`, `TRAIN_STEPS`,
  `TRAIN_BATCH`, `TRAIN_HOLDOUT`, `DEVICE`; see the script header).
- The `discover` and `alignments` stages are configured through `RunConfig` in their Python scripts.
- For a manual review of the selected maps, run `STAGES="docling discover"`, edit `selected` in
  `map_candidates_repaired.json`, then run the remaining stages.

The cross-section database itself (`database/master_script_create_database.py`, `run_master_script_test.sh`) is built from
the Docling files and is described in the workflow README.

## Cross-section lithology ML (`ms5_ragss/ml`)

Inputs: `map_alignments.json`, `cpts/` (BRO CPT JSON) and the section descriptions.

- `cpt_lithology.py` turns CPT curves into lithology classes (Robertson Ic).
- `sections.py` projects the wells onto the section line.
- `text.py` embeds the description with a frozen sentence model (one token per sentence).
- `dataset.py` builds the training samples with whole-well masking.
- `models/` contains `baseline` (kernel interpolation), `perceiver`, `neural_field`, `grid_unet` and `diffusion`
  (the figure generator).

Compare the lithology models with leave-one-report-out evaluation (and a no-text vs text ablation):

    python -m ms5_ragss.ml.train --steps 400            # add --embedder hash to work offline

Train the figure generator on N-1 section figures and generate the held-out one:

    python -m ms5_ragss.ml.train_figure --descriptions section_descriptions.json --holdout 9 --steps 3000 --device cuda

Other tools: `inspect_text.py` (descriptions and embeddings), `visual.py` (real vs predicted lithology),
`plots.py` (model comparison).

Known limits: only linked sections with 3 or more resolvable CPTs are used; boreholes are not yet in the
samples; labels are CPT-derived rather than interpreted section lithology.

## GEF and GeoLab tools (`workflows/gef`)

- `download_geolab_data.py`: collect and download experiment files from the GeoLab Suite API into `downloads/`.
- `extract_gef_triax.py`: extract report tables and setup/specimen values from triaxial GEF files:
  `python workflows/gef/extract_gef_triax.py downloads -o gef_extract.json`.
- `explore_gef_parameters.ipynb`: explore the extracted parameters.

## Test documents

The pipeline has been developed and tested on five Deltares site-evaluation reports (geological and geotechnical
characteristics and hazards) written for the Dutch new nuclear power plant siting study. Four are published on
[energietransitie.nl](https://energietransitie.nl/energieprojecten/nieuwbouw-kerncentrales):

| Report (local file prefix) | Download |
|---|---|
| Borssele II (`11209639-004-GEO-0001`) | [PDF](https://energietransitie.nl/sites/default/files/2026-07/Deltares-Borssele-II-site-evaluation-Geological-and-geotechnical-characteristics-and-hazards-Nieuwbouw-Kerncentrales.pdf) |
| Maasvlakte 2 (`11209639-004-GEO-0003`) | [PDF](https://energietransitie.nl/sites/default/files/2026-07/Deltares-Maasvlakte-2-site-evaluation-Geological-and-geotechnical-characteristics-and-hazards-Nieuwbouw-Kerncentrales.pdf) |
| Eemshaven (`11209639-004-GEO-0004`) | [PDF](https://energietransitie.nl/sites/default/files/2026-07/Deltares-Eemshaven-site-evaluation-Geological-and-geotechnical-characteristics-and-hazards-Nieuwbouw-Kerncentrales.pdf) |
| Terneuzen (`11209639-013-GEO-0001`) | [PDF](https://energietransitie.nl/sites/default/files/2026-07/Deltares-Terneuzen-site-evaluation-Geological-and-geotechnical-characteristics-and-hazards-Nieuwbouw-Kerncentrales.pdf) |
| Sloehaven (`11209639-013-GEO-0002`) | no public link found |

The published versions can differ from the local ones (for example, Maasvlakte 2 is published as v1.0). Put the PDFs in the
folder that `convert_pdfs_to_docling.py` reads (`finegrained_cross_sections/docs`) to run the pipeline on them.

## Tests

    python -m pytest tests

A few tests need live services (GeoLab Suite API, Deltares Ollama and index endpoints) and fail without network access.
