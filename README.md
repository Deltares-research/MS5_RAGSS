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

## Cross-section lithology ML (`ms5_ragss/ml`)
Pipeline: `map_alignments.json` + `cpts/` (BRO CPT JSON) + docling markdown reports
-> CPT Ic-based lithology classes (`cpt_lithology.py`), wells projected on their section line (`sections.py`),
geology text chunks (section / site / unit level) embedded with a frozen sentence model (`text.py`)
-> `SectionDataset` with whole-well masking (`dataset.py`) -> models in `ml/models`:
`baseline` (kernel interpolation), `perceiver`, `neural_field`, `grid_unet`.

Compare all models with leave-one-report-out evaluation (and a no-text vs text ablation):

    python -m ms5_ragss.ml.train --steps 400            # add --embedder hash to work offline

Known limits: only linked sections with >=3 resolvable CPTs are used; boreholes are not yet in the
samples; labels are CPT-derived (Robertson Ic) rather than interpreted section lithology.
