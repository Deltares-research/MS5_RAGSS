# Geological Cross-Section Database — Workflow Guide

This document explains the steps to create the geological cross-section database used in this repository. It describes the order of scripts, important configuration values, and where outputs are written.

## Folder layout

| Folder | Contents |
|---|---|
| `pdf_conversion/` | Docling conversion and figure extraction (`convert_pdfs_to_docling.py`, `docling_extract_figures.py`) |
| `database/` | Cross-section database build (`master_script_create_database.py`, figure collection, DINO inference, filters, context extraction, RAG store) |
| `maps/` | Map-first alignment: `extract_map_alignments.py`, VLM, section-map linking, CPT pipeline, review report |
| `descriptions/` | Section descriptions (`describe_section.py`, `backfill_descriptions.py`) |
| `tools/` | Inspection and helper scripts |
| `legacy/` | Superseded geolocation and benchmark scripts, kept for reference |
| `prompts/` | LLM/VLM prompts |

Scripts import each other as flat modules: each adds the sub-folders to `sys.path` itself (and `tests/conftest.py` does
the same), so run them directly by path.

Recommended step order
1. Convert PDFs to Docling objects (Docling PKL exports)
   - Script: `workflows/geological_cross_sections/pdf_conversion/convert_pdfs_to_docling.py`
   - Purpose: run Docling pipeline per PDF, request image descriptions, and save returned Docling document objects to PKL files.
   - Notes: this step depends on Docling and the picture-description model being available and configured in the script.

2. Build the database
   - Script: `workflows/geological_cross_sections/database/master_script_create_database.py` (`run_master_script_test.sh`)
   - Purpose: collect cross-section figures from the Docling output, classify them with DINO, infer location with an LLM and write the database.

Running everything end to end: `run_full_pipeline.sh` in the repository root chains Docling conversion, map
discovery, map alignment + linked-section CPT review, section descriptions and ML training (see the root README).
The earlier `populate_cross_sections_with_coordinates.py` step is now in `legacy/`.

Important notes
- Heavy resource needs: Docling conversions and embedding generation may be slow; run on a machine with sufficient CPU/RAM and consider batching.

## Section description (text input of the ML model)

For every accepted cross-section, `extract_figure_context.py` makes a third LLM call
(`describe_section.py`, prompt `prompts/describe_cross_section_v1.md`) that writes a description of
at most 200 words from the caption, VLM annotation, text inside the figure and the paragraphs citing
the figure. It is stored as `description` in the database record. The ML model embeds only this
description (one token per sentence); if there is none it falls back to the caption.

For sections that are not in a database pickle yet (those in `map_alignments.json`):

```
python descriptions/backfill_descriptions.py --alignments ../../map_alignments.json \
    --docling-dir P:/11212711-ragsms5/finegrained_cross_sections/docling \
    --out ../../section_descriptions.json          # Azure OpenAI from .env; --provider ollama for local
```

`--dry-run` writes caption-only descriptions without calling an LLM.

## Optional standalone map-first extraction

`extract_map_alignments.py` discovers supporting location maps before cross-section
classification. It does not modify the master script, existing location fields,
or BRO queries. Discovery is local and makes no model calls. Azure extraction is
a separate, explicit action on a reviewed manifest.

From the repository root, using existing figure metadata:

```powershell
python workflows/geological_cross_sections/maps/extract_map_alignments.py
```

There are no command-line options. Edit `RunConfig` near the top of the script.
The default `mode = "discover"` reads `map_candidates.json`, repairs captions using
the source PDFs, and writes `map_candidates_repaired.json`. Paths default to the
repository root, so the working directory does not affect these defaults.
Set `output_path` to use another output; `None` selects the mode-specific default.
Discovery is local and never makes model requests.

Input can be the existing document-to-figure JSON mapping, NDJSON with one document
mapping per line, or a mapping of document names to objects containing `figures`
and optional `texts` (a list of strings). Figure metadata uses `caption`,
`annotation`, `document_location`, `page_no_0based`, and `bbox`. An `image_path`
can replace the PDF crop fields. Relative source paths resolve from the input
file's directory. Annotation descriptions are unverified discovery hints only.

For a trusted Docling PKL or directory of PKLs, edit the configuration defaults:

```python
mode: str = "discover"
input_path: pathlib.Path = pathlib.Path("P:/path/to/document.pkl")
trust_pickle: bool = True
pdf_dir: pathlib.Path | None = pathlib.Path("P:/path/to/docs")
```

Only load PKLs you trust: unpickling can execute code, and requires compatible
Docling packages. PDF layout repair also requires PyMuPDF.
The workflow's existing Docling extraction helper resolves the original PDF.

Review `map_candidates_repaired.json` before extraction. Every figure is listed; set
`selected` to `true` or `false` to include or exclude it. Discovery records caption
hints and explicit location references, not proof that a candidate is a map.
Uncaptioned maps with no useful annotation may need manual inclusion.

If Docling captions are missing or attached to page logos, the default
`repair_captions = True` regenerates a separate manifest using the original PDF
layout, without reloading the PKL. Set it to `False` to skip layout repair.
This setting applies only to discovery and also works on other inputs. It never changes
the source PDF, PKL, or input manifest. Caption positions, horizontal overlap,
distance, and repeated decoration positions guide the local association. Each
entry retains `original_caption`, with association decisions and alternatives in
the document-level `caption_associations` audit. Missing PDFs and ambiguous
associations are reported rather than silently guessed. Check the audit before
selecting any unresolved maps. Captions with identical figure numbers remain
scope-ambiguous for references and are listed in `reference_ambiguities`.

The Python function `repair_caption_associations(documents, judge=None)` offers
an optional judge callback for unresolved cases with plausible layout candidates.
The callback receives the caption, page position, source PDF, and offered image
IDs/boxes; it must return `{"fig_id": offered_id_or_null, "reason": "evidence"}`.
Only an offered, unassigned image can be selected, and the caption text cannot be
rewritten by the judge. No model-backed judge is enabled by the script: the default
repair is entirely local and makes no API calls. A callback can use an approved
local LLM or VLM adapter; callers are responsible for its cost controls and source
approval. Unresolved cases can instead be reviewed manually.

Location-reference parsing excludes caption declarations and unrelated sentences.
Known section/flowchart captions are not promoted to maps by weak annotations or
reverse location mentions. During extraction, maps explicitly referenced by other
figure captions are prioritized ahead of annotation-only candidates. Review the
new selections before changing `mode` to `"extract"`.

Azure extraction requires `pydantic>=2`, `numpy`, `requests`, `PyMuPDF`, `pyproj`, and `python-dotenv`
in the active Python environment. Configure these environment variables using
your approved credential mechanism; never put secrets in manifests or source:

- `AZURE_OPENAI_ENDPOINT`: HTTPS Azure OpenAI resource root, not a completions URL.
- `AZURE_OPENAI_DEPLOYMENT_NAME`: your image-capable deployment supporting structured output.
- `AZURE_OPENAI_API_VERSION`: an API version supported by that deployment.
- `AZURE_OPENAI_API_KEY` or `AZURE_OPENAI_AD_TOKEN`: authentication. A supplied
   bearer token is not refreshed automatically. Keys take precedence if both exist.

Azure extraction automatically loads the repository-root `.env` file if present.
Existing process/terminal environment variables take precedence over that file.
Keep it out of version control; the script never prints its contents. Install the loader if needed with
`python -m pip install python-dotenv`.

Choose a supported current-generation vision deployment in your Azure catalog;
the script does not assume a particular GPT model is available. The client uses
Azure's deployment-based Chat Completions endpoint with `max_completion_tokens`.
Live compatibility must be checked against the chosen deployment.

To enable Azure, change only the mode and use the same no-argument run command:

```python
mode: str = "extract"
```

This reads `manifest_path` (default `map_candidates_repaired.json`) and writes
`map_alignments.json`. Configure the other limits in `RunConfig` as needed.

One request interprets all alignments visible on one selected map. With
`verify_sections = True`, a second, multi-image request verifies relationships
between that map and classifier-accepted cross-section figures. Requests are
sequential, bounded, and never automatically retried. The default cap is two
uncached attempts overall and two per document, shared by both Azure stages.
The second request is skipped if no candidate passes the trained classifier.
Failed attempts count toward these caps. They are request limits, not currency
budgets: image tokens, output tokens, and Azure pricing determine actual charges.
`max_completion_tokens` defaults to 4096. Model refusals and invalid responses
are reported as errors rather than silently accepted.

Successful interpretations are cached under `map_alignment_cache` next to the
output (override with `cache_dir`). Cache keys cover the rendered image,
caption, prompt, schema, Azure endpoint/deployment/API version, and token limit.
Use `max_requests = 0` for cache-only processing. Rerunning uses cached successes
and can retry prior failures; `refresh = True` explicitly allows replacing successes.
Invalidate the cache when changing the model behind an unchanged deployment name.

The sidecar is checkpointed after each selected map. It includes source evidence,
raw validated interpretation, image provenance, response model/usage metadata,
approximate geometry, and per-alignment figure candidates. Matching uses explicit
map references, alignment labels, and compatible direction. Candidates still need
cross-section verification; direction alone never constitutes an accepted link.
Rendered source images are retained beside the output for review. No documents
or images are uploaded during discovery; extraction uploads selected map images
and their captions. Obtain approval for those sources before enabling Azure.

Geographic conversion requires an evidence-backed CRS, compatible units, and at
least four distributed, consistent grid intersections. Otherwise only image-space
evidence is retained. If a reviewer establishes the CRS from the document or GIS
project, add this field to the selected map entry in the manifest:

```json
"verified_crs": {
   "epsg": 28992,
   "evidence": "Describe the checked document or GIS CRS source here"
}
```

Do not assign RD New solely because the map is Dutch. CRS overrides must not
conflict with model-reported CRS evidence. Geometry uses an affine fit, rejects
degenerate/inconsistent anchors, and labels all results approximate and requiring
review. Pixel residuals measure internal consistency, not positional accuracy.
The default residual tolerance is five pixels (`max_residual_pixels`). Bounds
from endpoints-only or partial traces are explicitly limited to observed vertices,
not guaranteed full-alignment bounds. No automatic overlay review, manual geometry
approval, or master-pipeline integration is implemented in this standalone stage.

### Map Bounds and Trained-Section Verification

Map interpretation uses schema version 2 and the versioned
`extract_map_alignments_v2` prompt. It extracts the actual map-frame rectangle
within the figure image. `geometry.map_extent` stores this pixel rectangle,
its evidence, a transformed geographic footprint and bounds where possible.
Frame bounds are distinct from the original PDF crop and each section trace.
Unknown CRS or inadequate grid anchors leave geographic bounds unresolved.
Old map interpretation caches are invalidated by the changed prompt/schema.

The standalone script reuses `is_figure_a_cross_section()` from the master
workflow, including its DINO/text-LLM decision rule and stability exclusions.
The master script itself is not imported. DINO is loaded lazily once per run.
Configure `dino_model_path`, `dino_threshold` (0.55), and
`dino_high_threshold` (0.85) in `RunConfig`. The checkpoint and compatible
PyTorch/torchvision and existing classifier dependencies must be available.
Classification failures remain unresolved and do not silently fall back to Azure.

Classifier text checks use `classifier_llm_base_url` and `classifier_llm_model`,
defaulting to the same Qwen/Ollama settings as the master workflow. These are
separate from the Azure deployment. `max_classifier_llm_calls` defaults to two;
their counter is separate from the shared Azure request budget. Model/endpoint
cost and availability depend on your configured service. Classification evidence
and results are cached using the image, text, checkpoint and classifier identity.

Candidate discovery uses explicit map references and the existing label/direction
matching. `max_section_candidates` defaults to six; `max_link_image_pixels` bounds
the map plus section images sent for relationship verification. Candidates beyond
these limits remain deferred, not rejected. The VLM verifies the relationship only:
it cannot replace a classifier rejection or generate new coordinates.

Per-map `section_verification.sections` records classifications, decisions and
locations. A verified alignment match receives `location.section_geometry`.
A verified map relationship without a recoverable trace may receive
`location.search_area`, explicitly scoped as `map_coverage_not_section_geometry`.
Unknown/rejected relationships receive neither. All geographic results remain
approximate and require review. `map_relevant` is true once a relationship is
verified, false for resolved negative cases, and null when not established.

Both Azure stages and successful classifications have separate caches. A rerun
can reuse map extraction and continue a deferred linking request. Raw source
images, section crops and a map overlay (cyan frame and colored alignment traces)
are retained beside the sidecar. The overlay is a review aid, not an accuracy test.
`map_requests`, `link_requests` and `classifier_statistics` expose actual activity.
The existing master database and BRO query behavior are unchanged.

Run the offline tests without Azure or network access:

```powershell
python -m pytest tests/test_extract_map_alignments.py -q -p no:cacheprovider
```
