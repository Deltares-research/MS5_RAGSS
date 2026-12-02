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

import pathlib as _pl
import sys as _sys

_XS = _pl.Path(__file__).resolve().parents[1]
_sys.path.extend(str(p) for p in (_XS, *_XS.iterdir()) if p.is_dir() and p.name != "__pycache__" and str(p) not in _sys.path)
import os as _os
import pathlib
import pickle
import platform as _platform
from datetime import datetime

from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM
from docling_extract_figures import extract_figures_from_document
from collect_cross_section_figures import is_figure_a_cross_section
from extract_figure_context import extract_figure_context, _is_stability_figure
from rag_store import RagStore, load_rag_stores
from data_extractor import extract_data_bro, extract_data_project_file

try:
    from dino_geo_inference import load_dino_geo_classifier
    _DINO_AVAILABLE = True
except ImportError:
    _DINO_AVAILABLE = False

# TODO: move the config blocks below (environment detection, paths, LLM, RAG stores,
#       test flags) to a shared config.py so that both this script and
#       extract_figure_context.py import from one place. Do this once the
#       pipeline has been validated end-to-end.

# ---------------------------------------------------------------------------
# Environment detection
# ---------------------------------------------------------------------------
# Automatically detected: True when running on the Linux cluster (HAL8),
# False when running locally on Windows.
# Override by setting the environment variable EXTRACT_ENV=cluster or =local.
_env_override = _os.environ.get("EXTRACT_ENV", "").lower()
if _env_override == "cluster":
    ON_CLUSTER = True
elif _env_override == "local":
    ON_CLUSTER = False
else:
    ON_CLUSTER = _platform.system() == "Linux"
print(f"Detected environment: {'CLUSTER (Linux)' if ON_CLUSTER else 'LOCAL (Windows)'}")
# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
if ON_CLUSTER:
    PKL_DIR = "/p/11212711-ragsms5/finegrained_cross_sections/docling"
    P_DRIVE_PDFs = "/p/11212711-ragsms5/finegrained_cross_sections/docs"
    OUTPUT_DIR = "/p/11212711-ragsms5/finegrained_cross_sections/extractions"
    DINO_MODEL = (
        "/p/11212711-ragsms5/dino_classifier/trained_dino_classifier/best_dino_geo.pth"
    )
    EMBEDDING_MODEL_PATH = "/p/11212711-ragsms5/embedding_model"
    _VECTORSTORE_BASE = "/p/archivedprojects/11211476-ragss/vectorstores"
else:
    PKL_DIR = r"P:\11212711-ragsms5\finegrained_cross_sections/docling"
    OUTPUT_DIR = r"P:\11212711-ragsms5\finegrained_cross_sections\extractions"
    DINO_MODEL = (
        r"P:\11212711-ragsms5\dino_classifier\trained_dino_classifier\best_dino_geo.pth"
    )
    P_DRIVE_PDFs = r"P:\11212711-ragsms5\finegrained_cross_sections\docs"
    EMBEDDING_MODEL_PATH = r"P:\11212711-ragsms5\embedding_model"
    _VECTORSTORE_BASE = r"P:\archivedprojects\11211476-ragss\vectorstores"

# ---------------------------------------------------------------------------
# LLM config
# ---------------------------------------------------------------------------
if ON_CLUSTER:
    LLM_BASE_URL = "http://localhost:11434"
    LLM_MODEL = "llama3.3:latest"
    LLM_MODEL_QWEN35 = "qwen3.6:latest"
else:
    LLM_BASE_URL = "https://chat-api.directory.intra"
    LLM_MODEL = "llama3.3:latest"
    LLM_MODEL_QWEN35 = "qwen3.5:latest"

LLM_PROVIDER = "qwen3.5"  # "azure" | "ollama" | "qwen3.5"
# NOTE: "azure" uses GPT-4o via dllmforge - avoid unless absolutely necessary (costs money).

# ---------------------------------------------------------------------------
# RAG stores
# ---------------------------------------------------------------------------
_RAG_STORE_CONFIGS: list[RagStore] = [
    RagStore(
        "dinoloket",
        path=f"{_VECTORSTORE_BASE}/faiss_index_dinoloket",
        query_for=("geo_data",),
    ),
    RagStore(
        "geology_nl",
        path=f"{_VECTORSTORE_BASE}/faiss_index_geology_nl",
        query_for=("geo_data", "geolocation"),
    ),
]

# ---------------------------------------------------------------------------
# Test / debug config
# ---------------------------------------------------------------------------
if ON_CLUSTER:
    TEST_MODE = False
    TEST_DOC_INDEX = None  # None = process all PKL files
else:
    TEST_MODE = True
    TEST_DOC_INDEX = 4  # single PKL index for local dev runs

# Env-var overrides (useful for SBATCH test runs)
# EXTRACT_TEST_MODE=1  -> force TEST_MODE=True
# EXTRACT_DOC_INDEX=N  -> process only pkl_files[N]
if _os.environ.get("EXTRACT_TEST_MODE", "").strip() == "1":
    TEST_MODE = True
_doc_idx_env = _os.environ.get("EXTRACT_DOC_INDEX", "").strip()
if _doc_idx_env:
    TEST_DOC_INDEX = int(_doc_idx_env)

# ---------------------------------------------------------------------------
# DINO thresholds
# ---------------------------------------------------------------------------
DINO_THRESHOLD = 0.55
DINO_HIGH_THRESHOLD = 0.85
OUTPUT_SCHEMA_VERSION = 1


def _to_builtin(value):
    """Recursively convert common objects to Python builtin serializable types."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, dict):
        return {str(_to_builtin(k)): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_builtin(v) for v in value]

    # Handle numpy-style scalars/arrays or similar objects without hard dependency.
    if hasattr(value, "item") and callable(value.item):
        try:
            return _to_builtin(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return _to_builtin(value.tolist())
        except Exception:
            pass
    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            return _to_builtin(value.to_dict())
        except Exception:
            pass

    return str(value)


def _build_output_payload(
    run_id,
    run_started_at,
    documents_by_name,
    documents_processed,
    documents_saved,
    figures_saved,
):
    """Build one canonical output object for the cross-section database."""
    return {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": run_started_at,
        "updated_at": datetime.now().isoformat(),
        "documents": documents_by_name,
        "summary": {
            "documents_processed": documents_processed,
            "documents_saved": documents_saved,
            "figures_saved": figures_saved,
        },
    }


def _save_output_checkpoint(output_pickle, payload):
    """Atomically rewrite the output so the file always contains one object."""
    tmp_pickle = output_pickle.with_suffix(f"{output_pickle.suffix}.tmp")
    with open(tmp_pickle, "wb") as f:
        pickle.dump(_to_builtin(payload), f)
    tmp_pickle.replace(output_pickle)

def set_up_llm():
    """Set up the LLM based on LLM_PROVIDER and cluster/local environment.
    Providers:
      "qwen3.5" - Qwen3 via Ollama (recommended: fast, good Dutch, reliable JSON)
      "ollama"  - Llama 3.3 70B via Ollama (slower but stronger general reasoning)
      "azure"   - GPT-4o via dllmforge / Azure OpenAI (avoid: costs money)
    """
    if LLM_PROVIDER == "azure":
        try:
            from dllmforge.langchain_api import LangchainAPI
        except ImportError:
            raise ImportError(
                "dllmforge is required for the 'azure' provider. Install it first."
            )
        llm = LangchainAPI(model_provider="azure-openai")
        print("LLM: GPT-4o (Azure OpenAI via dllmforge)")
        return llm
    elif LLM_PROVIDER == "qwen3.5":
        model = LLM_MODEL_QWEN35
    else:  # "ollama"
        model = LLM_MODEL
    llm = DeltaresOllamaLLM(base_url=LLM_BASE_URL, model_name=model)
    print(f"LLM: {model} @ {LLM_BASE_URL}")
    return llm

def set_up_dino():
    """Load the DINO geological classifier if available."""
    dino_bundle = None
    if _DINO_AVAILABLE:
        try:
            dino_bundle = load_dino_geo_classifier(DINO_MODEL)
            print(f"Loaded DINO classifier from {DINO_MODEL}")
        except Exception as exc:
            print(f"Could not load DINO classifier, continuing without it: {exc}")
    else:
        print("dino_geo_inference not available, running LLM-only.")
    return dino_bundle

if __name__ == "__main__":
    run_started_at = datetime.now().isoformat()
    print(f"Environment: {'CLUSTER (Linux)' if ON_CLUSTER else 'LOCAL (Windows)'}")
    print(f"LLM endpoint: {LLM_BASE_URL}")
    print(f"LLM provider: {LLM_PROVIDER}")
    print(f"PKL_DIR: {PKL_DIR}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")
    print(f"TEST_MODE: {TEST_MODE}")
    pathlib.Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    _run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_PICKLE = pathlib.Path(OUTPUT_DIR) / f"cross_sections_database_{_run_id}.pkl"
    print(f"Output pickle: {OUTPUT_PICKLE}")
    LOGGING = True
    PLOTTING = False
    pkl_files = sorted(pathlib.Path(PKL_DIR).glob("*.pkl"))
    print(f"Found {len(pkl_files)} PKL files in {PKL_DIR}")
    # Restrict to a single file in test / local mode
    if TEST_DOC_INDEX is not None:
        if TEST_DOC_INDEX >= len(pkl_files):
            raise IndexError(
                f"TEST_DOC_INDEX={TEST_DOC_INDEX} is out of range: only {len(pkl_files)} PKL files found in {PKL_DIR}"
            )
        pkl_files_to_process = [pkl_files[TEST_DOC_INDEX]]
        print(
            f"Test mode: processing only pkl_files[{TEST_DOC_INDEX}] = {pkl_files_to_process[0].name}"
        )
    else:
        pkl_files_to_process = pkl_files
        print(f"Full run: processing {len(pkl_files_to_process)} documents")
    print("Setting up LLM ...")
    llm = set_up_llm()
    print("Setting up DINO classifier ...")
    dino_bundle = set_up_dino()
    print("Loading embedding model and RAG stores ...")
    rag_stores = load_rag_stores(_RAG_STORE_CONFIGS, EMBEDDING_MODEL_PATH)
    print("All models loaded. Starting pipeline.")
    documents_by_name = {}
    total_docs_saved = 0
    total_figures_saved = 0
    len_pkl_files = len(pkl_files_to_process)
    counter = 0
    for pkl_file in pkl_files_to_process:
        doc_figures = {}
        with open(pkl_file, "rb") as f:
            data = pickle.load(f)
        counter += 1
        if LOGGING:
            print(
                f"Processing {counter}/{len_pkl_files}: {data.name} processing {len(data.pictures)} pictures"
            )
        doc_figures = extract_figures_from_document(
            data, doc_figures, pkl_file, plot=PLOTTING, p_drice_pdfs=P_DRIVE_PDFs
        )
        # Loop over all figures
        for doc_name, figures in doc_figures.items():
            print(
                f"Processing document: {doc_name}/{len(doc_figures)} with {len(figures)} figures"
            )
            doc_cross_section_figures = []
            last_record = None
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
                    logging=LOGGING,
                )
                if is_cross_section:
                    if _is_stability_figure(fig_info):
                        print(f"  → REJECTED: stability model figure (Plaxis/DStability/FEM), skipping {fig_id}")
                        continue
                    print(
                        f"  → ACCEPTED cross-section: {fig_id}. Extracting context ..."
                    )
                    last_record = extract_figure_context(
                        doc_name, fig_id, fig_info, data, llm, rag_stores=rag_stores
                    )
                    print(f"  → Extracting BRO data ...")
                    data_geo = extract_data_bro(
                        last_record, radius_distance=0.25, plot=False
                    )
                    print(
                        f"  → Done: {fig_id} | location={last_record.get('location') if last_record else 'N/A'}"
                    )
                    doc_cross_section_figures.append(
                        _to_builtin({
                            "fig_id": fig_id,
                            "fig_path": str(fig_path),
                            **({} if last_record is None else last_record),
                            "extracted_data": _to_builtin(data_geo),
                        })
                    )
            if doc_cross_section_figures:
                print(
                    f"Document {doc_name} contains {len(doc_cross_section_figures)} cross section figure(s), retrieving geolab data."
                )
                data_project = extract_data_project_file(
                    last_record, output_dir=OUTPUT_DIR, copy=False
                )
                doc_entry = _to_builtin({
                    "doc_name": doc_name,
                    "data_project": data_project,
                    "figures": doc_cross_section_figures,
                })
                documents_by_name[doc_name] = doc_entry
                total_docs_saved += 1
                total_figures_saved += len(doc_cross_section_figures)

                checkpoint_payload = _build_output_payload(
                    run_id=_run_id,
                    run_started_at=run_started_at,
                    documents_by_name=documents_by_name,
                    documents_processed=counter,
                    documents_saved=total_docs_saved,
                    figures_saved=total_figures_saved,
                )
                _save_output_checkpoint(OUTPUT_PICKLE, checkpoint_payload)
                print(f"  → Saved checkpoint for {doc_name} to {OUTPUT_PICKLE}")

    final_payload = _build_output_payload(
        run_id=_run_id,
        run_started_at=run_started_at,
        documents_by_name=documents_by_name,
        documents_processed=counter,
        documents_saved=total_docs_saved,
        figures_saved=total_figures_saved,
    )
    _save_output_checkpoint(OUTPUT_PICKLE, final_payload)
    print(
        f"\nDone. {total_docs_saved} document records ({total_figures_saved} figures total) → {OUTPUT_PICKLE}"
    )
