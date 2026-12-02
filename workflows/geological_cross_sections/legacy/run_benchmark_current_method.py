import json
import sys
import types
from datetime import datetime
from pathlib import Path

# Allow running this script directly from the repository root without installing as a package.
REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
_XS = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT, SRC_ROOT, *(p for p in (_XS, *_XS.iterdir()) if p.is_dir() and p.name != "__pycache__")):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# Compatibility for code that imports HumanMessage/SystemMessage from langchain.schema.
try:
    import langchain.schema  # noqa: F401
except ModuleNotFoundError:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    shim = types.ModuleType("langchain.schema")
    shim.AIMessage = AIMessage
    shim.ChatGeneration = ChatGeneration
    shim.ChatResult = ChatResult
    shim.HumanMessage = HumanMessage
    shim.SystemMessage = SystemMessage
    sys.modules["langchain.schema"] = shim

from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM
from collect_cross_section_figures import (
    indentify_cross_sections,
)
from docling_extract_figures import (
    collect_figures_from_docling_pickles,
    write_ndjson,
)

# -----------------------------
# Easy settings (edit these)
# -----------------------------
BENCHMARK_DIR = REPO_ROOT / "benchmark_cross_sections_docs"
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
BENCHMARK_RESULTS_ROOT = REPO_ROOT / "benchmark_results"
BENCHMARK_RUN_DIR = BENCHMARK_RESULTS_ROOT / "runs" / RUN_ID
ALL_FIGURES_OUT = BENCHMARK_RUN_DIR / "all_figures_current.ndjson"
CROSS_SECTIONS_OUT = BENCHMARK_RUN_DIR / "cross_section_figures_finer_current.ndjson"

OUTPUT_CROSS_SECTIONS_ROOT = REPO_ROOT / "output_cross_sections"
OUTPUT_CROPS_DIR = OUTPUT_CROSS_SECTIONS_ROOT / "runs" / RUN_ID

BASE_URL = "https://chat-api.directory.intra"
MODEL_NAME = "qwen3:latest"

# Set to True if you want PNG crops for predicted cross-sections.
PLOT_IMAGES = True

def main():
    BENCHMARK_RUN_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_CROPS_DIR.mkdir(parents=True, exist_ok=True)
    figures = collect_figures_from_docling_pickles(str(BENCHMARK_DIR))
    write_ndjson(figures, ALL_FIGURES_OUT)
    llm = DeltaresOllamaLLM(base_url=BASE_URL, model_name=MODEL_NAME)
    predicted = {}
    total_docs = len(figures)
    try:
        for idx, (doc_name, doc_figures) in enumerate(figures.items(), start=1):
            print(f"Running classifier for document {idx}/{total_docs}: {doc_name}")
            doc_predicted = indentify_cross_sections(
                {doc_name: doc_figures},
                llm,
                plot=PLOT_IMAGES,
                crop_output_dir=str(OUTPUT_CROPS_DIR),
            )
            if doc_name in doc_predicted:
                predicted[doc_name] = doc_predicted[doc_name]
            # Save after each document so manual stops keep partial progress.
            write_ndjson(predicted, CROSS_SECTIONS_OUT)
    except KeyboardInterrupt:
        print("Interrupted by user. Partial cross-section predictions were saved.")
    write_ndjson(predicted, CROSS_SECTIONS_OUT)
    # Convenience pointers to quickly locate most recent run artifacts.
    (BENCHMARK_RESULTS_ROOT / "latest_run.txt").write_text(RUN_ID, encoding="utf-8")
    (OUTPUT_CROSS_SECTIONS_ROOT / "latest_run.txt").write_text(RUN_ID, encoding="utf-8")
    run_info = {
        "run_id": RUN_ID,
        "benchmark_dir": str(BENCHMARK_DIR),
        "all_figures_ndjson": str(ALL_FIGURES_OUT),
        "predicted_ndjson": str(CROSS_SECTIONS_OUT),
        "crop_output_dir": str(OUTPUT_CROPS_DIR),
        "model_name": MODEL_NAME,
        "base_url": BASE_URL,
        "plot_images": PLOT_IMAGES,
    }
    (BENCHMARK_RUN_DIR / "run_info.json").write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Run ID: {RUN_ID}")
    print(f"Saved all figures: {ALL_FIGURES_OUT}")
    print(f"Saved cross-section predictions: {CROSS_SECTIONS_OUT}")
    print(f"Saved crop images: {OUTPUT_CROPS_DIR}")
    print(f"Documents processed: {len(figures)}")
    print(f"Predicted docs with cross-sections: {len(predicted)}")
    print(f"Predicted figures: {sum(len(v) for v in predicted.values())}")

if __name__ == "__main__":
    main()
