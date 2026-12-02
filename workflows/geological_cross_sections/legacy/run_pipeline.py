"""
Full pipeline runner — execute all three steps in order.

Steps:
  1. docling_extract_figures.py     — extract all figures from PKLs → all_figures.ndjson
  2. collect_cross_section_figures.py — classify figures with Azure + DINO → cross_section_figures_finer.ndjson
  3. compare_geolocate_models.py    — run qwen3 vs Azure on each cross-section → comparison.csv

Usage:
  python run_pipeline.py

All stdout/stderr is printed to the console AND written to a timestamped log file
in the same directory so you can review it tomorrow.

If a step fails, the pipeline stops immediately and reports which step failed.
"""

import datetime
import subprocess
import sys
import pathlib

HERE = pathlib.Path(__file__).parent
XS = HERE.parent
PYTHON = sys.executable  # same interpreter that launched this script

STEPS = [
    ("Step 1/3 — Extract figures from PKLs", XS / "pdf_conversion" / "docling_extract_figures.py"),
    (
        "Step 2/3 — Classify cross-section figures (Azure + DINO)",
        XS / "database" / "collect_cross_section_figures.py",
    ),
    (
        "Step 3/3 — Compare geolocation models (qwen3 vs Azure)",
        HERE / "compare_geolocate_models.py",
    ),
]

LOG_FILE = (
    HERE / f"pipeline_run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
)

def run():
    log_lines = []

    def log(msg: str):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{timestamp}] {msg}"
        print(line)
        log_lines.append(line)
    log(f"Pipeline started — log file: {LOG_FILE.name}")
    log(f"Python: {PYTHON}")
    log("")
    overall_start = datetime.datetime.now()
    for label, script_path in STEPS:
        log("=" * 60)
        log(label)
        log(f"Script: {script_path.name}")
        log("=" * 60)
        step_start = datetime.datetime.now()
        # Run the script, streaming output live to console and capturing for log
        proc = subprocess.Popen(
            [PYTHON, str(script_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(HERE),
        )
        step_lines = []
        for line in proc.stdout:
            line = line.rstrip("\n")
            print(line)
            step_lines.append(line)
        proc.wait()
        elapsed = datetime.datetime.now() - step_start
        log_lines.extend(step_lines)
        if proc.returncode != 0:
            log(f"FAILED with exit code {proc.returncode} after {elapsed}")
            log("Pipeline aborted.")
            _write_log(LOG_FILE, log_lines)
            sys.exit(proc.returncode)
        log(f"Completed in {elapsed}")
        log("")
    total = datetime.datetime.now() - overall_start
    log("=" * 60)
    log(f"All steps completed successfully in {total}")
    log(
        f"Results in: P:\\11212711-ragsms5\\docs_from_kennisbank\\fab_test_subset\\figures\\comparison\\"
    )
    log("=" * 60)
    _write_log(LOG_FILE, log_lines)

def _write_log(path: pathlib.Path, lines: list[str]):
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nLog saved → {path}")

if __name__ == "__main__":
    run()
