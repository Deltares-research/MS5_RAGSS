import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

# -----------------------------
# Easy settings (edit these)
# -----------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_RESULTS_ROOT = REPO_ROOT / "benchmark_results"
RUNS_DIR = BENCHMARK_RESULTS_ROOT / "runs"
BENCHMARK_CSV = (
    REPO_ROOT
    / "workflows"
    / "geological_cross_sections"
    / "benchmarks_cross_section.csv"
)
LEGACY_ALL_FIGURES_NDJSON = (
    REPO_ROOT / "benchmark_cross_sections_docs" / "all_figures_current.ndjson"
)
LEGACY_PREDICTED_NDJSON = (
    REPO_ROOT
    / "benchmark_cross_sections_docs"
    / "cross_section_figures_finer_current.ndjson"
)


def resolve_run_id():
    def has_required_inputs(run_dir: Path):
        return (run_dir / "all_figures_current.ndjson").exists() and (
            run_dir / "cross_section_figures_finer_current.ndjson"
        ).exists()

    latest_file = BENCHMARK_RESULTS_ROOT / "latest_run.txt"
    if latest_file.exists():
        run_id = latest_file.read_text(encoding="utf-8").strip()
        if run_id and has_required_inputs(RUNS_DIR / run_id):
            return run_id

    if not RUNS_DIR.exists():
        raise FileNotFoundError(
            "No benchmark runs found. Run run_benchmark_current_method.py first."
        )

    run_dirs = sorted(
        [d for d in RUNS_DIR.iterdir() if d.is_dir() and has_required_inputs(d)]
    )
    if not run_dirs:
        raise FileNotFoundError(
            "No benchmark runs found. Run run_benchmark_current_method.py first."
        )
    return run_dirs[-1].name


def read_ndjson_to_dict(path: Path):
    data = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for k, v in row.items():
                data[k] = v
    return data


def normalize_doc_name(doc_path: str):
    # Benchmark CSV uses full Windows paths; Docling keys use stem-like names.
    stem = Path(doc_path).stem
    return stem.replace("%20", " ")


def find_positive_figures_for_row(figures_for_doc, fig_num, label, page):
    fig_num = (fig_num or "").strip().lower()
    label = (label or "").strip().lower()

    # First try fig_num; if unusable, fall back to label text.
    lookup_text = fig_num
    if lookup_text in {"", "none", "nd"}:
        lookup_text = label

    if not lookup_text:
        return set()

    matched = set()
    for fig_id, fig_info in figures_for_doc.items():
        caption = (fig_info.get("caption") or "").lower()
        page_no = fig_info.get("page_no_0based")
        page_matches = page_no is not None and int(page_no) + 1 == page
        if page_matches and lookup_text in caption:
            matched.add(fig_id)

    if matched:
        return matched

    # Fallback: ignore page if there was no page-level match.
    for fig_id, fig_info in figures_for_doc.items():
        caption = (fig_info.get("caption") or "").lower()
        if lookup_text in caption:
            matched.add(fig_id)
    return matched


def save_confusion_matrix_plot(tp, fp, fn, tn, out_path: Path):
    if plt is None:
        return False

    matrix = [[tn, fp], [fn, tp]]
    labels = [["TN", "FP"], ["FN", "TP"]]

    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    im = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks([0, 1], labels=["Pred: No", "Pred: Yes"])
    ax.set_yticks([0, 1], labels=["Actual: No", "Actual: Yes"])
    ax.set_title("Confusion Matrix (Current Method)")

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{labels[i][j]}\n{matrix[i][j]}",
                ha="center",
                va="center",
                color="black",
                fontsize=10,
                fontweight="bold",
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def write_rows_to_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    legacy_mode = False
    try:
        run_id = resolve_run_id()
        output_dir = RUNS_DIR / run_id
        all_figures_ndjson = output_dir / "all_figures_current.ndjson"
        predicted_ndjson = output_dir / "cross_section_figures_finer_current.ndjson"
    except FileNotFoundError:
        if (
            not LEGACY_ALL_FIGURES_NDJSON.exists()
            or not LEGACY_PREDICTED_NDJSON.exists()
        ):
            raise
        legacy_mode = True
        run_id = f"legacy_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        output_dir = RUNS_DIR / run_id
        all_figures_ndjson = LEGACY_ALL_FIGURES_NDJSON
        predicted_ndjson = LEGACY_PREDICTED_NDJSON

    output_dir.mkdir(parents=True, exist_ok=True)
    (BENCHMARK_RESULTS_ROOT / "latest_run.txt").write_text(run_id, encoding="utf-8")

    if legacy_mode:
        # Snapshot legacy inputs so each run folder is self-contained.
        shutil.copy2(all_figures_ndjson, output_dir / "all_figures_current.ndjson")
        shutil.copy2(
            predicted_ndjson, output_dir / "cross_section_figures_finer_current.ndjson"
        )

    confusion_matrix_image = output_dir / "confusion_matrix_current.png"
    false_positives_csv = output_dir / "false_positives_current.csv"
    unmatched_positives_csv = output_dir / "unmatched_positive_rows_current.csv"

    if not all_figures_ndjson.exists() or not predicted_ndjson.exists():
        raise FileNotFoundError(
            f"Missing run input files in {output_dir}. "
            "Expected all_figures_current.ndjson and cross_section_figures_finer_current.ndjson."
        )

    all_figures = read_ndjson_to_dict(all_figures_ndjson)
    predicted = read_ndjson_to_dict(predicted_ndjson)

    positives_by_doc = {}
    unmatched_positive_rows = []

    with BENCHMARK_CSV.open("r", encoding="latin-1", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            doc_path = row.get("doc", "")
            if_cs = (row.get("if_cs") or "").strip().lower()
            if if_cs != "yes":
                continue

            doc_name = normalize_doc_name(doc_path)
            figures_for_doc = all_figures.get(doc_name, {})
            if not figures_for_doc:
                unmatched_positive_rows.append(
                    {
                        "doc": doc_name,
                        "fig_num": row.get("fig_num", ""),
                        "reason": "document not found in all_figures",
                    }
                )
                continue

            try:
                page = int(float(row.get("Page", "0") or 0))
            except ValueError:
                page = 0

            matches = find_positive_figures_for_row(
                figures_for_doc,
                row.get("fig_num", ""),
                row.get("label", ""),
                page,
            )

            if not matches:
                unmatched_positive_rows.append(
                    {
                        "doc": doc_name,
                        "fig_num": row.get("fig_num", ""),
                        "reason": "no matching figure in captions",
                    }
                )
                continue

            positives_by_doc.setdefault(doc_name, set()).update(matches)

    tp = 0
    fp = 0
    fn = 0
    tn = 0
    false_positive_rows = []

    docs = set(all_figures.keys())
    for doc_name in docs:
        figures_for_doc = all_figures.get(doc_name, {})
        all_ids = set(figures_for_doc.keys())
        pred_ids = set(predicted.get(doc_name, {}).keys())
        pos_ids = positives_by_doc.get(doc_name, set())

        tp_doc = len(pred_ids & pos_ids)
        fp_doc = len(pred_ids - pos_ids)
        fn_doc = len(pos_ids - pred_ids)
        tn_doc = len(all_ids) - tp_doc - fp_doc - fn_doc

        tp += tp_doc
        fp += fp_doc
        fn += fn_doc
        tn += tn_doc

        for fig_id in sorted(pred_ids - pos_ids):
            fig_info = figures_for_doc.get(fig_id, {})
            false_positive_rows.append(
                {
                    "doc": doc_name,
                    "fig_id": fig_id,
                    "page_no": fig_info.get("page_no_0based"),
                    "caption": fig_info.get("caption", ""),
                    "annotation": fig_info.get("annotation", ""),
                }
            )

    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    )
    accuracy = (tp + tn) / total if total else 0.0
    unmatched_yes = len(unmatched_positive_rows)
    adjusted_recall = (
        tp / (tp + fn + unmatched_yes) if (tp + fn + unmatched_yes) else 0.0
    )

    print("Confusion Matrix (figure-level):")
    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TN: {tn}")
    print(f"Total: {total}")
    print("")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"AdjRecall (incl unmatched yes as FN): {adjusted_recall:.4f}")
    print("")
    print(f"Unmatched positive benchmark rows: {unmatched_yes}")
    if unmatched_positive_rows:
        print("First 10 unmatched rows:")
        for row in unmatched_positive_rows[:10]:
            print(f"- {row['doc']} | {row['fig_num']} | {row['reason']}")

    write_rows_to_csv(
        false_positives_csv,
        false_positive_rows,
        ["doc", "fig_id", "page_no", "caption", "annotation"],
    )
    write_rows_to_csv(
        unmatched_positives_csv,
        unmatched_positive_rows,
        ["doc", "fig_num", "reason"],
    )
    print("")
    print(f"Run ID: {run_id}")
    if legacy_mode:
        print("Input mode: legacy (from benchmark_cross_sections_docs)")
    print(f"Saved false positives: {false_positives_csv}")
    print(f"Saved unmatched positives: {unmatched_positives_csv}")

    plotted = save_confusion_matrix_plot(tp, fp, fn, tn, confusion_matrix_image)
    if plotted:
        print(f"Saved confusion matrix image: {confusion_matrix_image}")
    else:
        print("Could not save confusion matrix image (matplotlib not available).")


if __name__ == "__main__":
    main()
