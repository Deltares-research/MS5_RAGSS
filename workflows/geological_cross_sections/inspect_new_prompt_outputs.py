
import json
import pickle
from datetime import datetime
from pathlib import Path

SRC_DIR = Path(
    "P:/11212711-ragsms5/benchmark_cross_sections_docs/converted_docs_new_vllm_prompt"
)
REPO_ROOT = Path(__file__).resolve().parents[2]
DOC_LIMIT = 3


def main() -> None:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = REPO_ROOT / "benchmark_results" / "new_prompt_review" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    pkl_files = sorted(SRC_DIR.glob("*.pkl"))[:DOC_LIMIT]
    if not pkl_files:
        raise FileNotFoundError(f"No PKLs found in {SRC_DIR}")

    rows = []
    summary = []

    for pkl_path in pkl_files:
        with pkl_path.open("rb") as f:
            data = pickle.load(f)

        pictures = getattr(data, "pictures", [])
        kept = 0

        for pic in pictures:
            captions = getattr(pic, "captions", [])
            annotations = getattr(pic, "annotations", [])
            if not captions or not annotations:
                continue

            cref = str(captions[0].cref)
            idx = int(cref.split("/")[-1])

            caption = getattr(data.texts[idx], "orig", "")
            annotation = getattr(annotations[0], "text", "")

            rows.append(
                {
                    "document": data.name,
                    "fig_id": pic.self_ref,
                    "caption": caption,
                    "annotation": annotation,
                }
            )
            kept += 1

        summary.append(
            {
                "document": data.name,
                "pictures_total": len(pictures),
                "figures_with_caption_and_annotation": kept,
            }
        )

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "figures_preview_first3.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
    )

    md_lines = ["# New Prompt Review (First 3 Documents)", ""]
    for s in summary:
        md_lines.append("## {}".format(s["document"]))
        md_lines.append("- Pictures total: {}".format(s["pictures_total"]))
        md_lines.append(
            "- Figures with caption+annotation: {}".format(
                s["figures_with_caption_and_annotation"]
            )
        )
        md_lines.append("")

        doc_rows = [r for r in rows if r["document"] == s["document"]]
        for r in doc_rows:
            md_lines.append("### {}".format(r["fig_id"]))
            md_lines.append("- Caption: {}".format(r["caption"]))
            md_lines.append("- Annotation: {}".format(r["annotation"]))
            md_lines.append("")

    (out_dir / "figures_preview_first3.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )

    print("Review folder:", out_dir)
    print("Docs reviewed:", len(pkl_files))
    print("Figure rows captured:", len(rows))


if __name__ == "__main__":
    main()
