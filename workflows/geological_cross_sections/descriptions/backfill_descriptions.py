"""Backfill LLM descriptions of cross-sections used by the ML model.

For every section in ``map_alignments.json`` the evidence (caption, VLM annotation,
text inside the figure, paragraphs citing the figure) is collected from the docling
document with ``collect_evidence`` and the LLM writes a <=200-word description.
Output ``section_descriptions.json`` is keyed ``"<report[:21]>|<fig_id>"``, the key of
the ML samples. Existing entries are kept unless ``--redo``.

    python backfill_descriptions.py --alignments ../../map_alignments.json \
        --docling-dir P:/.../docling --out section_descriptions.json
    python backfill_descriptions.py ... --dry-run      # caption only, no LLM
"""

import pathlib as _pl
import sys as _sys

_XS = _pl.Path(__file__).resolve().parents[1]
_sys.path.extend(str(p) for p in (_XS, *_XS.iterdir()) if p.is_dir() and p.name != "__pycache__" and str(p) not in _sys.path)
import argparse
import json
import pathlib
import pickle
import re

from describe_section import call_llm, clean_description, describe_cross_section


def record_key(doc: str, fig_id: str) -> str:
    return f"{doc[:21]}|{fig_id}"


def alignment_sections(path: str):
    """Yield unique ``(report, fig_id)`` pairs from map_alignments.json."""
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    seen = set()
    for report, doc in data["documents"].items():
        for m in doc["maps"].values():
            for al in m["geometry"].get("alignments", []):
                for fig_id, section in al.get("sections", {}).items():
                    if (report, fig_id) not in seen:
                        seen.add((report, fig_id))
                        yield report, fig_id, section.get("source") or {}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def find_docling_pkl(docling_dir: pathlib.Path, report: str) -> pathlib.Path | None:
    target = _norm(report[:-4] if report.lower().endswith(".pdf") else report)
    for p in docling_dir.glob("*.pkl"):
        if _norm(p.stem) == target or _norm(p.stem).startswith(target[:21]):
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alignments", required=True)
    ap.add_argument("--docling-dir", required=True)
    ap.add_argument("--out", default="section_descriptions.json")
    ap.add_argument("--provider", choices=["azure", "ollama"], default="azure")
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--model", default="llama3.3:latest")
    ap.add_argument("--dry-run", action="store_true", help="caption only, no LLM call")
    ap.add_argument("--redo", action="store_true", help="regenerate existing descriptions")
    args = ap.parse_args()

    from extract_figure_context import _text_cites_figure, collect_evidence

    out = pathlib.Path(args.out)
    result = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}

    llm = None
    if not args.dry_run:
        if args.provider == "azure":
            from map_alignment_vlm import AzureMapClient

            llm = AzureMapClient.from_environment(max_completion_tokens=1500)
        else:
            from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM

            llm = DeltaresOllamaLLM(base_url=args.base_url, model_name=args.model)

    docs = {}
    for report, fig_id, source in alignment_sections(args.alignments):
        key = record_key(report, fig_id)
        if key in result and not args.redo and result[key].get("description"):
            continue
        if report not in docs:
            pkl = find_docling_pkl(pathlib.Path(args.docling_dir), report)
            docs[report] = pickle.load(open(pkl, "rb")) if pkl else None
        doc = docs[report]
        if doc is None:
            print(f"{key}: docling pkl not found")
            continue
        evidence = collect_evidence(doc, fig_id)
        # docling does not link these captions; use the one found by the alignment pipeline
        # and the full figure number (e.g. "4-1") to find the citing paragraphs.
        caption = (source.get("caption") or "").strip()
        if caption and not evidence.get("layer_1_caption"):
            evidence["layer_1_caption"] = caption
        numbers = source.get("figure_numbers") or []
        if numbers:
            evidence["layer_2_citing_texts"] = [
                t.orig
                for t in doc.texts
                if t.orig and t.orig.strip() != caption and _text_cites_figure(t.orig, str(numbers[0]))
            ]
        if args.dry_run:
            desc, err = clean_description(evidence.get("layer_1_caption", "")), "dry-run"
        else:
            desc, err = describe_cross_section(call_llm, llm, evidence)
        result[key] = {
            "doc": report,
            "fig_id": fig_id,
            "description": desc,
            "error": err,
            "n_citing": len(evidence.get("layer_2_citing_texts") or []),
        }
        print(f"{key}: {len(desc.split())} words, {result[key]['n_citing']} citing ({err or 'ok'})")
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
