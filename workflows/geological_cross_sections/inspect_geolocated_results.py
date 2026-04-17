"""
Interactive inspector for geolocated_cross_sections.ndjson.

Walks through each record one by one, showing:
- Document name and figure ID
- Location result (status, confidence, layer, point, place name)
- Reasoning from the LLM
- Evidence that was fed to the LLM (layer by layer)
- Full raw LLM response (optional, press 'r' to show)

Controls:
  Enter    → next record
  r        → show full raw LLM response for current record
  e        → show full evidence for current record
  q        → quit
"""

import json
import pathlib
import textwrap

INPUT_NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\geolocated_cross_sections.ndjson"


def wrap(text, width=100, indent="    "):
    if not text:
        return f"{indent}(empty)"
    return textwrap.fill(
        str(text), width=width, initial_indent=indent, subsequent_indent=indent
    )


def print_location(loc):
    if loc is None:
        print("  Location: (null — JSON parse failed)")
        return
    print(f"  Status:     {loc.get('status', '?')}")
    print(f"  Confidence: {loc.get('confidence', '?')}")
    print(f"  Layer used: {loc.get('layer_used', '?')}")
    print(f"  Best point: {loc.get('best_point', None)}")
    print(f"  Line:       {loc.get('line', None)}")
    print(f"  Place name: {loc.get('place_name', None)}")
    print(f"  EPSG:       {loc.get('epsg', None)}")
    print(f"  Reasoning:")
    print(wrap(loc.get("reasoning", ""), indent="    "))


def print_evidence(ev):
    layers = [
        ("Layer 1 — Caption", ev.get("layer_1_caption")),
        ("Layer 1 — VLM annotation", ev.get("layer_1_annotation")),
        ("Layer 1 — Texts citing figure", ev.get("layer_1_citing_texts")),
        ("Layer 1 — Same-page body", ev.get("layer_1_same_page_body")),
        ("Layer 2 — All same-page text", ev.get("layer_2_same_page_all")),
        (
            "Layer 2 — Location figure captions",
            ev.get("layer_2_location_figure_captions"),
        ),
        ("Layer 3 — Location section text", ev.get("layer_3_location_section_texts")),
        ("Layer 4 — Filename", ev.get("layer_4_filename")),
    ]
    for label, value in layers:
        print(f"\n  [{label}]")
        if isinstance(value, list):
            if not value:
                print("    (empty)")
            else:
                for item in value[:5]:  # cap at 5 items for readability
                    print(wrap(item, indent="    "))
                if len(value) > 5:
                    print(f"    ... ({len(value) - 5} more items)")
        else:
            print(wrap(value, indent="    "))


def main():
    path = pathlib.Path(INPUT_NDJSON)
    if not path.exists():
        print(f"File not found: {INPUT_NDJSON}")
        return

    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    total = len(records)
    print(f"Loaded {total} records from {path.name}\n")
    print("Controls: Enter=next  r=raw LLM response  e=full evidence  q=quit\n")

    i = 0
    while i < total:
        rec = records[i]
        src = rec.get("source_fig_info", {})
        page_no = src.get("page_no")
        pdf_page = (page_no + 1) if page_no is not None else "?"
        caption = src.get("caption", "") or "(no caption)"
        annotation = src.get("annotation", "") or "(no annotation)"

        print("=" * 80)
        print(f"[{i+1}/{total}]  Doc: {rec['doc']}  |  Fig: {rec['fig_id']}")
        print(f"  PDF page:   {pdf_page}  (open PDF and go to page {pdf_page})")
        print(f"  Caption:    {caption}")
        print(f"  Annotation (VLM):")
        print(
            wrap(
                annotation[:300] + ("..." if len(annotation) > 300 else ""),
                indent="    ",
            )
        )
        print("=" * 80)
        print_location(rec.get("location"))

        cmd = input("\n> ").strip().lower()

        if cmd == "q":
            print("Bye.")
            break
        elif cmd == "r":
            print("\n--- Raw LLM response ---")
            print(rec.get("llm_raw_response", "(none)"))
            input("\n[Enter to continue]")
        elif cmd == "e":
            print("\n--- Evidence ---")
            print_evidence(rec.get("evidence", {}))
            input("\n[Enter to continue]")
        else:
            i += 1

    print(f"\nInspected {min(i, total)}/{total} records.")


if __name__ == "__main__":
    main()
