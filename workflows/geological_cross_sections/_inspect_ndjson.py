import json

for path, label in [
    (
        r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\all_figures.ndjson",
        "all_figures",
    ),
    (
        r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\cross_section_figures_granite_or_gate.ndjson",
        "cross_section_figures",
    ),
]:
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    records = [json.loads(l) for l in lines]
    print(f"\n=== {label} ===")
    print(f"Total records: {len(records)}")
    r0 = records[0]
    print(f"Keys: {list(r0.keys())}")
    docs = list({r.get("doc_name", "?") for r in records})
    print(f"Unique docs: {len(docs)}")
    print(f"Sample docs: {docs[:3]}")
    for key in [
        "is_cross_section",
        "label",
        "score",
        "source",
        "classifier",
        "dino_label",
        "llm_label",
    ]:
        if key in r0:
            print(f"  field '{key}' = {r0[key]!r}")
    # show first record minus large fields
    small = {k: v for k, v in r0.items() if k not in ("annotation", "bbox")}
    print(f"First record (no annotation/bbox): {small}")
