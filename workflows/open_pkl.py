from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import defaultdict
from datetime import datetime
from math import cos, pi, sin
from pathlib import Path
from typing import Any

# Set this if you want to run the script without passing a CLI path argument.
# Example:
# DEFAULT_PKL_PATH = r"P:\11212711-ragsms5\docs_from_kennisbank\converted_docs_new_vllm_prompt\11211511_033_0001.pkl"
DEFAULT_PKL_PATH = r"P:\11212711-ragsms5\docs_from_kennisbank\converted_docs_new_vllm_prompt\11211511_033_0001.pkl"


def _summarize_value(value: Any, max_items: int = 8) -> str:
    """Return a one-line summary for a Python value."""
    value_type = type(value).__name__

    if isinstance(value, dict):
        keys_preview = list(value.keys())[:max_items]
        return f"dict(len={len(value)}, keys_preview={keys_preview})"

    if isinstance(value, (list, tuple, set)):
        seq = list(value)
        preview_types = [type(item).__name__ for item in seq[:max_items]]
        return f"{value_type}(len={len(seq)}, item_types_preview={preview_types})"

    if isinstance(value, str):
        text = value.replace("\n", " ")
        if len(text) > 120:
            text = text[:117] + "..."
        return f"str(len={len(value)}, preview={text!r})"

    if isinstance(value, (int, float, bool, type(None))):
        return f"{value_type}({value!r})"

    return value_type


def _extract_picture_description(picture: Any) -> str:
    """Read description text from either current Docling meta or deprecated annotations."""
    meta = getattr(picture, "meta", None)
    if meta is not None:
        description = getattr(meta, "description", None)
        if description is not None:
            text = getattr(description, "text", None)
            if text:
                return str(text)

    annotations = getattr(picture, "annotations", None)
    if annotations:
        first = annotations[0]
        text = getattr(first, "text", None)
        if text:
            return str(text)
    return ""


def _get_picture_page_no(picture: Any) -> str:
    prov = getattr(picture, "prov", None) or []
    if not prov:
        return ""
    return str(getattr(prov[0], "page_no", ""))


def _get_picture_bbox_fields(picture: Any) -> dict[str, str]:
    prov = getattr(picture, "prov", None) or []
    if not prov:
        return {
            "bbox_l": "",
            "bbox_t": "",
            "bbox_r": "",
            "bbox_b": "",
            "bbox_coord_origin": "",
        }

    bbox = getattr(prov[0], "bbox", None)
    if bbox is None:
        return {
            "bbox_l": "",
            "bbox_t": "",
            "bbox_r": "",
            "bbox_b": "",
            "bbox_coord_origin": "",
        }

    return {
        "bbox_l": str(getattr(bbox, "l", "")),
        "bbox_t": str(getattr(bbox, "t", "")),
        "bbox_r": str(getattr(bbox, "r", "")),
        "bbox_b": str(getattr(bbox, "b", "")),
        "bbox_coord_origin": str(getattr(bbox, "coord_origin", "")),
    }


def _resolve_caption_texts(picture: Any, doc: Any) -> tuple[list[str], list[str]]:
    captions = getattr(picture, "captions", None) or []
    if not captions:
        return [], []

    refs: list[str] = []
    texts: list[str] = []
    doc_texts = list(getattr(doc, "texts", []) or [])

    for cap in captions:
        cref = str(getattr(cap, "cref", ""))
        refs.append(cref)
        text_value = ""
        if cref:
            try:
                idx = int(cref.split("/")[-1])
                if 0 <= idx < len(doc_texts):
                    text_value = str(getattr(doc_texts[idx], "orig", ""))
            except Exception:
                text_value = ""
        texts.append(text_value)

    return refs, texts


def _is_primitive(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool, type(None)))


def _iter_object_fields(obj: Any) -> list[tuple[str, Any]]:
    fields: list[tuple[str, Any]] = []
    for name in dir(obj):
        if name.startswith("_"):
            continue
        try:
            value = getattr(obj, name)
        except Exception:
            continue
        if callable(value):
            continue
        fields.append((name, value))
    return fields


def export_deep_schema_markdown(
    obj: Any,
    source_path: str | Path,
    out_md: str | Path,
    max_depth: int = 4,
    max_list_items: int = 8,
) -> Path:
    """
    Export a deep schema-style markdown report for nested PKL objects.

    This is designed to explain how pages/pictures/texts/tables/provenance and
    their substructures are connected.
    """
    out_path = Path(out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    type_counts: defaultdict[str, int] = defaultdict(int)
    type_paths: defaultdict[str, list[str]] = defaultdict(list)
    type_fields: defaultdict[str, dict[str, str]] = defaultdict(dict)
    visited: set[int] = set()

    def type_name(x: Any) -> str:
        t = type(x)
        return f"{t.__module__}.{t.__name__}"

    def record_type(x: Any, path: str) -> None:
        tn = type_name(x)
        type_counts[tn] += 1
        if len(type_paths[tn]) < 5 and path not in type_paths[tn]:
            type_paths[tn].append(path)

    def walk(x: Any, path: str, depth: int) -> None:
        record_type(x, path)
        if _is_primitive(x):
            return
        if depth >= max_depth:
            return

        xid = id(x)
        if xid in visited:
            return
        visited.add(xid)

        if isinstance(x, dict):
            for i, (k, v) in enumerate(x.items()):
                if i >= max_list_items:
                    break
                walk(v, f"{path}[{k!r}]", depth + 1)
            return

        if isinstance(x, (list, tuple, set)):
            seq = list(x)
            for i, item in enumerate(seq[:max_list_items]):
                walk(item, f"{path}[{i}]", depth + 1)
            return

        for field_name, field_value in _iter_object_fields(x):
            fv_type = type(field_value).__name__
            tn = type_name(x)
            if field_name not in type_fields[tn]:
                type_fields[tn][field_name] = fv_type
            walk(field_value, f"{path}.{field_name}", depth + 1)

    walk(obj, "root", 0)

    lines: list[str] = []
    lines.append("# Deep PKL Schema Report")
    lines.append("")
    lines.append(f"- Source: {Path(source_path)}")
    lines.append(f"- Root type: {type_name(obj)}")
    lines.append(f"- Max depth explored: {max_depth}")
    lines.append(f"- Max items sampled per list/dict/set: {max_list_items}")
    lines.append("")

    lines.append("## Top-Level Containers")
    lines.append("")
    lines.append("| Field | Type | Size |")
    lines.append("|---|---|---:|")
    for field_name, field_value in _iter_object_fields(obj):
        size = ""
        if isinstance(field_value, (list, tuple, set, dict)):
            try:
                size = str(len(field_value))
            except Exception:
                size = ""
        lines.append(f"| {field_name} | {type(field_value).__name__} | {size} |")
    lines.append("")

    lines.append("## Type Catalog")
    lines.append("")
    lines.append("| Type | Seen | Example Paths |")
    lines.append("|---|---:|---|")
    for tn in sorted(type_counts.keys()):
        paths = "<br>".join(type_paths[tn]) if type_paths[tn] else ""
        lines.append(f"| {tn} | {type_counts[tn]} | {paths} |")
    lines.append("")

    lines.append("## Type Field Reference")
    lines.append("")
    lines.append(
        "Below, each type lists the non-callable fields discovered during traversal. "
        "Use this to understand what each object points to."
    )
    lines.append("")

    for tn in sorted(type_counts.keys()):
        fields = type_fields.get(tn, {})
        lines.append(f"### {tn}")
        lines.append("")
        if not fields:
            lines.append("No non-callable fields discovered at this depth.")
            lines.append("")
            continue
        lines.append("| Field | Value Type |")
        lines.append("|---|---|")
        for field_name in sorted(fields.keys()):
            lines.append(f"| {field_name} | {fields[field_name]} |")
        lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- parent/children/self_ref fields usually encode graph-style links between document nodes."
    )
    lines.append(
        "- prov fields usually store provenance such as page_no and bbox for geometry/location."
    )
    lines.append(
        "- meta fields often store generated descriptions (for pictures) and auxiliary metadata."
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Deep schema markdown written: {out_path}")
    return out_path


def export_structure_markdown(
    obj: Any,
    source_path: str | Path,
    out_md: str | Path,
    max_attrs: int = 120,
    max_items: int = 40,
) -> Path:
    """Export a navigable markdown report describing object structure."""
    out_path = Path(out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# PKL Structure Report")
    lines.append("")
    lines.append(f"- Source: {Path(source_path)}")
    lines.append(f"- Root type: {type(obj).__name__}")
    lines.append("")

    if hasattr(obj, "name"):
        lines.append("## Document Summary")
        lines.append("")
        lines.append(f"- Document name: {getattr(obj, 'name')}")
        if hasattr(obj, "texts"):
            lines.append(f"- Text blocks: {len(getattr(obj, 'texts', []) or [])}")
        if hasattr(obj, "pictures"):
            lines.append(f"- Pictures: {len(getattr(obj, 'pictures', []) or [])}")
        lines.append("")

    if isinstance(obj, dict):
        lines.append("## Top-level Dictionary")
        lines.append("")
        lines.append("| Key | Value Type | Summary |")
        lines.append("|---|---|---|")
        entries = list(obj.items())
        limit = len(entries) if max_items <= 0 else min(len(entries), max_items)
        for key, value in entries[:limit]:
            summary = _summarize_value(value, max_items=8).replace("|", "\\|")
            lines.append(f"| {key} | {type(value).__name__} | {summary} |")
        if limit < len(entries):
            lines.append("")
            lines.append(
                f"_... {len(entries) - limit} more dictionary entries not shown._"
            )
        lines.append("")

    elif isinstance(obj, (list, tuple, set)):
        lines.append(f"## Top-level {type(obj).__name__}")
        lines.append("")
        seq = list(obj)
        limit = len(seq) if max_items <= 0 else min(len(seq), max_items)
        lines.append("| Index | Item Type | Summary |")
        lines.append("|---|---|---|")
        for i, item in enumerate(seq[:limit]):
            summary = _summarize_value(item, max_items=8).replace("|", "\\|")
            lines.append(f"| {i} | {type(item).__name__} | {summary} |")
        if limit < len(seq):
            lines.append("")
            lines.append(f"_... {len(seq) - limit} more sequence items not shown._")
        lines.append("")

    lines.append("## Root Attributes")
    lines.append("")
    attrs = [a for a in dir(obj) if not a.startswith("_")]
    attrs = sorted(attrs)
    lines.append("| Attribute | Type | Summary |")
    lines.append("|---|---|---|")
    shown = 0
    for attr in attrs:
        if shown >= max_attrs:
            break
        try:
            value = getattr(obj, attr)
        except Exception as exc:
            escaped = str(exc).replace("|", "\\|")
            lines.append(f"| {attr} | unreadable | {escaped} |")
            shown += 1
            continue
        if callable(value):
            continue
        summary = _summarize_value(value, max_items=8).replace("|", "\\|")
        lines.append(f"| {attr} | {type(value).__name__} | {summary} |")
        shown += 1
    if len(attrs) > shown:
        lines.append("")
        lines.append(f"_... up to {max_attrs} non-callable attributes shown._")
    lines.append("")

    if hasattr(obj, "pictures"):
        lines.append("## Picture Fields")
        lines.append("")
        lines.append(
            "| picture_index | self_ref | page_no | has_caption | caption_count | has_annotation | has_meta_description | hint |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        pictures = list(getattr(obj, "pictures", []) or [])
        limit = len(pictures) if max_items <= 0 else min(len(pictures), max_items)
        for idx, pic in enumerate(pictures[:limit]):
            captions = getattr(pic, "captions", None) or []
            annotations = getattr(pic, "annotations", None) or []
            meta = getattr(pic, "meta", None)
            meta_desc = getattr(meta, "description", None) if meta is not None else None
            meta_text = (
                getattr(meta_desc, "text", None) if meta_desc is not None else None
            )
            hint = _picture_label_hint(_extract_picture_description(pic)).replace(
                "|", "\\|"
            )
            lines.append(
                "| "
                f"{idx} | {str(getattr(pic, 'self_ref', ''))} | {_get_picture_page_no(pic)} | "
                f"{bool(captions)} | {len(captions)} | {bool(annotations)} | {bool(meta_text)} | {hint} |"
            )
        if limit < len(pictures):
            lines.append("")
            lines.append(f"_... {len(pictures) - limit} more pictures not shown._")
        lines.append("")

    if hasattr(obj, "export_to_markdown"):
        try:
            doc_md = obj.export_to_markdown()
            if isinstance(doc_md, str) and doc_md.strip():
                lines.append("## Docling Markdown Preview")
                lines.append("")
                lines.append(
                    "The first 3000 characters from export_to_markdown() are shown below."
                )
                lines.append("")
                lines.append("```markdown")
                lines.append(doc_md[:3000])
                lines.append("```")
                lines.append("")
        except Exception as exc:
            lines.append("## Docling Markdown Preview")
            lines.append("")
            lines.append(f"Could not call export_to_markdown(): {exc}")
            lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Structure markdown written: {out_path}")
    return out_path


def export_docling_markdown(obj: Any, out_md: str | Path) -> Path | None:
    """Export full document markdown via Docling's export_to_markdown() when available."""
    if not hasattr(obj, "export_to_markdown"):
        print("No export_to_markdown() on object; Docling markdown export skipped.")
        return None

    out_path = Path(out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        doc_md = obj.export_to_markdown()
    except Exception as exc:
        print(f"Could not call export_to_markdown(): {exc}")
        return None

    if not isinstance(doc_md, str):
        doc_md = str(doc_md)

    out_path.write_text(doc_md, encoding="utf-8")
    print(f"Docling markdown written: {out_path}")
    return out_path


def export_docling_pictures_csv(doc: Any, out_csv: str | Path) -> Path | None:
    """Export one CSV row per picture with fields useful for full manual review."""
    if not hasattr(doc, "pictures"):
        print("No .pictures attribute found; CSV export skipped.")
        return None

    pictures = list(getattr(doc, "pictures", []) or [])
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc_name = str(getattr(doc, "name", ""))

    fieldnames = [
        "doc_name",
        "picture_index",
        "self_ref",
        "page_no",
        "bbox_l",
        "bbox_t",
        "bbox_r",
        "bbox_b",
        "bbox_coord_origin",
        "has_caption",
        "caption_count",
        "caption_refs",
        "caption_texts",
        "has_annotation",
        "annotation_count",
        "annotation_texts",
        "has_meta_description",
        "meta_model",
        "meta_description_text",
        "hint",
    ]

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, pic in enumerate(pictures):
            captions = getattr(pic, "captions", None) or []
            annotations = getattr(pic, "annotations", None) or []
            meta = getattr(pic, "meta", None)
            meta_desc = getattr(meta, "description", None) if meta is not None else None
            meta_text = str(getattr(meta_desc, "text", "") or "")
            meta_model = str(getattr(meta_desc, "created_by", "") or "")
            ann_texts = [str(getattr(a, "text", "") or "") for a in annotations]
            cap_refs, cap_texts = _resolve_caption_texts(pic, doc)
            description_text = _extract_picture_description(pic)
            bbox_fields = _get_picture_bbox_fields(pic)

            writer.writerow(
                {
                    "doc_name": doc_name,
                    "picture_index": idx,
                    "self_ref": str(getattr(pic, "self_ref", "") or ""),
                    "page_no": _get_picture_page_no(pic),
                    **bbox_fields,
                    "has_caption": bool(captions),
                    "caption_count": len(captions),
                    "caption_refs": " || ".join(cap_refs),
                    "caption_texts": " || ".join(cap_texts),
                    "has_annotation": bool(annotations),
                    "annotation_count": len(annotations),
                    "annotation_texts": " || ".join(ann_texts),
                    "has_meta_description": bool(meta_text),
                    "meta_model": meta_model,
                    "meta_description_text": meta_text,
                    "hint": _picture_label_hint(description_text),
                }
            )

    print(f"CSV written: {out_path} ({len(pictures)} picture rows)")
    return out_path


def export_docling_pictures_jsonl(doc: Any, out_jsonl: str | Path) -> Path | None:
    """Export one JSON object per picture for detailed inspection."""
    if not hasattr(doc, "pictures"):
        print("No .pictures attribute found; JSONL export skipped.")
        return None

    pictures = list(getattr(doc, "pictures", []) or [])
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc_name = str(getattr(doc, "name", ""))

    with out_path.open("w", encoding="utf-8") as f:
        for idx, pic in enumerate(pictures):
            cap_refs, cap_texts = _resolve_caption_texts(pic, doc)
            annotations = getattr(pic, "annotations", None) or []
            ann_texts = [str(getattr(a, "text", "") or "") for a in annotations]
            bbox_fields = _get_picture_bbox_fields(pic)

            raw_picture: Any
            try:
                if hasattr(pic, "model_dump"):
                    raw_picture = pic.model_dump(mode="json")
                else:
                    raw_picture = json.loads(
                        json.dumps(
                            pic, default=lambda o: getattr(o, "__dict__", str(o))
                        )
                    )
            except Exception:
                raw_picture = str(pic)

            record = {
                "doc_name": doc_name,
                "picture_index": idx,
                "self_ref": str(getattr(pic, "self_ref", "") or ""),
                "page_no": _get_picture_page_no(pic),
                **bbox_fields,
                "caption_refs": cap_refs,
                "caption_texts": cap_texts,
                "annotation_texts": ann_texts,
                "meta_description_text": _extract_picture_description(pic),
                "hint": _picture_label_hint(_extract_picture_description(pic)),
                "raw_picture": raw_picture,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"JSONL written: {out_path} ({len(pictures)} picture records)")
    return out_path


def _get_item_page_no(item: Any) -> str:
    prov = getattr(item, "prov", None) or []
    if not prov:
        return ""
    return str(getattr(prov[0], "page_no", ""))


def _get_text_item_content(item: Any, max_chars: int = 500) -> str:
    content = ""
    for field_name in ("orig", "text", "content"):
        value = getattr(item, field_name, None)
        if value:
            content = str(value)
            break
    content = content.replace("\n", " ").strip()
    if len(content) > max_chars:
        content = content[: max_chars - 3] + "..."
    return content


def export_docling_text_items_csv(doc: Any, out_csv: str | Path) -> Path | None:
    """Export all text items (titles, headings, paragraphs, etc.) to CSV."""
    if not hasattr(doc, "texts"):
        print("No .texts attribute found; text-items CSV export skipped.")
        return None

    text_items = list(getattr(doc, "texts", []) or [])
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc_name = str(getattr(doc, "name", ""))

    fieldnames = [
        "doc_name",
        "text_index",
        "self_ref",
        "label",
        "page_no",
        "parent",
        "children_count",
        "content_preview",
    ]

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, item in enumerate(text_items):
            children = getattr(item, "children", None) or []
            writer.writerow(
                {
                    "doc_name": doc_name,
                    "text_index": idx,
                    "self_ref": str(getattr(item, "self_ref", "") or ""),
                    "label": str(getattr(item, "label", "") or ""),
                    "page_no": _get_item_page_no(item),
                    "parent": str(getattr(item, "parent", "") or ""),
                    "children_count": len(children),
                    "content_preview": _get_text_item_content(item),
                }
            )

    print(f"Text-items CSV written: {out_path} ({len(text_items)} rows)")
    return out_path


def export_docling_outline_markdown(doc: Any, out_md: str | Path) -> Path | None:
    """Export a title/header-focused outline to markdown."""
    if not hasattr(doc, "texts"):
        print("No .texts attribute found; outline markdown export skipped.")
        return None

    text_items = list(getattr(doc, "texts", []) or [])
    out_path = Path(out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    heading_terms = (
        "title",
        "header",
        "heading",
        "subtitle",
        "section",
        "chapter",
    )

    lines: list[str] = []
    lines.append("# Docling Text Outline")
    lines.append("")
    lines.append(f"- Document: {getattr(doc, 'name', '')}")
    lines.append(f"- Total text items: {len(text_items)}")
    lines.append("")

    label_counts: defaultdict[str, int] = defaultdict(int)
    for item in text_items:
        label_counts[str(getattr(item, "label", "") or "")] += 1

    lines.append("## Label Counts")
    lines.append("")
    lines.append("| label | count |")
    lines.append("|---|---:|")
    for label in sorted(label_counts.keys()):
        lines.append(f"| {label} | {label_counts[label]} |")
    lines.append("")

    lines.append("## Heading-like Items")
    lines.append("")
    lines.append("| text_index | page | label | self_ref | parent | content |")
    lines.append("|---:|---:|---|---|---|---|")

    for idx, item in enumerate(text_items):
        label = str(getattr(item, "label", "") or "")
        label_low = label.lower()
        if not any(term in label_low for term in heading_terms):
            continue
        content = _get_text_item_content(item, max_chars=220).replace("|", "\\|")
        lines.append(
            "| "
            f"{idx} | {_get_item_page_no(item)} | {label} | "
            f"{str(getattr(item, 'self_ref', '') or '')} | "
            f"{str(getattr(item, 'parent', '') or '')} | {content} |"
        )
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Outline markdown written: {out_path}")
    return out_path


def _iter_graph_items(doc: Any) -> list[Any]:
    """Collect common Docling node collections for graph extraction."""
    collections = [
        "pages",
        "texts",
        "pictures",
        "tables",
        "groups",
        "key_value_items",
        "form_items",
        "list_items",
    ]
    items: list[Any] = []
    for name in collections:
        value = getattr(doc, name, None)
        if not value:
            continue
        try:
            seq = list(value)
        except Exception:
            continue
        items.extend(seq)
    return items


def _ref_kind(ref: str) -> str:
    if not ref:
        return "unknown"
    if ref.startswith("page:"):
        return "page"
    if ref.startswith("#/"):
        parts = ref.split("/")
        if len(parts) >= 2:
            return parts[1]
    return "other"


def _short_ref(ref: str) -> str:
    if len(ref) <= 28:
        return ref
    return ref[:12] + "..." + ref[-12:]


def build_document_graph(doc: Any) -> tuple[dict[str, dict[str, str]], list[tuple[str, str, str]]]:
    """
    Build a graph view from Docling nodes.

    Returns
    -------
    nodes: dict[node_ref, {kind, label}]
    edges: list[(source_ref, target_ref, relation)]
    """
    nodes: dict[str, dict[str, str]] = {}
    edges: list[tuple[str, str, str]] = []

    for item in _iter_graph_items(doc):
        self_ref = str(getattr(item, "self_ref", "") or "")
        if not self_ref:
            continue

        nodes.setdefault(
            self_ref,
            {
                "kind": _ref_kind(self_ref),
                "label": _short_ref(self_ref),
            },
        )

        parent = str(getattr(item, "parent", "") or "")
        if parent:
            nodes.setdefault(parent, {"kind": _ref_kind(parent), "label": _short_ref(parent)})
            edges.append((parent, self_ref, "parent_of"))

        children = getattr(item, "children", None) or []
        for child in children:
            cref = str(child)
            if not cref:
                continue
            nodes.setdefault(cref, {"kind": _ref_kind(cref), "label": _short_ref(cref)})
            edges.append((self_ref, cref, "child_of"))

        captions = getattr(item, "captions", None) or []
        for cap in captions:
            cref = str(getattr(cap, "cref", "") or "")
            if not cref:
                continue
            nodes.setdefault(cref, {"kind": _ref_kind(cref), "label": _short_ref(cref)})
            edges.append((self_ref, cref, "caption_ref"))

        prov = getattr(item, "prov", None) or []
        if prov:
            page_no = getattr(prov[0], "page_no", None)
            if page_no is not None:
                page_ref = f"page:{page_no}"
                nodes.setdefault(page_ref, {"kind": "page", "label": page_ref})
                edges.append((self_ref, page_ref, "on_page"))

    # Remove duplicate edges while preserving order.
    seen: set[tuple[str, str, str]] = set()
    unique_edges: list[tuple[str, str, str]] = []
    for edge in edges:
        if edge in seen:
            continue
        seen.add(edge)
        unique_edges.append(edge)

    return nodes, unique_edges


def export_document_graph_plot(
    doc: Any,
    out_png: str | Path,
    max_nodes: int = 400,
    max_labels: int = 100,
) -> Path | None:
    """Plot the document graph as a PNG using a circular layout."""
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"matplotlib not available, graph plot skipped: {exc}")
        return None

    nodes, edges = build_document_graph(doc)
    if not nodes:
        print("No graph nodes found; graph plot skipped.")
        return None

    ordered_nodes = list(nodes.keys())
    if max_nodes > 0:
        ordered_nodes = ordered_nodes[:max_nodes]
    node_set = set(ordered_nodes)
    filtered_edges = [e for e in edges if e[0] in node_set and e[1] in node_set]

    n = len(ordered_nodes)
    if n == 0:
        print("No graph nodes left after filtering; graph plot skipped.")
        return None

    # Circular layout: robust and dependency-light for moderately large graphs.
    positions: dict[str, tuple[float, float]] = {}
    for i, node_ref in enumerate(ordered_nodes):
        angle = 2.0 * pi * (i / n)
        positions[node_ref] = (cos(angle), sin(angle))

    color_map = {
        "page": "#1f77b4",
        "texts": "#2ca02c",
        "pictures": "#d62728",
        "tables": "#9467bd",
        "groups": "#ff7f0e",
        "other": "#7f7f7f",
        "unknown": "#bcbd22",
    }

    fig, ax = plt.subplots(figsize=(12, 12), dpi=160)

    for src, dst, rel in filtered_edges:
        x1, y1 = positions[src]
        x2, y2 = positions[dst]
        if rel == "parent_of":
            edge_color = "#777777"
        elif rel == "caption_ref":
            edge_color = "#17becf"
        elif rel == "on_page":
            edge_color = "#1f77b4"
        else:
            edge_color = "#aaaaaa"
        ax.plot([x1, x2], [y1, y2], color=edge_color, alpha=0.25, linewidth=0.6, zorder=1)

    grouped_x: defaultdict[str, list[float]] = defaultdict(list)
    grouped_y: defaultdict[str, list[float]] = defaultdict(list)
    for node_ref in ordered_nodes:
        kind = nodes[node_ref].get("kind", "other")
        x, y = positions[node_ref]
        grouped_x[kind].append(x)
        grouped_y[kind].append(y)

    for kind, xs in grouped_x.items():
        ys = grouped_y[kind]
        ax.scatter(
            xs,
            ys,
            s=20,
            alpha=0.9,
            color=color_map.get(kind, color_map["other"]),
            label=f"{kind} ({len(xs)})",
            zorder=2,
        )

    label_nodes = ordered_nodes[: max(0, max_labels)]
    for node_ref in label_nodes:
        x, y = positions[node_ref]
        ax.text(
            x,
            y,
            nodes[node_ref].get("label", _short_ref(node_ref)),
            fontsize=6,
            alpha=0.85,
            ha="center",
            va="center",
            zorder=3,
        )

    doc_name = str(getattr(doc, "name", "document"))
    ax.set_title(f"Docling Graph: {doc_name} (nodes={n}, edges={len(filtered_edges)})")
    ax.set_axis_off()
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Graph PNG written: {out_path}")
    return out_path


def _picture_label_hint(text: str) -> str:
    """Simple heuristic label to quickly scan likely figure types."""
    low = text.lower()
    if not low:
        return "no-description"
    if any(term in low for term in ["cross section", "cross-section", "dwarsprofiel"]):
        if any(
            term in low
            for term in [
                "soil",
                "borehole",
                "geotechn",
                "litholog",
                "stratigra",
                "grond",
                "laag",
            ]
        ):
            return "likely-geotech-cross-section"
        return "cross-section-mention"
    if any(term in low for term in ["map", "satellite", "aerial"]):
        return "map-or-aerial"
    return "other"


def print_docling_picture_report(
    doc: Any, max_pictures: int = 25, text_preview: int = 140
) -> None:
    """Print a table-like report of Docling picture fields useful for filtering decisions."""
    if not hasattr(doc, "pictures"):
        print("No .pictures attribute found; skipping Docling picture report.")
        return

    pictures = list(getattr(doc, "pictures", []))
    if max_pictures <= 0:
        max_pictures = len(pictures)
    print("-" * 88)
    print(f"Docling picture report (showing up to {max_pictures} of {len(pictures)}):")
    print(
        "idx | page | has_caption | has_annotation | has_meta_desc | hint                          | preview"
    )
    print("-" * 88)

    with_caption = 0
    with_annotation = 0
    with_meta_desc = 0

    for idx, pic in enumerate(pictures[:max_pictures]):
        captions = getattr(pic, "captions", None) or []
        annotations = getattr(pic, "annotations", None) or []
        meta = getattr(pic, "meta", None)
        meta_desc = getattr(meta, "description", None) if meta is not None else None
        meta_text = getattr(meta_desc, "text", None) if meta_desc is not None else None

        has_caption = bool(captions)
        has_annotation = bool(annotations)
        has_meta_desc = bool(meta_text)
        if has_caption:
            with_caption += 1
        if has_annotation:
            with_annotation += 1
        if has_meta_desc:
            with_meta_desc += 1

        description_text = _extract_picture_description(pic)
        hint = _picture_label_hint(description_text)
        preview = description_text.replace("\n", " ").strip()
        if len(preview) > text_preview:
            preview = preview[: text_preview - 3] + "..."
        if not preview:
            preview = "-"

        page_no = "-"
        prov = getattr(pic, "prov", None) or []
        if prov:
            page_no = getattr(prov[0], "page_no", "-")

        print(
            f"{idx:>3} | {str(page_no):>4} | {str(has_caption):>11} | {str(has_annotation):>14} | "
            f"{str(has_meta_desc):>12} | {hint:<29} | {preview}"
        )

    if len(pictures) > max_pictures:
        print(f"... ({len(pictures) - max_pictures} more pictures not shown)")

    print("-" * 88)
    print(
        f"Totals: pictures={len(pictures)}, with_caption={with_caption}, "
        f"with_annotation={with_annotation}, with_meta_description={with_meta_desc}"
    )


def explore_pkl_file(
    pkl_path: str | Path,
    max_attrs: int = 40,
    max_items: int = 8,
    show_private: bool = False,
) -> Any:
    """
    Load a pickle file and print an inspectable summary of its contents.

    Parameters
    ----------
    pkl_path:
            Path to the pickle file.
    max_attrs:
            Maximum number of object attributes to print.
    max_items:
            Maximum items/keys to preview in collections.
    show_private:
            Whether to include private attributes (starting with '_').

    Returns
    -------
    Any
            The unpickled Python object, so it can be used interactively.
    """
    path = Path(pkl_path)
    if not path.exists():
        raise FileNotFoundError(f"PKL file not found: {path}")

    with path.open("rb") as f:
        obj = pickle.load(f)
    print("=" * 88)
    print(f"PKL: {path}")
    print(f"Root type: {type(obj).__name__}")
    print(f"Root summary: {_summarize_value(obj, max_items=max_items)}")

    if hasattr(obj, "name"):
        print(f"Document name: {getattr(obj, 'name')}")
    if hasattr(obj, "texts"):
        texts = getattr(obj, "texts", [])
        print(f"Text blocks: {len(texts)}")
    if hasattr(obj, "pictures"):
        pictures = getattr(obj, "pictures", [])
        print(f"Pictures: {len(pictures)}")

    if isinstance(obj, dict):
        effective_max_items = len(obj) if max_items <= 0 else max_items
        print("-" * 88)
        print("Top-level dictionary preview:")
        for idx, (key, value) in enumerate(obj.items()):
            if idx >= effective_max_items:
                print(f"... ({len(obj) - effective_max_items} more entries)")
                break
            print(
                f"  [{idx}] key={key!r} -> {_summarize_value(value, max_items=max_items)}"
            )

    elif isinstance(obj, (list, tuple, set)):
        seq = list(obj)
        effective_max_items = len(seq) if max_items <= 0 else max_items
        print("-" * 88)
        print(f"Top-level {type(obj).__name__} preview:")
        for idx, item in enumerate(seq[:effective_max_items]):
            print(f"  [{idx}] {_summarize_value(item, max_items=max_items)}")
        if len(seq) > effective_max_items:
            print(f"... ({len(seq) - effective_max_items} more items)")

    else:
        attrs = [a for a in dir(obj) if show_private or not a.startswith("_")]
        attrs = sorted(attrs)
        print("-" * 88)
        print(f"Attribute preview ({min(len(attrs), max_attrs)} of {len(attrs)}):")
        for attr in attrs[:max_attrs]:
            try:
                value = getattr(obj, attr)
                print(f"  .{attr}: {_summarize_value(value, max_items=max_items)}")
            except Exception as exc:
                print(f"  .{attr}: <unreadable: {exc}>")
        if len(attrs) > max_attrs:
            print(f"... ({len(attrs) - max_attrs} more attributes)")

    print_docling_picture_report(obj, max_pictures=max_items)

    print("=" * 88)
    return obj


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Open and inspect a PKL file.",
        epilog=(
            "Path priority: (1) positional CLI path, (2) DEFAULT_PKL_PATH in this file.\n"
            'Example: python workflows/open_pkl.py "P:\\some\\file.pkl"'
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=DEFAULT_PKL_PATH,
        help="Path to a .pkl file. If omitted, DEFAULT_PKL_PATH at the top of this file is used.",
    )
    parser.add_argument(
        "--max-attrs",
        type=int,
        default=50,
        help="Maximum number of attributes to preview for object roots",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=20,
        help="Maximum number of top-level items/pictures to preview",
    )
    parser.add_argument(
        "--show-private",
        action="store_true",
        help="Include private attributes in object preview",
    )
    parser.add_argument(
        "--export-csv",
        default="",
        help=(
            "Output CSV path for picture-level fields. "
            "If omitted, a default path is used: workflows/pkl_exports/<pkl_name>_pictures.csv"
        ),
    )
    parser.add_argument(
        "--export-jsonl",
        default="",
        help=(
            "Optional output JSONL path with detailed per-picture records, including raw picture data. "
            "If omitted, no JSONL is written."
        ),
    )
    parser.add_argument(
        "--export-structure-md",
        default="",
        help=(
            "Output markdown path for structure report. "
            "If omitted, a default path is used: workflows/pkl_exports/<pkl_name>_structure.md"
        ),
    )
    parser.add_argument(
        "--export-doc-md",
        default="",
        help=(
            "Output markdown path for full Docling export_to_markdown() content. "
            "If omitted, a default path is used: workflows/pkl_exports/<pkl_name>_docling.md"
        ),
    )
    parser.add_argument(
        "--export-deep-schema-md",
        default="",
        help=(
            "Output markdown path for deep nested schema report (all object families). "
            "If omitted, a default path is used: workflows/pkl_exports/<pkl_name>_deep_schema.md"
        ),
    )
    parser.add_argument(
        "--schema-depth",
        type=int,
        default=4,
        help="Depth for deep schema traversal.",
    )
    parser.add_argument(
        "--schema-items",
        type=int,
        default=8,
        help="Max sampled items per list/dict/set during schema traversal.",
    )
    parser.add_argument(
        "--graph-max-nodes",
        type=int,
        default=400,
        help="Maximum number of nodes to include in the graph PNG.",
    )
    parser.add_argument(
        "--graph-max-labels",
        type=int,
        default=100,
        help="Maximum number of node labels to draw in the graph PNG.",
    )
    parser.add_argument(
        "--skip-graph-plot",
        action="store_true",
        help="Skip automatic graph PNG export.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"Using PKL path: {args.path}")
    print(
        "Tip: edit DEFAULT_PKL_PATH near the top of workflows/open_pkl.py "
        "if you want to run without passing a path argument."
    )
    loaded_obj = explore_pkl_file(
        args.path,
        max_attrs=args.max_attrs,
        max_items=args.max_items,
        show_private=args.show_private,
    )

    # Always export CSV on every run unless user explicitly overrides the output path.
    input_pkl_path = Path(args.path)
    default_csv_path = (
        Path("workflows") / "pkl_exports" / f"{input_pkl_path.stem}_pictures.csv"
    )
    csv_output_path = (
        args.export_csv.strip() if args.export_csv else str(default_csv_path)
    )
    export_docling_pictures_csv(loaded_obj, csv_output_path)

    default_structure_md_path = (
        Path("workflows") / "pkl_exports" / f"{input_pkl_path.stem}_structure.md"
    )
    structure_md_output_path = (
        args.export_structure_md.strip()
        if args.export_structure_md
        else str(default_structure_md_path)
    )
    export_structure_markdown(
        loaded_obj,
        source_path=args.path,
        out_md=structure_md_output_path,
        max_attrs=args.max_attrs,
        max_items=args.max_items,
    )

    default_doc_md_path = (
        Path("workflows") / "pkl_exports" / f"{input_pkl_path.stem}_docling.md"
    )
    doc_md_output_path = (
        args.export_doc_md.strip() if args.export_doc_md else str(default_doc_md_path)
    )
    export_docling_markdown(loaded_obj, doc_md_output_path)

    default_text_items_csv_path = (
        Path("workflows") / "pkl_exports" / f"{input_pkl_path.stem}_text_items.csv"
    )
    try:
        export_docling_text_items_csv(loaded_obj, default_text_items_csv_path)
    except PermissionError:
        fallback_text_items_csv_path = default_text_items_csv_path.with_name(
            f"{default_text_items_csv_path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{default_text_items_csv_path.suffix}"
        )
        print(
            "Text-items CSV target was locked; writing fallback file: "
            f"{fallback_text_items_csv_path}"
        )
        export_docling_text_items_csv(loaded_obj, fallback_text_items_csv_path)

    default_outline_md_path = (
        Path("workflows") / "pkl_exports" / f"{input_pkl_path.stem}_outline.md"
    )
    try:
        export_docling_outline_markdown(loaded_obj, default_outline_md_path)
    except Exception as exc:
        print(f"Outline markdown export failed but continuing: {exc}")

    default_deep_schema_path = (
        Path("workflows") / "pkl_exports" / f"{input_pkl_path.stem}_deep_schema.md"
    )
    deep_schema_output_path = (
        args.export_deep_schema_md.strip()
        if args.export_deep_schema_md
        else str(default_deep_schema_path)
    )
    try:
        export_deep_schema_markdown(
            loaded_obj,
            source_path=args.path,
            out_md=deep_schema_output_path,
            max_depth=max(1, args.schema_depth),
            max_list_items=max(1, args.schema_items),
        )
    except Exception as exc:
        print(f"Deep schema export failed but continuing: {exc}")

    if not args.skip_graph_plot:
        default_graph_png_path = (
            Path("workflows") / "pkl_exports" / f"{input_pkl_path.stem}_graph.png"
        )
        try:
            export_document_graph_plot(
                loaded_obj,
                out_png=default_graph_png_path,
                max_nodes=max(1, args.graph_max_nodes),
                max_labels=max(0, args.graph_max_labels),
            )
        except Exception as exc:
            print(f"Graph plot export failed but continuing: {exc}")

    if args.export_jsonl:
        export_docling_pictures_jsonl(loaded_obj, args.export_jsonl)
