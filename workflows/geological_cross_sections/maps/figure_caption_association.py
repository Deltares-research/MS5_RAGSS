"""Repair caption links using PDF layout without changing Docling source files."""

import copy
import math
import re
from collections import Counter, defaultdict


# Reports print figure numbers with ASCII, en/em, non-breaking or minus dashes ("Figure 4–1").
FIGURE_NUMBER_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u00ad"
FIGURE_NUMBER_PATTERN = rf"\d+(?:[-.{FIGURE_NUMBER_DASHES}]\d+)*"
_CAPTION_START = re.compile(
    rf"^(?:figure|fig\.?|figuur|afbeelding)\s+({FIGURE_NUMBER_PATTERN})(?:[.)]?\s+)(\S.*)",
    re.IGNORECASE,
)


def normalize_figure_number(number):
    """Map every dash variant and dotted numbering to the canonical '4-1' form."""
    return re.sub(rf"[.{FIGURE_NUMBER_DASHES}]", "-", number)


_STOP_LINE = re.compile(r"^(?:(?:figure|figuur|table|tabel)\s+\d|\d+(?:\.\d+)*\s+[A-Z]|\d+\s+of\s+\d+)", re.IGNORECASE)


def image_rectangle(info, page_height):
    bbox = info.get("bbox") or {}
    try:
        left, right = sorted((float(bbox["l"]), float(bbox["r"])))
        if str(bbox.get("coord_origin", "")).endswith("BOTTOMLEFT"):
            top, bottom = sorted((page_height - float(bbox["t"]), page_height - float(bbox["b"])))
        elif str(bbox.get("coord_origin", "")).endswith("TOPLEFT"):
            top, bottom = sorted((float(bbox["t"]), float(bbox["b"])))
        else:
            return None
        if not all(math.isfinite(value) for value in (left, top, right, bottom)) or left >= right or top >= bottom:
            return None
        return [left, top, right, bottom]
    except (KeyError, TypeError, ValueError):
        return None


def pdf_captions(page):
    lines = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                lines.append({"text": text, "bbox": list(line["bbox"])})
    captions = []
    for index, line in enumerate(lines):
        match = _CAPTION_START.match(line["text"])
        if not match:
            continue
        text = line["text"]
        rectangle = list(line["bbox"])
        previous = line["bbox"]
        for following in lines[index + 1:index + 26]:
            next_rectangle = following["bbox"]
            gap = next_rectangle[1] - previous[3]
            if gap < -2 or gap > max(12, 1.5 * (previous[3] - previous[1])):
                break
            if next_rectangle[0] < rectangle[0] - 5 or next_rectangle[0] > rectangle[2] or _STOP_LINE.match(following["text"]):
                break
            text += " " + following["text"]
            rectangle = [min(rectangle[0], next_rectangle[0]), rectangle[1],
                         max(rectangle[2], next_rectangle[2]), next_rectangle[3]]
            previous = next_rectangle
        captions.append({"number": normalize_figure_number(match.group(1)), "text": text, "bbox": rectangle})
    return captions


def candidate_score(caption_bbox, image_bbox, page_area):
    left, top, right, bottom = image_bbox
    cap_left, cap_top, cap_right, cap_bottom = caption_bbox
    overlap = max(0, min(right, cap_right) - max(left, cap_left))
    horizontal_fraction = overlap / min(right - left, cap_right - cap_left)
    if horizontal_fraction < 0.35:
        return None
    if bottom <= cap_top:
        gap = cap_top - bottom
        above_penalty = 0
    elif cap_bottom <= top:
        gap = top - cap_bottom
        above_penalty = 12
    else:
        caption_middle = (cap_top + cap_bottom) / 2
        if top + 0.2 * (bottom - top) < caption_middle < top + 0.8 * (bottom - top):
            return None
        gap = 0
        above_penalty = 0
    if gap > 100:
        return None
    area_fraction = (right - left) * (bottom - top) / page_area
    return gap + 45 * (1 - horizontal_fraction) + above_penalty + (70 if area_fraction < 0.01 else 0)


def repair_caption_associations(documents, judge=None):
    """Use an optional judge callback only for ambiguous, layout-plausible links.

    The callback receives caption evidence and candidate image IDs, and returns
    {"fig_id": offered_id_or_none, "reason": explanation}. It cannot add captions.
    """
    import fitz

    repaired = copy.deepcopy(documents)
    for document in repaired.values():
        figures = document["figures"]
        report = []
        document["caption_associations"] = report
        pdf_groups = defaultdict(dict)
        for fig_id, info in figures.items():
            info.setdefault("original_caption", info.get("caption") or "")
            if info.get("document_location"):
                pdf_groups[info["document_location"]][fig_id] = info
        for pdf_path, group in pdf_groups.items():
            try:
                pdf = fitz.open(pdf_path)
            except (OSError, RuntimeError) as error:
                report.append({"status": "source_unavailable", "source_pdf": pdf_path, "error": str(error)})
                continue
            with pdf:
                pages = defaultdict(dict)
                positions = defaultdict(set)
                for fig_id, info in group.items():
                    page_number = info.get("page_no_0based")
                    if type(page_number) is not int or not 0 <= page_number < len(pdf):
                        continue
                    page = pdf[page_number]
                    rectangle = image_rectangle(info, page.rect.height)
                    if rectangle is None:
                        continue
                    signature = tuple(round(value / dimension, 2) for value, dimension in zip(
                        rectangle, (page.rect.width, page.rect.height, page.rect.width, page.rect.height)))
                    pages[page_number][fig_id] = (rectangle, signature)
                    positions[signature].add(page_number)
                proposals = []
                for page_number, images in pages.items():
                    page = pdf[page_number]
                    page_area = page.rect.width * page.rect.height
                    for fig_id, (rectangle, signature) in images.items():
                        area = (rectangle[2] - rectangle[0]) * (rectangle[3] - rectangle[1])
                        decoration = area / page_area < 0.03 and len(positions[signature]) >= 3
                        group[fig_id]["layout_decoration"] = decoration
                    for caption in pdf_captions(page):
                        candidates = []
                        for fig_id, (rectangle, _) in images.items():
                            if group[fig_id]["layout_decoration"]:
                                continue
                            score = candidate_score(caption["bbox"], rectangle, page_area)
                            if score is not None:
                                candidates.append({"fig_id": fig_id, "score": score, "bbox_top_left": rectangle})
                        candidates.sort(key=lambda item: item["score"])
                        decision = {
                            "caption": caption["text"], "figure_number": caption["number"],
                            "caption_bbox_top_left": caption["bbox"], "page_no_0based": page_number,
                            "source_pdf": pdf_path, "candidates": candidates,
                            "status": "unresolved", "fig_id": None,
                        }
                        if candidates and candidates[0]["score"] < 100 and (
                            len(candidates) == 1 or candidates[1]["score"] - candidates[0]["score"] >= 15
                        ):
                            decision.update({"status": "associated", "fig_id": candidates[0]["fig_id"], "method": "pdf_layout"})
                        proposals.append(decision)
                assignments = Counter(item["fig_id"] for item in proposals if item["fig_id"])
                occupied = {fig_id for fig_id, count in assignments.items() if count == 1}
                for decision in proposals:
                    if decision["fig_id"] and assignments[decision["fig_id"]] > 1:
                        decision.update({"status": "unresolved", "fig_id": None, "reason": "competing_captions"})
                    if decision["status"] == "unresolved" and judge and decision["candidates"]:
                        offered = [item for item in decision["candidates"] if item["fig_id"] not in occupied]
                        if offered:
                            request = copy.deepcopy(decision)
                            request["candidates"] = offered
                            try:
                                choice = judge(request)
                                chosen_id = choice.get("fig_id")
                                if chosen_id in {item["fig_id"] for item in offered} and choice.get("reason"):
                                    decision.update({"status": "associated", "fig_id": chosen_id,
                                                     "method": "optional_judge", "judge_reason": choice["reason"]})
                                    occupied.add(chosen_id)
                                else:
                                    decision["judge_status"] = "abstained_or_invalid_choice"
                            except Exception as error:
                                decision["judge_status"] = "error"
                                decision["judge_error"] = str(error)
                recovered_numbers = {decision["figure_number"] for decision in proposals}
                for info in group.values():
                    match = _CAPTION_START.match(info.get("caption") or "")
                    if match and normalize_figure_number(match.group(1)) in recovered_numbers:
                        info["caption"] = ""
                        info["caption_association"] = {"status": "unresolved", "method": "pdf_layout"}
                for decision in proposals:
                    if decision["status"] == "associated":
                        info = group[decision["fig_id"]]
                        info["caption"] = decision["caption"]
                        info["caption_association"] = {
                            "status": "associated", "method": decision["method"],
                            "caption_bbox_top_left": decision["caption_bbox_top_left"],
                            "figure_number": decision["figure_number"],
                        }
                report.extend(proposals)
    return repaired