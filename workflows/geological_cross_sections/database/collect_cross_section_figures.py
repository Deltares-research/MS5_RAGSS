import pathlib as _pl
import sys as _sys

_XS = _pl.Path(__file__).resolve().parents[1]
_sys.path.extend(str(p) for p in (_XS, *_XS.iterdir()) if p.is_dir() and p.name != "__pycache__" and str(p) not in _sys.path)
import importlib

import json

import pathlib

import re

import requests

from requests.packages.urllib3.exceptions import InsecureRequestWarning

from ms5_ragss.data_processing.images import extract_figure_from_bbox

from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM

try:

    if __package__:
        from .dino_geo_inference import (
            is_geological_cross_section_dino, load_dino_geo_classifier, resolve_document_location,
        )
    else:
        from dino_geo_inference import (
            is_geological_cross_section_dino, load_dino_geo_classifier, resolve_document_location,
        )
    _DINO_AVAILABLE = True

except ImportError:

    _DINO_AVAILABLE = False

if __package__:
    from .prompts.cross_section_prompts import CROSS_SECTION_PROMPT
else:
    from prompts.cross_section_prompts import CROSS_SECTION_PROMPT

try:

    from langchain.messages import HumanMessage, SystemMessage

except ImportError:

    # For older versions of langchain, these were in langchain_core.schema
    from langchain.schema import (
        HumanMessage,
        SystemMessage,
    )

requests.packages.urllib3.disable_warnings(InsecureRequestWarning)

try:

    from langchain_core.messages import HumanMessage, SystemMessage

except ImportError:

    schema_messages = importlib.import_module("langchain.schema")
    HumanMessage = schema_messages.HumanMessage
    SystemMessage = schema_messages.SystemMessage

def ask_the_llm(llm, question):
    system = "/no_think You are a helpful assistant that helps to identify geological cross section figures in documents."
    if hasattr(llm, "chat_completion"):

        # LangchainAPI (Azure / OpenAI)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]
        response = llm.chat_completion(messages)
        return response["response"]
    else:

        # DeltaresOllamaLLM (LangChain BaseChatModel)
        lc_messages = [SystemMessage(content=system), HumanMessage(content=question)]
        response = llm._generate(lc_messages)
        return response.generations[0].message.content

def _sanitize_annotation(annotation: str) -> str:
    """Clean annotation string before passing to LLM.
    If the annotation is valid JSON, return it unchanged.
    If the annotation is truncated/invalid JSON (e.g. cut off mid-string in the PKL),
    extract the general_description field via regex so the LLM gets the most
    informative part rather than receiving broken JSON that causes empty responses.
    """
    if not annotation:
        return annotation
    try:
        json.loads(annotation)
        return annotation  # Valid JSON: pass through unchanged
    except Exception:
        # Annotation is truncated/invalid JSON. Try to salvage general_description.
        m = re.search(r'"general_description"\s*:\s*"((?:[^\\"\n]|\\.)*)', annotation)
        if m:
            return m.group(1)
        # Fallback: return as-is
        return annotation

def parse_llm_json_response(raw_response):
    """Parse JSON from LLM output, including fenced or prefixed text."""

    # Strip <think>...</think> blocks (qwen3 thinking mode may emit these even with /no_think).
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_response, flags=re.IGNORECASE)
    cleaned = cleaned.strip().strip("`")
    # First try strict JSON parsing.

    try:

        return json.loads(cleaned)
    except json.JSONDecodeError:

        pass
    # Fallback: extract first JSON object from the response.
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:

        return json.loads(match.group(0))
    raise ValueError(f"Could not parse JSON from LLM response: {raw_response}")

def is_figure_a_cross_section(
    fig_info,
    llm,
    dino_bundle=None,
    dino_threshold=0.55,
    dino_high_threshold=0.85,
    logging=True,
    classification_evidence=None,
):
    """
    Determine if a figure is a geological cross section using a combination of LLM and DINO model.
    The function first checks if the figure is above the DINO threshold for being a geological cross section.
    If it is below the threshold, it is immediately rejected without calling the LLM.
    If there is no text information (caption or annotation), the LLM is skipped and the figure is accepted as a cross section if it is above a higher DINO threshold.
    For figures with text information that are above the DINO threshold, the LLM is prompted to make a final decision. The figure is accepted if both the LLM and DINO agree, or if DINO is extremely confident alone.
    Returns True if the figure is determined to be a geological cross section, False otherwise.
    """

    # Implementation goes here (see indentify_cross_sections function for reference)
    # Skip tiny figures (icons, bullets, decorations) — same threshold as reannotate_figures_vlm.py.
    # A cross-section is never < 1% of a page (~595*842 pt = ~500k pt^2, so min ~5000 pt^2).
    bbox = fig_info.get("bbox", {})
    bbox_area = abs(bbox.get("r", 0) - bbox.get("l", 0)) * abs(
        bbox.get("t", 0) - bbox.get("b", 0)
    )
    if bbox_area < 5000:

        if classification_evidence is not None:
            classification_evidence.update({"accepted": False, "reason": "bbox_too_small"})

        if logging:

            print(
                f"  REJECTED figure: llm=skip, dino=skip | reason: bbox too small ({bbox_area:.0f} pt^2)"
            )
        return False
    answer_dino = False
    dino_result = None
    dino_prob = 0.0
    if dino_bundle is not None:

        dino_result = is_geological_cross_section_dino(
            fig_info,
            dino_bundle,
            threshold=dino_threshold,
        )
        answer_dino = bool(dino_result.get("is_geo", False))
        dino_prob = dino_result.get("geological_prob", 0.0) or 0.0
    if classification_evidence is not None:
        classification_evidence.update({"dino": dino_result, "dino_threshold": dino_threshold,
                                        "dino_high_threshold": dino_high_threshold, "llm_used": False})
    # Fast-reject: if DINO is below threshold, the OR gate will always be False
    # regardless of LLM result — skip the expensive LLM call entirely.

    if dino_bundle is not None and dino_prob < dino_threshold:

        if classification_evidence is not None:
            classification_evidence.update({"accepted": False, "reason": "dino_below_threshold"})

        print(
            f"  REJECTED figure: llm=skip, dino=False, dino_prob={dino_prob:.2f} | reason: dino below threshold"
        )
        return False
    # If there is no text information (no caption, no annotation), the LLM has nothing
    # to work with and will always return False. Trust DINO alone in this case.
    has_text = bool(
        fig_info.get("caption", "").strip() or fig_info.get("annotation", "").strip()
    )
    if not has_text:

        accepted = dino_prob >= dino_high_threshold
        if classification_evidence is not None:
            classification_evidence.update({"accepted": accepted, "reason": "dino_only_without_text"})
        verdict = "ACCEPTED" if accepted else "REJECTED"
        if logging:

            print(
                f"  {verdict} : llm=skip(no text), dino={answer_dino}, "
                f"dino_prob={dino_prob:.2f} | reason: no caption/annotation, dino-only decision"
            )
        return accepted
    answer_llm = False
    llm_reason = ""
    annotation_json = fig_info.get("annotation_json")
    structured_block = ""
    if annotation_json and isinstance(annotation_json, dict):

        structured_block = f"""
        Structured annotation (from vision model):
          image_type: {annotation_json.get('image_type', '')}
          is_subsurface_section: {annotation_json.get('is_subsurface_section', '')}
          depth_axis_present: {annotation_json.get('depth_axis_present', '')}
          distance_axis_present: {annotation_json.get('distance_axis_present', '')}
          layers_or_strata_visible: {annotation_json.get('layers_or_strata_visible', '')}
          description: {annotation_json.get('description', '')}
        """
    annotation = _sanitize_annotation(fig_info.get("annotation", "") or "")
    prompt = CROSS_SECTION_PROMPT.format(
        caption=fig_info.get("caption", ""),
        annotation=annotation,
        structured_block=structured_block,
    )
    if classification_evidence is not None:
        classification_evidence["llm_used"] = True
    response = ask_the_llm(llm, prompt)
    try:

        response_json = parse_llm_json_response(response)
        answer_llm = bool(response_json.get("geo", False))
        llm_reason = response_json.get("reason", "")
    except Exception as _parse_exc:

        print(f"  LLM parse error: {_parse_exc} | raw response: {response[:300]!r}")
        answer_llm = False
        llm_reason = "parse error"
    # Accept if BOTH agree, OR if DINO is extremely confident alone.
    accepted = (answer_llm and answer_dino) or (dino_prob >= dino_high_threshold)
    if classification_evidence is not None:
        classification_evidence.update({"accepted": accepted, "llm_accepted": answer_llm,
                                        "llm_reason": llm_reason, "llm_raw": response})
    if not accepted:

        print(
            f"  REJECTED figure: llm={answer_llm}, dino={answer_dino}, "
            f"dino_prob={dino_prob:.2f} | reason: {llm_reason}"
        )
        return False
    else:

        print(
            f"  ACCEPTED llm={answer_llm}, dino={answer_dino}, "
            f"dino_prob={dino_prob:.2f}, dino_pred={None if dino_result is None else dino_result.get('predicted_class')} "
            f"| reason: {llm_reason}"
        )
        return True

def indentify_cross_sections(
    data,
    llm,
    plot=True,
    dino_bundle=None,
    dino_threshold=0.55,
    dino_high_threshold=0.85,
):
    cross_section_figures = {}
    for doc_name, figures in data.items():

        print(
            f"Processing document: {doc_name}/{len(data)} with {len(figures)} figures"
        )
        for fig_id, fig_info in figures.items():

            # Skip tiny figures (icons, bullets, decorations) — same threshold as reannotate_figures_vlm.py.
            # A cross-section is never < 1% of a page (~595*842 pt = ~500k pt^2, so min ~5000 pt^2).
            bbox = fig_info.get("bbox", {})
            bbox_area = abs(bbox.get("r", 0) - bbox.get("l", 0)) * abs(
                bbox.get("t", 0) - bbox.get("b", 0)
            )
            if bbox_area < 5000:

                print(
                    f"  REJECTED {doc_name}/{fig_id}: llm=skip, dino=skip | reason: bbox too small ({bbox_area:.0f} pt^2)"
                )
                continue
            answer_dino = False
            dino_result = None
            dino_prob = 0.0
            if dino_bundle is not None:

                dino_result = is_geological_cross_section_dino(
                    fig_info,
                    dino_bundle,
                    threshold=dino_threshold,
                )
                answer_dino = bool(dino_result.get("is_geo", False))
                dino_prob = dino_result.get("geological_prob", 0.0) or 0.0
            # Fast-reject: if DINO is below threshold, the OR gate will always be False
            # regardless of LLM result — skip the expensive LLM call entirely.

            if dino_bundle is not None and dino_prob < dino_threshold:

                print(
                    f"  REJECTED {doc_name}/{fig_id}: llm=skip, dino=False, dino_prob={dino_prob:.2f} | reason: dino below threshold"
                )
                continue
            # If there is no text information (no caption, no annotation), the LLM has nothing
            # to work with and will always return False. Trust DINO alone in this case.
            has_text = bool(
                fig_info.get("caption", "").strip()
                or fig_info.get("annotation", "").strip()
            )
            if not has_text:

                accepted = dino_prob >= dino_high_threshold
                verdict = "ACCEPTED" if accepted else "REJECTED"
                print(
                    f"  {verdict} {doc_name}/{fig_id}: llm=skip(no text), dino={answer_dino}, "
                    f"dino_prob={dino_prob:.2f} | reason: no caption/annotation, dino-only decision"
                )
                if accepted:

                    if doc_name not in cross_section_figures:

                        cross_section_figures[doc_name] = {}
                    cross_section_figures[doc_name][fig_id] = fig_info
                continue
            answer_llm = False
            llm_reason = ""
            annotation_json = fig_info.get("annotation_json")
            structured_block = ""
            if annotation_json and isinstance(annotation_json, dict):

                structured_block = f"""
                Structured annotation (from vision model):
                  image_type: {annotation_json.get('image_type', '')}
                  is_subsurface_section: {annotation_json.get('is_subsurface_section', '')}
                  depth_axis_present: {annotation_json.get('depth_axis_present', '')}
                  distance_axis_present: {annotation_json.get('distance_axis_present', '')}
                  layers_or_strata_visible: {annotation_json.get('layers_or_strata_visible', '')}
                  description: {annotation_json.get('description', '')}
                """
            annotation = _sanitize_annotation(fig_info.get("annotation", "") or "")
            prompt = CROSS_SECTION_PROMPT.format(
                caption=fig_info.get("caption", ""),
                annotation=annotation,
                structured_block=structured_block,
            )
            response = ask_the_llm(llm, prompt)
            try:

                response_json = parse_llm_json_response(response)
                answer_llm = bool(response_json.get("geo", False))
                llm_reason = response_json.get("reason", "")
            except Exception as _parse_exc:

                print(
                    f"  LLM parse error: {_parse_exc} | raw response: {response[:300]!r}"
                )
                answer_llm = False
                llm_reason = "parse error"
            # Accept if BOTH agree, OR if DINO is extremely confident alone.
            accepted = (answer_llm and answer_dino) or (
                dino_prob >= dino_high_threshold
            )
            if not accepted:

                print(
                    f"  REJECTED {doc_name}/{fig_id}: llm={answer_llm}, dino={answer_dino}, "
                    f"dino_prob={dino_prob:.2f} | reason: {llm_reason}"
                )
            if accepted:

                if doc_name not in cross_section_figures:

                    cross_section_figures[doc_name] = {}
                cross_section_figures[doc_name][fig_id] = fig_info
                if plot:

                    document_location = resolve_document_location(fig_info)
                    pathlib.Path("output_cross_sections_test_benchmark_vllm").mkdir(
                        parents=True, exist_ok=True
                    )
                    try:

                        extract_figure_from_bbox(
                            document_location,
                            fig_info.get("page_no_0based", fig_info.get("page_no", 0)),
                            fig_info["bbox"],
                            f"output_cross_sections_test_benchmark_vllm/extracted_{doc_name}_{fig_id}.png",
                        )
                    except Exception:

                        print("File not found")
                print(
                    f"  ACCEPTED {doc_name}/{fig_id}: llm={answer_llm}, dino={answer_dino}, "
                    f"dino_prob={dino_prob:.2f}, dino_pred={None if dino_result is None else dino_result.get('predicted_class')} "
                    f"| reason: {llm_reason}"
                )
    return cross_section_figures
