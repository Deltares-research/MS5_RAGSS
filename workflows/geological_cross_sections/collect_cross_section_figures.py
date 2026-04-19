import importlib
import json
import pathlib
import re

import requests
from requests.packages.urllib3.exceptions import InsecureRequestWarning

from ms5_ragss.data_processing.images import extract_figure_from_bbox
from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM

try:
    from dino_geo_inference import (
        is_geological_cross_section_dino,
        load_dino_geo_classifier,
        resolve_document_location,
    )

    _DINO_AVAILABLE = True
except ImportError:
    _DINO_AVAILABLE = False

from dllmforge.langchain_api import LangchainAPI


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
        from langchain.schema import HumanMessage, SystemMessage

        lc_messages = [SystemMessage(content=system), HumanMessage(content=question)]
        response = llm._generate(lc_messages)
        return response.generations[0].message.content


def parse_llm_json_response(raw_response):
    """Parse JSON from LLM output, including fenced or prefixed text."""
    cleaned = raw_response.strip().strip("`")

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


# DINO threshold used in __main__ and exposed here for clarity.
# Figures above DINO_HIGH_THRESHOLD pass even without LLM confirmation.
DINO_THRESHOLD = 0.55
DINO_HIGH_THRESHOLD = 0.85


def indentify_cross_sections(
    data, llm, plot=True, dino_bundle=None, dino_threshold=DINO_THRESHOLD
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
                accepted = dino_prob >= DINO_HIGH_THRESHOLD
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
            prompt = f"""
                Task:
                Determine whether the provided figure caption or annotation describes a subsurface cross section.
                This includes geological, geotechnical, geohydrological, and engineering cross sections through
                the subsurface (e.g. dike profiles, soil profiles, geological profiles, stratigraphic sections).
                Output:
                Return ONLY a JSON object in the following format:
                {{"geo": true or false, "reason": "short explanation"}}
                Rules for determining `geo`:
                1. Language handling:
                   - Captions or annotations may contain Dutch terms.
                   - If Dutch terms appear, interpret them using their Dutch geological meaning
                     (e.g., geologische dwarsdoorsnede, doorsnede, dwarsprofiel, geologisch profiel, dijkprofiel).
                2. When to return true:
                   - The caption includes terms for any subsurface cross section:
                     geological, geotechnical, geotechnisch, dwarsdoorsnede, doorsnede, dwarsprofiel,
                     dijkprofiel, bodemopbouw, stratigrafie, lithostratigrafie, grondprofiel.
                   - The figure shows subsurface layers: stratigraphy, soil layers, geological formations,
                     peat (veen), clay (klei), sand (zand), or other sediment types stacked vertically.
                   - Dike cross-sections (dijkdoorsnede, dwarsprofiel door de dijk) with soil layers - return true.
                   - Borehole logs or CPT/CPTU arranged as a cross-section - return true.
                   - The axes indicate a cross-sectional subsurface plot:
                       * Vertical axis related to depth (diepte, depth, NAP, m)
                       * Horizontal axis related to distance/length (lengte, afstand, m)
                   - When structured annotation fields are provided, use image_type, is_subsurface_section,
                     and depth_axis_present as strong evidence.
                3. Annotation caution:
                   - The annotation may contain incorrect labels.
                   - Do NOT rely on the annotation alone.
                   - The caption ALWAYS has priority over the annotation.
                4. When to return false:
                   - A map, aerial image, horizontal plan view, or topographic map.
                   - A pure stability calculation diagram (D-Geo Stability schematisatie) without layering shown.
                   - A photograph of the field.
                   - A seismic section without geological interpretation.
                   - A chart, bar chart, pie chart, or other non-spatial plot.
                   - Sondeerbeeld or boring log shown as a single column only (not as a section).

                5. Examples that must return true:
                   - Example 1:
                     The image is a cross-sectional geological diagram showing a vertical section of the Earth's crust. It features a color-coded lithostratigraphy with various rock layers and faults. The diagram includes labels for different rock types such as 'NAWO', 'EC', 'BXDE', and 'KRWY', as well as faults like 'SBBL', 'EC', and 'NAWO'. The diagram also has a legend on the left side, which includes abbreviations for the rock types and faults. The horizontal axis is labeled 'Lithostratigraphy' and the vertical axis is labeled 'Lithological column'. The diagram is a detailed representation of the stratigraphic structure of the area, with a focus on the distribution of different rock types and faults within the sectioned rock.

                   - Example 2:
                     The image is a cross-sectional geological diagram showing various layers of rock and sedimentary formations. It features a vertical axis labeled 'Crevasse' with a scale indicating a length of 200 meters. The horizontal axis is not clearly labeled but shows a series of horizontal lines that likely represent different geological strata. The diagram includes a legend with symbols and colors that represent different types of rock formations and sedimentary layers. There is a dense concentration of lines and symbols in the central area, indicating a complex geological structure. The image is a detailed representation of a geological cross-section, commonly used in geology to study the stratigraphy and composition of the Earth's crust.

                   - Example 3 (geotechnical / dike):
                     Figuur 5.1 Dwarsdoorsnede door de dijk ten zuiden van Hoorn. Geotechnical cross-section
                     of a dike profile showing veen, klei, zand layers, borehole logs, and groundwater levels.
                     image_type: geotechnical_cross_section, is_subsurface_section: true, depth_axis_present: true.

                Caption: {fig_info.get("caption", "")}
                Annotation: {fig_info.get("annotation", "")}
                {structured_block}
                """
            response = ask_the_llm(llm, prompt)
            try:
                response_json = parse_llm_json_response(response)
                answer_llm = bool(response_json.get("geo", False))
                llm_reason = response_json.get("reason", "")
            except Exception:
                answer_llm = False
                llm_reason = "parse error"

            # Accept if BOTH agree, OR if DINO is extremely confident alone.
            accepted = (answer_llm and answer_dino) or (
                dino_prob >= DINO_HIGH_THRESHOLD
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


if __name__ == "__main__":
    # get the geological_cross_section_figures.json
    with open(
        r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\all_figures.ndjson",
        "r",
        encoding="utf-8",
    ) as f:
        data = [json.loads(line) for line in f]
    # to a dict with key the document name and value the figures
    data = {
        item_key: item_value for item in data for item_key, item_value in item.items()
    }
    # initialize the llm
    llm = DeltaresOllamaLLM(
        base_url="https://chat-api.directory.intra",
        model_name="llama3.3:latest",
    )

    dino_bundle = None
    if _DINO_AVAILABLE:
        try:
            dino_bundle = load_dino_geo_classifier(
                r"P:\11212711-ragsms5\dino_classifier\trained_dino_classifier\best_dino_geo.pth"
            )
            print("Loaded DINO geological classifier from best_dino_geo.pth")
        except Exception as exc:
            print(f"Could not load DINO classifier, continuing without it: {exc}")
    else:
        print("dino_geo_inference not available, running LLM-only.")

    OUTPUT_NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\cross_section_figures_granite_or_gate.ndjson"

    global_figures = indentify_cross_sections(
        data,
        llm,
        plot=False,
        dino_bundle=dino_bundle,
        dino_threshold=DINO_THRESHOLD,
    )
    # write jsonl file with one json per line
    output_path = pathlib.Path(OUTPUT_NDJSON)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for key in global_figures.keys():
            f.write(json.dumps({key: global_figures[key]}, ensure_ascii=False) + "\n")
    print(
        f"Wrote {sum(len(v) for v in global_figures.values())} cross-sections to {OUTPUT_NDJSON}"
    )
