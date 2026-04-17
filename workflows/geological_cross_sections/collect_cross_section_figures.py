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
    messages = [
        {
            "role": "system",
            "content": "/no_think You are a helpful assistant that helps to identify geological cross section figures in documents.",
        },
        {"role": "user", "content": question},
    ]
    response = llm.chat_completion(messages)
    return response["response"]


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


def indentify_cross_sections(
    data, llm, plot=True, dino_bundle=None, dino_threshold=0.55
):
    cross_section_figures = {}
    for doc_name, figures in data.items():
        print(
            f"Processing document: {doc_name}/{len(data)} with {len(figures)} figures"
        )
        for fig_id, fig_info in figures.items():
            caption = fig_info.get("caption", "").lower()
            annotation = fig_info.get("annotation", "").lower()
            answer_dino = True
            dino_result = None
            search_terms = ["cross section", "cross-section", "crosssection"]
            search_terms_dutch = ["doorsnede", "doorsneden"]
            search_terms.extend(search_terms_dutch)
            not_wanted_terms = ["map", "maps", "satellite"]
            not_wanted_terms_dutch = ["kaart", "kaarten"]
            not_wanted_terms.extend(not_wanted_terms_dutch)
            caption = caption.lower()
            annotation = annotation.lower()

            if dino_bundle is not None:
                dino_result = is_geological_cross_section_dino(
                    fig_info,
                    dino_bundle,
                    threshold=dino_threshold,
                )
                answer_dino = bool(dino_result.get("is_geo", False))

            answer_llm = True
            if answer_llm:
                prompt = f"""
                Task:
                Determine whether the provided figure caption or annotation describes a geological cross section that includes geological layers.
                Output:
                Return ONLY a JSON object in the following format:
                {{"geo": true or false, "reason": "short explanation"}}
                Rules for determining `geo`:
                1. Language handling:
                   - Captions or annotations may contain Dutch terms.
                   - If Dutch terms appear, interpret them using their Dutch geological meaning
                     (e.g., geologische dwarsdoorsnede, doorsnede, geologisch profiel).
                2. When to return true:
                   - The caption explicitly includes “geological cross section”, “geologische dwarsdoorsnede”, or “geologisch profiel”.
                   - The figure describes subsurface geology: stratigraphy, lithological layers, faults, formations.
                   - The axes indicate a cross-sectional geological plot:
                       * Vertical axis related to depth (diepte, depth)
                       * Horizontal axis related to distance/length (lengte, afstand)
                   - Terms indicating geological stratigraphy (e.g., lithostratigrafie, stratigrafie, lithological column).
                   - The content clearly includes distinct geological units, colored layers, fault structures, or rock-type abbreviations.
                3. Annotation caution:
                   - The annotation may contain incorrect labels such as adding “geological cross section” when it is not.
                   - Do NOT rely on the annotation alone.
                   - The caption ALWAYS has priority over the annotation.
                4. When to return false:
                   - The figure mentions GEOTOP, D-Geo Stability, Sondeerbeeld, steekboring, boring/sondeering, schematisatie van dwarsprofiel, or photograph.
                   - The figure is an engineering, hydrological, geotechnical, structural, or other non-geological cross section.
                   - A map, aerial image, horizontal plan view, or topographic/geological map.
                   - A seismic section without geological interpretation and not followed by a geological cross section.
                   - Any section that does not show subsurface layering or geological structures.

                5. Examples that must return true:
                   - Example 1:
                     The image is a cross-sectional geological diagram showing a vertical section of the Earth's crust. It features a color-coded lithostratigraphy with various rock layers and faults. The diagram includes labels for different rock types such as 'NAWO', 'EC', 'BXDE', and 'KRWY', as well as faults like 'SBBL', 'EC', and 'NAWO'. The diagram also has a legend on the left side, which includes abbreviations for the rock types and faults. The horizontal axis is labeled 'Lithostratigraphy' and the vertical axis is labeled 'Lithological column'. The diagram is a detailed representation of the stratigraphic structure of the area, with a focus on the distribution of different rock types and faults within the sectioned rock.

                   - Example 2:
                     The image is a cross-sectional geological diagram showing various layers of rock and sedimentary formations. It features a vertical axis labeled 'Crevasse' with a scale indicating a length of 200 meters. The horizontal axis is not clearly labeled but shows a series of horizontal lines that likely represent different geological strata. The diagram includes a legend with symbols and colors that represent different types of rock formations and sedimentary layers. There is a dense concentration of lines and symbols in the central area, indicating a complex geological structure. The image is a detailed representation of a geological cross-section, commonly used in geology to study the stratigraphy and composition of the Earth's crust.

                Caption: {fig_info.get("caption", "")}
                Annotation: {fig_info.get("annotation", "")}
                """
                response = ask_the_llm(llm, prompt)
                try:
                    response_json = parse_llm_json_response(response)
                    answer_llm = bool(response_json.get("geo", False))
                except Exception:
                    answer_llm = False

            if answer_llm and answer_dino:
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
                            fig_info["page_no_0based"],
                            fig_info["bbox"],
                            f"output_cross_sections_test_benchmark_vllm/extracted_{doc_name}_{fig_id}.png",
                        )
                    except Exception:
                        print("File not found")

                print(
                    f"Identified cross section in {doc_name}, figure {fig_id}, "
                    f"llm={answer_llm}, dino={answer_dino}, "
                    f"dino_pred={None if dino_result is None else dino_result.get('predicted_class')}, "
                    f"dino_geo_prob={None if dino_result is None else dino_result.get('geological_prob')}"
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
    llm = LangchainAPI(model_provider="azure-openai")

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

    OUTPUT_NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\cross_section_figures_finer.ndjson"

    global_figures = indentify_cross_sections(
        data,
        llm,
        plot=False,
        dino_bundle=dino_bundle,
        dino_threshold=0.7,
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
