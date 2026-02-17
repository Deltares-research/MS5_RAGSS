# Call this one from the command line to start the chatbot and have fun!

import json
import pathlib

import requests
from langchain.schema import (
    HumanMessage,
    SystemMessage,
)
from requests.packages.urllib3.exceptions import InsecureRequestWarning

from ms5_ragss.data_processing.images import extract_figure_from_bbox

# 2017_SPLASHCOS_BOOK
from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM

requests.packages.urllib3.disable_warnings(InsecureRequestWarning)


def ask_the_llm(llm, question):
    messages = [
        SystemMessage(
            content="/no_think You are a helpful assistant that helps to identify geological cross section figures in documents."
        ),
        HumanMessage(content=question),
    ]
    response = llm._generate(messages)
    return response.generations[0].text.split("</think>")[-1].strip()


def indentify_cross_sections(data, llm, plot=True):
    cross_section_figures = {}
    for doc_name, figures in data.items():
        print(
            f"Processing document: {doc_name}/{len(data)} with {len(figures)} figures"
        )
        for fig_id, fig_info in figures.items():
            caption = fig_info.get("caption", "").lower()
            annotation = fig_info.get("annotation", "").lower()
            answer_simple = False
            search_terms = ["cross section", "cross-section", "crosssection"]
            must_be_term = "geological"
            not_wanted_terms = ["map", "maps", "satellite"]
            caption = caption.lower()
            annotation = annotation.lower()
            geo_term = (must_be_term in caption) or (must_be_term in annotation)
            if (
                any(term in caption for term in search_terms)
                or any(term in annotation for term in search_terms)
            ) and geo_term:
                if not any(term in caption for term in not_wanted_terms) and not any(
                    term in annotation for term in not_wanted_terms
                ):
                    answer_simple = True
                    # also ask the llm if it is a cross section
                    prompt = f"""Is the following figure caption or annotation describing a geological cross section? Answer with yes or no.
                    If the term geological cross section is in the annotation or
                    caption then probably this is a geological cross section.
                    However, seismic cross sections if not followed by geological
                    cross sections are not. Also cross sections of other types
                    are not. If it is a map of an area the answer should be no!
                    Caption: {fig_info.get("caption", "")}
                    Annotation: {fig_info.get("annotation", "")}"""
                    response = ask_the_llm(llm, prompt)
                    answer_llm = True
                    if response.lower() == "yes":
                        answer_llm = True
                    if answer_simple and answer_llm:
                        if doc_name not in cross_section_figures:
                            cross_section_figures[doc_name] = {}
                        cross_section_figures[doc_name][fig_id] = fig_info
                        if plot:
                            # To pathlib
                            document_location = fig_info["document_location"]
                            # from linux to windows path
                            document_location = document_location.replace(
                                "/p/", "P:/"
                            ).replace("\\", "/")
                            # output_cross_sections folder make if not exists
                            pathlib.Path("output_cross_sections_finer").mkdir(
                                parents=True, exist_ok=True
                            )
                            try:
                                extract_figure_from_bbox(
                                    document_location,
                                    fig_info["page_no"],
                                    fig_info["bbox"],
                                    f"output_cross_sections_finer/extracted_{doc_name}_{fig_id}.png",
                                )
                            except Exception:
                                print("File not found")
                        print(
                            f"Identified cross section in {doc_name}, figure {fig_id}, llm answer: {response if not answer_simple else 'simple keyword match'}"
                        )
    return cross_section_figures


if __name__ == "__main__":
    # get the geological_cross_section_figures.json
    with open("all_figures.json", "r") as f:
        data = json.load(f)
    # initialize the llm
    llm = DeltaresOllamaLLM(
        base_url="https://chat-api.directory.intra", model_name="qwen3:latest"
    )
    global_figures = indentify_cross_sections(data, llm, plot=False)
    with open("cross_section_figures_finer.json", "w") as f:
        json.dumps(global_figures)
