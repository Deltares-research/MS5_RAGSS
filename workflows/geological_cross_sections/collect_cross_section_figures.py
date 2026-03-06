# Call this one from the command line to start the chatbot and have fun!

import json
import pathlib
import requests
from requests.packages.urllib3.exceptions import InsecureRequestWarning
requests.packages.urllib3.disable_warnings(InsecureRequestWarning)


from langchain.schema import (
    HumanMessage,
    SystemMessage,
)

# 2017_SPLASHCOS_BOOK
from ms5_ragss.LLMs.Deltares_LLMs import DeltaresOllamaLLM
from ms5_ragss.data_processing.images import extract_figure_from_bbox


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
            search_terms_dutch = ["doorsnede", "doorsneden"]
            search_terms.extend(search_terms_dutch)
            must_be_term = "geological"
            not_wanted_terms = ["map", "maps", "satellite"]
            not_wanted_terms_dutch = ["kaart", "kaarten"]
            not_wanted_terms.extend(not_wanted_terms_dutch)
            caption = caption.lower()
            annotation = annotation.lower()
            is_annotation_geological_cross_section = 'no' not in annotation.lower() 
            geo_term = (must_be_term in caption) or (must_be_term in annotation)
            #if (
            #    any(term in caption for term in search_terms)
            #    or any(term in annotation for term in search_terms)
            #) and geo_term:
                #if not any(term in caption for term in not_wanted_terms) and not any(
                #    term in annotation for term in not_wanted_terms
                #):
            if True:
                if True:
                    answer_simple = True
                    # also ask the llm if it is a cross section
                    prompt = f"""Is the following figure caption or annotation describing a geological cross section? 
                    Answer with yes or no. A lot of times the values will be in dutch so replace the search terms with the dutch ones 
                    if the dutch ones are in the caption.
                    I also provide an annotation which can also contain the term geological cross section.
                    However, the VLLM used to make the annotation makes a lot of mistakes and often adds the term geological 
                    cross section in the annotation even if it is not a geological cross section.
                    If the term geological cross section is in the 
                    caption then probably this is a geological cross section.
                    However, seismic cross sections if not followed by geological
                    cross sections are not. Also cross sections of other types
                    are not. If it is a map of an area the answer should be no!
                    Caption: {fig_info.get("caption", "")}
                    Annotation: {fig_info.get("annotation", "")}
                    """
                    response = ask_the_llm(llm, prompt)
                    answer_llm = False
                    if "yes" in response.lower():
                        answer_llm = True
                    if answer_llm:
                        if doc_name not in cross_section_figures:
                            cross_section_figures[doc_name] = {}
                        cross_section_figures[doc_name][fig_id] = fig_info
                        if plot:
                            # To pathlib
                            document_location = fig_info["document_location"]
                            if document_location == "None":
                                pkl_file = fig_info["pkl_file"]
                                # remove corverted_document folder and replce with ""
                                pkl_file = pkl_file.replace("converted_docs/", "")
                                # change pkl with pdf
                                document_location = pkl_file.replace(".pkl", ".pdf")
                            # from linux to windows path
                            document_location = document_location.replace(
                                "/p/", "P:/"
                            ).replace("\\", "/")
                            # output_cross_sections folder make if not exists
                            pathlib.Path("output_cross_sections_test_2").mkdir(
                                parents=True, exist_ok=True
                            )
                            try:
                                extract_figure_from_bbox(
                                    document_location,
                                    fig_info["page_no"],
                                    fig_info["bbox"],
                                    f"output_cross_sections_test_2/extracted_{doc_name}_{fig_id}.png",
                                )
                            except Exception:
                                print("File not found")
                        print(
                            f"Identified cross section in {doc_name}, figure {fig_id}, llm answer: {response if not answer_simple else 'simple keyword match'}"
                        )
    return cross_section_figures


if __name__ == "__main__":
    # get the geological_cross_section_figures.json
    with open("P:\\11211476-ragss\\docling_exports_v2\\figures\\all_figures.ndjson", "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    # to a dict with key the document name and value the figures
    data = {item_key: item_value for item in data for item_key, item_value in item.items()}
    # initialize the llm
    llm = DeltaresOllamaLLM(
        base_url="https://chat-api.directory.intra", model_name="qwen3:latest"
    )
    global_figures = indentify_cross_sections(data, llm, plot=True)
    # write jsonl file with one json per line
    with open("cross_section_figures_finer.ndjson", "w", encoding="utf-8") as f:
        for key in global_figures.keys():
            f.write(json.dumps({key: global_figures[key]}, ensure_ascii=False) + "\n")
