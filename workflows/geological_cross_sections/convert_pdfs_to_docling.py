"""Convert PDFs to Docling documents and export picture PKLs.

This module provides small utilities for running a Docling PDF pipeline and
exporting the resulting Docling document objects to PKL files for later
processing. It focuses on figure/picture extraction workflows used for
geological cross-section datasets.

Functions:
- `configure_docling_pipeline()` -> returns a configured Docling DocumentConverter
- `convert_pdf_to_docling(pdf, converter)` -> converts a single PDF to a Docling document
- `save_docling_document(doc)` -> persist the Docling document as a PKL file
- `convert_all_pdfs_in_directory(directory)` -> discover and convert PDFs recursively

"""

import json
import pathlib
import pickle
from pathlib import Path
import requests

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    smolvlm_picture_description,
)
from docling.document_converter import (
    DoclingParseV4DocumentBackend,
    DocumentConverter,
    PdfFormatOption,
)
from docling.exceptions import ConversionError


def configure_docling_pipeline():
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_picture_description = True
    pipeline_options.picture_description_options = (
        smolvlm_picture_description  # <-- the model choice
    )
    #TODO: DISCUSS THIS WITH ELENI
    # Alternative prompt (kept for discussion): structured JSON output for richer downstream filtering.
    # pipeline_options.picture_description_options.prompt = (
    #     "You are an expert geoscience figure analyst. Analyze the image and return ONLY valid JSON with no markdown. "
    #     "Do not guess unreadable text; use null when uncertain. Distinguish geological subsurface cross-sections from "
    #     "engineering sections, maps, charts, tables, and photos. Keep extracted text in the original language. "
    #     "Return this schema exactly: "
    #     "{"
    #     '"image_type":"geological_cross_section|geotechnical_cross_section|engineering_section|map|chart_plot|table|photo|flowchart|mixed|other",'
    #     '"is_cross_section_like":true,'
    #     '"is_geological_subsurface_focus":true,'
    #     '"primary_language":"nl|en|mixed|unknown",'
    #     '"title_or_caption_visible":"string or null",'
    #     '"ocr_key_text":["string"],'
    #     '"axis_info":{"has_axes":true,"x_axis_label":"string or null","y_axis_label":"string or null","x_units":"string or null","y_units":"string or null","depth_or_elevation_present":true,"distance_scale_present":true},'
    #     '"geology_signals":{"stratigraphic_layers_visible":true,"lithology_terms_present":["string"],"formation_or_unit_names_present":["string"],"boreholes_or_cpt_markers_present":true,"groundwater_or_hydrology_markers_present":true,"faults_or_structural_features_present":true,"legend_present":true},'
    #     '"engineering_signals":{"dike_levee_structure_present":true,"wall_sheetpile_foundation_present":true,"construction_detail_style_present":true,"as_built_or_design_drawing_markers":true},'
    #     '"map_signals":{"north_arrow_present":true,"coordinate_grid_present":true,"plan_view_map_style_present":true},'
    #     '"section_orientation":"west-east|south-north|profile_chainage|unknown",'
    #     '"figure_purpose_guess":"short string",'
    #     '"cross_section_classification":{"label":"geological_cross_section|not_geological_cross_section|uncertain","confidence":0.0,"reasons_for":["string"],"reasons_against":["string"]}'
    #     "}."
    # )
    pipeline_options.picture_description_options.prompt = (
        "Describe the content of this image in detail. Include any text that is present in the image. "
        "If it is a geological cross-section, say that it is a geological cross-section."
    )
    pipeline_options.images_scale = 1.0
    pipeline_options.generate_picture_images = False
    pipeline_options.do_ocr = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options, backend=DoclingParseV4DocumentBackend
            )
        }
    )
    return converter


def convert_pdf_to_docling(pdf, converter):
    import time

    start = time.time()
    try:
        doc = converter.convert(pdf).document
    except ConversionError as e:
        print(f"Error converting {pdf}: {e}")
        return None
    end = time.time()
    print(f"Conversion took {end - start} seconds.")
    return doc


def save_docling_document(doc, out_dir=Path("converted_docs")):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{doc.id}.pkl", "wb") as f:
        pickle.dump(doc, f)


def convert_all_pdfs_in_directory(directory, output_dir):
    error_log = []
    pdf_files = list(Path(directory).rglob("*.pdf"))
    for pdf in pdf_files:
        # check if the pdf has already been converted by looking for a corresponding PKL file
        expected_pkl = output_dir / f"{pdf.stem}.pkl"
        if expected_pkl.exists():
            print(f"Already converted {pdf}, skipping.")
            continue
        print(f"Found PDF: {pdf}")
        converter = configure_docling_pipeline()
        doc = convert_pdf_to_docling(pdf, converter)
        if doc is not None:
            save_docling_document(doc, out_dir=output_dir)
        else:
            print(f"Failed to convert {pdf}.")
            error_log.append(pdf)
    return error_log


def download_and_save_pdfs(title_list, url, path_to_save):
    for title in title_list:
        # get the pdf from the url
        gen_url = f"{url}/{title}"
        response = requests.get(gen_url, verify=False)
        # save to path_to_save with the same name as title
        with open(f"{path_to_save}/{title}", "wb") as f:
            f.write(response.content)


if __name__ == "__main__":
    p_drive = r"P:\11211476-ragss"
    path_generic = p_drive + r"\docs_from_kennisbank"
    out_dir = Path(p_drive + r"\docs_from_kennisbank\converted_docs")
    json_file = Path(path_generic) / "geo_bgs_page0_titles.json"
    with open(json_file, "r") as f:
        title_list = json.load(f)
    title_list_only = title_list["unique_titles"]
    download_and_save_pdfs(
        title_list=title_list_only,
        url="https://kb.avi.directory.intra/",
        path_to_save=path_generic,
    )
    error_log = convert_all_pdfs_in_directory(path_generic, output_dir=out_dir)
    if error_log:
        print("The following PDFs failed to convert:")
        for pdf in error_log:
            print(pdf)
