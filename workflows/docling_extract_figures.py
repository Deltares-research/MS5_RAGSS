import json
import pathlib
import pickle

import fitz  # PyMuPDF
import matplotlib.pyplot as plt
from langchain_docling import DoclingLoader

P_DRIVE_PDFs = "/p/11211476-ragss/database/literature_reports/Literature Hijma"


def find_pdf_in_dir(directory, pdf_name):
    # Implement logic to find a PDF file in the specified directory
    search = sorted(pathlib.Path(directory).rglob(f"{pdf_name}.pdf"))
    if search:
        return search[0]
    return None


def get_figures_from_document(data, global_figures, pkl_file, plot=False):
    global_figures[data.name] = {}
    document_location = str(find_pdf_in_dir(P_DRIVE_PDFs, data.name))
    for picture_item in data.pictures:
        if picture_item.captions == [] or picture_item.annotations == []:
            continue
        global_figures[data.name][picture_item.self_ref] = {}
        indx_text_caption = int(picture_item.captions[0].cref.split("/")[-1])
        bbox_as_dict = json.loads(
            json.dumps(
                picture_item.prov[0].bbox,
                default=lambda o: getattr(o, "__dict__", str(o)),
            )
        )
        picture_item_as_dict = json.loads(
            json.dumps(picture_item, default=lambda o: getattr(o, "__dict__", str(o)))
        )
        global_figures[data.name][picture_item.self_ref]["caption"] = data.texts[
            indx_text_caption
        ].orig
        global_figures[data.name][picture_item.self_ref]["annotation"] = (
            picture_item.annotations[0].text
        )
        global_figures[data.name][picture_item.self_ref][
            "picture"
        ] = picture_item_as_dict
        global_figures[data.name][picture_item.self_ref]["page_no"] = (
            picture_item.prov[0].page_no - 1
        )
        global_figures[data.name][picture_item.self_ref]["bbox"] = bbox_as_dict
        global_figures[data.name][picture_item.self_ref][
            "document_location"
        ] = document_location
        global_figures[data.name][picture_item.self_ref]["pkl_file"] = str(pkl_file)
        if plot:
            extract_figure_from_bbox(
                global_figures[data.name][picture_item.self_ref]["document_location"],
                global_figures[data.name][picture_item.self_ref]["page_no"],
                global_figures[data.name][picture_item.self_ref]["bbox"],
                f"extracted_{data.name}_{picture_item.self_ref}.png",
            )
    return global_figures


def find_and_loop_over_pkl_files(directory_pickles):
    pkl_files = sorted(pathlib.Path(directory_pickles).glob("*.pkl"))
    global_figures = {}
    len_pkl_files = len(pkl_files)
    counter = 0
    for pkl_file in pkl_files:
        with open(pkl_file, "rb") as f:
            data = pickle.load(f)
            counter += 1
            print(
                f"Processing {counter}/{len_pkl_files}: {data.name} processing {len(data.pictures)} pictures"
            )
            global_figures = get_figures_from_document(
                data, global_figures, pkl_file, plot=False
            )
    return global_figures


def extract_figure_from_bbox(pdf_path, page_num, bbox_dict, out_path, dpi=300):
    """
    Extract a figure from PDF using Docling-style bbox.

    Args:
        pdf_path (str): Path to the PDF.
        page_num (int): Page index (0-based).
        bbox_dict (dict): {'l': left, 't': top, 'r': right, 'b': bottom, 'coord_origin': 'BOTTOMLEFT' or 'TOPLEFT'}.
        out_path (str): Output image file path.
        dpi (int): Rendering resolution.
    """
    doc = fitz.open(pdf_path)
    page = doc[page_num]

    # Page height needed if coords are TOPLEFT
    page_height = page.rect.height

    if str(bbox_dict["coord_origin"]).endswith("BOTTOMLEFT"):
        # Convert top-left coords to bottom-left coords
        bbox = (
            bbox_dict["l"],
            page_height - bbox_dict["t"],
            bbox_dict["r"],
            page_height - bbox_dict["b"],
        )
    else:
        # Already bottom-left coords
        bbox = (bbox_dict["l"], bbox_dict["b"], bbox_dict["r"], bbox_dict["t"])

    rect = fitz.Rect(bbox)
    pix = page.get_pixmap(clip=rect, dpi=dpi)
    # if path does not exist, create it
    out_dir = pathlib.Path(out_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pix.save(out_path)

    return out_path


if __name__ == "__main__":
    directory = r"picture_exports"
    figures = find_and_loop_over_pkl_files(directory)
    # save the json
    with open("all_figures.json", "w") as f:
        json.dump(figures, f, indent=4)
