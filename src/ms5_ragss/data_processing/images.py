import fitz  # PyMuPDF
import pathlib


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
    pix = read_picture_bbox_return_array(pdf_path, page_num, bbox_dict, dpi=dpi)
    # if path does not exist, create it
    out_dir = pathlib.Path(out_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pix.save(out_path)
    
    return out_path

def read_picture_bbox_return_array(pdf_path, page_num, bbox_dict, dpi=300):
    """
    Extract a figure from PDF using Docling-style bbox.
    
    Args:
        pdf_path (str): Path to the PDF.
        page_num (int): Page index (0-based).
        bbox_dict (dict): {'l': left, 't': top, 'r': right, 'b': bottom, 'coord_origin': 'BOTTOMLEFT' or 'TOPLEFT'}.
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
    return pix