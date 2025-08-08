import re

MainLithology5104 = {
    "K": "clay",
    "Z": "sand",
    "V": "peat",
    "L": "silt",
    "G": "gravel",
    "SHE": "shells",
    "GM": "no sample",
    "NBE": "unknown",
}


def find_coordinates_in_string(string: str) -> tuple | None:
    # Extract two numbers (e.g., coordinates) from location_answer using regex
    match = re.findall(r"[-+]?\d*\.\d+|\d+", string)
    if len(match) >= 2:
        x, y = float(match[0]), float(match[1])
    else:
        x, y = None, None
    return x, y
