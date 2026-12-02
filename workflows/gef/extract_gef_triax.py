"""Extract report table entries and key setup/specimen values from TRX GEF files.

Collects:
- ``#ANALYSISTEXT`` lines referencing ``TableSampleLineNNNN`` / ``TableResultsLineNNNN``
  which carry ``label;unit;value`` payloads.
- ``#REPORTTEXT`` / ``#SETUPTEXT`` / ``#SETUPVAR`` / ``#SPECIMENTEXT`` /
    ``#SPECIMENVAR`` lines.

Usage:
    python workflows/gef/extract_gef_triax.py downloads -o gef_extract.json
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

TABLE_REF = re.compile(r"^Table(?:Sample|Results)Line\d+$")


def _split(line: str, maxsplit: int) -> List[str]:
    """Split a GEF value list on commas, ignoring escaped ``\\,`` separators."""
    parts = re.split(r"(?<!\\),", line, maxsplit=maxsplit)
    return [p.strip() for p in parts]


def _unescape(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text)


def parse_analysistext(body: str) -> Dict[str, Any] | None:
    """Parse ``<index>, <label>;<unit>;<value>, <tabref>`` into a dict."""
    parts = _split(body, maxsplit=2)
    if len(parts) != 3 or not TABLE_REF.match(parts[2]):
        return None
    payload = re.split(r"(?<!\\);", parts[1], maxsplit=2)
    if len(payload) < 3:
        return None
    label, unit, value = payload
    return {
        "index": int(parts[0]),
        "label": _unescape(label).strip(),
        "unit": unit.strip(),
        "value": _unescape(value).strip(),
        "tabref": parts[2],
    }


def parse_var(body: str) -> Dict[str, Any] | None:
    """Parse ``<index>, <value>, <unit>, <label>``."""
    parts = _split(body, maxsplit=3)
    if len(parts) != 4:
        return None
    return {
        "index": int(parts[0]),
        "value": _unescape(parts[1]),
        "unit": _unescape(parts[2]),
        "label": _unescape(parts[3]),
    }


def parse_text(body: str) -> Dict[str, Any] | None:
    """Parse ``<index>, <value>, <label>``."""
    parts = _split(body, maxsplit=2)
    if len(parts) != 3:
        return None
    return {
        "index": int(parts[0]),
        "value": _unescape(parts[1]),
        "unit": "",
        "label": _unescape(parts[2]),
    }


def parse_gef(path: Path) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "file": str(path),
        "table_sample": {},
        "table_results": {},
        "reporttext": {},
        "setuptext": {},
        "setupvar": {},
        "specimentext": {},
        "specimenvar": {},
    }

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith("#EOH"):
                break
            if not line.startswith("#"):
                continue
            keyword, _, body = line[1:].partition("=")
            keyword = keyword.strip().upper()
            body = body.strip()

            if keyword == "ANALYSISTEXT":
                entry = parse_analysistext(body)
                if entry is None:
                    continue
                bucket = (
                    "table_sample"
                    if entry["tabref"].startswith("TableSample")
                    else "table_results"
                )
                result[bucket][entry["tabref"]] = entry
            elif keyword in ("SETUPVAR", "SPECIMENVAR"):
                entry = parse_var(body)
                if entry is not None:
                    result[keyword.lower()][entry["index"]] = entry
            elif keyword in ("REPORTTEXT", "SETUPTEXT", "SPECIMENTEXT"):
                entry = parse_text(body)
                if entry is not None:
                    result[keyword.lower()][entry["index"]] = entry

    return result


def parse_directory(directory: Path) -> List[Dict[str, Any]]:
    return [parse_gef(p) for p in sorted(directory.rglob("*.gef"))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="GEF file or directory of GEF files")
    results = parse_directory( Path(r"P:\11212711-ragsms5\GEOLAB_Data\downloads"))
    type_of_test = {}
    type_of_test_dict = {}
    for result in results:
        value = result['reporttext'][3]['value']
        type_of_test[value] = type_of_test.get(value, 0) + 1
        type_of_test_dict[value] = type_of_test_dict.get(value, [])
        type_of_test_dict[value].append(result)
    print(type_of_test)
    # save the type_of_test_dict for further analysis
    import json
    with open("type_of_test_dict.json", "w", encoding="utf-8") as f:
        json.dump(type_of_test_dict, f, ensure_ascii=False, indent=4)
    


if __name__ == "__main__":
    main()
