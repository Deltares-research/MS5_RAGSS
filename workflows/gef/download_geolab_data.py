"""Collect and download data from the GeoLab Suite API.

Fill in LOCATION and TEST_TYPE below (or pass them on the command line) to
filter which experiment files are collected.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import dotenv

from ms5_ragss.APIs.geolabsuite_api_helper import GeolabSuiteApi

dotenv.load_dotenv()

OUTPUT_DIR = Path("downloads")

def collect_records(api: GeolabSuiteApi, query: Dict[str, Any]) -> List[Dict[str, Any]]:
    data = api.get_geo_data(query)
    if not data:
        return []
    return list(data)


def download_records(
    api: GeolabSuiteApi, records: List[Dict[str, Any]], output_dir: Path
) -> List[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[str] = []
    for record in records:
        experiment_file = record.get("experimentFile") or {}
        relative_path = experiment_file.get("relativePath")
        if not relative_path:
            continue
        paths = api.download_geo_file(
            {"fileName": relative_path}, output_dir=str(output_dir)
        )
        downloaded.extend(paths)
    return downloaded


def main() -> None:

    token = os.getenv("TOKEN_GEOLAB")
    if not token:
        raise RuntimeError("Environment variable TOKEN_GEOLAB is not set")

    api = GeolabSuiteApi(token=token)
    if not api.check_authentication():
        raise RuntimeError("Authentication with the GeoLab Suite API failed")

    query = "https://geolab.avi.directory.intra/api/GeoData?experimentType=TRX&experimentPhase=Report GEF&IncludeConfidentialData=True"
    # send request to the API with the authentication token
    import requests
    auth = requests.get(
                f"https://geolab.avi.directory.intra/api/Auth/{token}", verify=False
            )
    # authorization header with the bearer token
    response = requests.get(query, headers={"Authorization": f"Bearer {token}"}, verify=False)
    records = response.json() if response.status_code == 200 else []
    print(f"Found {len(records)} records for query: {query}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = OUTPUT_DIR / "geolab_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"Metadata written to {metadata_path}")
    records_results = [record for record in records if 'Report GEF' in record.get("experimentPhase", "")]

    downloaded = download_records(api, records_results, OUTPUT_DIR)
    print(f"Downloaded {len(downloaded)} files to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
