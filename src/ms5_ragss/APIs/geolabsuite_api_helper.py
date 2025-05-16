import json
import os
import shutil
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests
import urllib3

# To avoid warnings of connecting with https without certificate
urllib3.disable_warnings()


@dataclass
class GeolabSuiteApi:
    host: str = "geolab-test.avi.directory.intra"
    port: Optional[int] = 0
    protocol: str = "https"

    def __post_init__(self):
        # Try to ping host (1 retry)
        _flag = "-n" if os.name == "nt" else "-c"
        _response = os.system(f"ping {_flag} 1 {self.host}")
        if not _response == 0:
            raise RuntimeError(f"Server {self.host} is not reachable")

    @property
    def base_route(self) -> str:
        # Replace this route with your local address
        # or our test/production server
        _route = f"{self.protocol}://{self.host}"
        if self.port:
            _route += f":{self.port}"
        return _route

    @property
    def api_route(self) -> str:
        return f"{self.base_route}/api"

    @property
    def version(self) -> requests.Response:
        return requests.get(f"{self.base_route}", verify=False)

    def get_metadata(
        self, endpoint: str, params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Fetch data from the API for a given endpoint."""
        url = f"{self.api_route}/{endpoint}"
        try:
            response = requests.get(url, params=params, verify=False)
            response.raise_for_status()
            text = response.text
            if text.startswith("{") or text.startswith("["):
                return json.loads(text)
            else:
                raise ValueError(f"Unexpected response format: {text}")
        except requests.RequestException as e:
            raise RuntimeError(f"Error fetching data from {url}: {e}")

    def files_from_metadata(
        self, metadata: List[Dict[str, Any]], output_folder: str
    ) -> Dict[str, str]:
        """Extract file names from metadata."""
        files = {}
        for item in metadata:
            filename = item.get("measurementFileName")
            if filename:
                fullpath = filename.get("fullPath")
                if fullpath:
                    file_url = f"{fullpath}"
                    # copy paste using the file name
                    file_name = os.path.basename(file_url)
                    file_path = os.path.join(output_folder, file_name)
                    files[file_name] = file_path
                    copied_file = shutil.copy2(file_url, file_path)
                    if not copied_file:
                        raise RuntimeError(
                            f"Failed to copy file from {file_url} to {file_path}"
                        )
        return files
