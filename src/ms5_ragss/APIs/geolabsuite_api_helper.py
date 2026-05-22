import json
import os
from pathlib import Path
import shutil
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests
import urllib3

# To avoid warnings of connecting with https without certificate
urllib3.disable_warnings()


@dataclass
class GeolabSuiteApi:
    token: Optional[str] # JWT token for authentication always required
    host: str = "geolab.avi.directory.intra"
    port: Optional[int] = 0
    protocol: str = "https"

    def __post_init__(self):
        # Try to ping host (1 retry)
        _flag = "-n" if os.name == "nt" else "-c"
        _response = os.system(f"ping {_flag} 1 {self.host}")
        if not _response == 0:
            raise RuntimeError(f"Server {self.host} is not reachable")
    
    def check_authentication(self) -> bool:
        """Check if the provided token is valid by making a test request."""
        try:
            response = requests.get(f"{self.protocol}://{self.host}/api/Auth/{self.token}", verify=False)
            return response.status_code == 200
        except requests.RequestException as e:
            print(f"Authentication check failed: {e}")
            return False

    def get_geo_data(self, param: dict) -> Dict[str, Any]:
        """Get geological data for a given project number."""
        try:
            response = requests.get(f"{self.protocol}://{self.host}/api/GeoData/", param, verify=False)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            print(f"Failed to get geological data : {e}")
            return {}
    
    def _save_file_from_response(self, response: requests.Response, output_dir: str) -> List[str]:
        # name of the file 
        filename = response.url.split("fileName=")[-1]
        output_path = Path(output_dir) / filename
        with open(output_path, "wb") as f:
            f.write(response.content)
        return [str(output_path)]    
    
    def download_geo_file(self, params: dict, output_dir: str) -> List[str]:
        """Download geological files based on provided parameters."""
        try:
            headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
            response = requests.get(f"{self.protocol}://{self.host}/api/Download/", params, headers=headers, verify=False, stream=True)
            response.raise_for_status()
            return self._save_file_from_response(response, output_dir)
        except requests.RequestException as e:
            print(f"Failed to download geological files for params: {params}: {e}")
            return []

def download_files_from_project(token, output_dir, project_number="1208254", copy=True):
    api = GeolabSuiteApi(token=token)
    if api.check_authentication():
        print("Authentication successful!")
    else:
        print("Authentication failed.")
    # now let's get some data
    param = {"ProjectNumber": project_number, "IncludeConfidentialData": True, "Phase": "Report GEF "}
    data = api.get_geo_data(param)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         
    files_downloaded = []
    for item in data:
        filename = item['experimentFile']['relativePath']
        param_file = {'fileName': filename}
        if copy:
            api.download_geo_file(param_file, output_dir=output_dir)
        files_downloaded.append(filename)
    return files_downloaded, data


if __name__ == "__main__":
    # Example usage
    token = os.getenv("TOKEN_GEOLAB")
    output_dir = "downloads"
    # create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    download_files_from_project(token, output_dir)
    


