import os

import requests

BASE_URL = os.environ.get("OLLAMA_BASE_URL", "https://chat-api.directory.intra/")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.6:latest")


def list_models():
    response = requests.get(f"{BASE_URL}/api/tags", verify=False, timeout=30)
    response.raise_for_status()
    data = response.json()
    return [item["name"] for item in data.get("models", [])]


try:
    available_models = list_models()
    print(f"Available models on {BASE_URL}: {available_models}")
    if MODEL not in available_models:
        if available_models:
            print(f"Requested model {MODEL!r} not found, using {available_models[0]!r} instead.")
            MODEL = available_models[0]
        else:
            raise RuntimeError(f"No models are installed on {BASE_URL}")

    payload = {
        "model": MODEL,
        "prompt": "Say hello.",
        "stream": False,
        "options": {"temperature": 0.2, "max_tokens": 64},
    }

    print(f"POST {BASE_URL}/api/generate  (model={MODEL})")
    resp = requests.post(f"{BASE_URL}/api/generate", json=payload, verify=False, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    print("Response:", data.get("response", data))
except requests.exceptions.ConnectionError as e:
    print("CONNECTION ERROR — server unreachable:", e)
except requests.exceptions.HTTPError as e:
    print("HTTP ERROR:", e, resp.text[:500])
except Exception as e:
    print("ERROR:", e)
