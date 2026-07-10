"""Test Ollama: first qwen3.5 (text), then qwen2.5vl:72b (VLM)."""
import requests

LOG = "/u/camposmo/test_vlm_result.txt"

def log(msg):
    print(msg, flush=True)
    with open(LOG, "a") as f:
        f.write(msg + "\n")

def test_model(model, url="http://localhost:11434/v1/chat/completions"):
    log(f"\n--- Testing {model} ---")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello in one word."}],
        "max_tokens": 10,
        "stream": False,
    }
    try:
        r = requests.post(url, json=payload, timeout=500)
        log(f"Status: {r.status_code}")
        log(f"Response: {r.text[:300]}")
    except Exception as e:
        log(f"Error: {e}")

log("=== test_vlm.py started ===")
test_model("qwen2.5vl:72b")
log("=== done ===")

