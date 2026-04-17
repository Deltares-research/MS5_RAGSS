"""One-shot test: Azure GPT-4o vision with the structured JSON schema prompt."""

import json
import pathlib
import re
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from reannotate_figures_vlm import _crop_figure_to_base64, VLM_PROMPT, PDF_DIR
from dllmforge.langchain_api import LangchainAPI

NDJSON = r"P:\11212711-ragsms5\docs_from_kennisbank\fab_test_subset\figures\all_figures.ndjson"

# Load the known dike cross-section (1208254, #/pictures/22)
with open(NDJSON, "r", encoding="utf-8") as f:
    for line in f:
        doc = json.loads(line)
        doc_name = list(doc.keys())[0]
        if "1208254" in doc_name:
            figures = doc[doc_name]
            break

fig_info = figures["#/pictures/22"]
print("Caption:", fig_info.get("caption", "")[:120])
print()

pdf = str(pathlib.Path(PDF_DIR) / f"{doc_name}.pdf")
img_b64 = _crop_figure_to_base64(pdf, fig_info["page_no_0based"], fig_info["bbox"])

llm = LangchainAPI(model_provider="azure-openai")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": VLM_PROMPT},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            },
        ],
    }
]
response = llm.chat_completion(messages)
raw = response["response"]
print("RAW RESPONSE:")
print(raw)
print()

cleaned = raw.strip().lstrip("`").replace("```json", "").replace("```", "").strip()
parsed = None
try:
    parsed = json.loads(cleaned)
except json.JSONDecodeError:
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

if parsed:
    print("PARSED OK:")
    print(json.dumps(parsed, indent=2, ensure_ascii=False))
else:
    print("PARSE FAILED")
