import json
import sys
from pathlib import Path

import numpy as np

from workflows.geological_cross_sections import describe_section as desc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ms5_ragss" / "ml"))
from text import TextEmbedder, attach_descriptions, split_sentences  # noqa: E402


EVIDENCE = {
    "layer_1_caption": "Figure 4-1 Northwest-southeast cross-section",
    "layer_2_citing_texts": ["Figure 4-1 shows a sandy channel."],
}


def test_clean_description_caps_words_and_strips_think():
    raw = "<think>reasoning</think>" + " ".join(["word."] * 300)
    out = desc.clean_description(raw)
    assert len(out.split()) <= desc.MAX_WORDS
    assert "think" not in out


def test_prompt_contains_caption_and_citations():
    prompt = desc.build_description_prompt(EVIDENCE)
    assert "CAPTION" in prompt and "PARAGRAPHS CITING THE FIGURE" in prompt


def test_describe_uses_llm_and_falls_back_to_caption():
    ok, err = desc.describe_cross_section(lambda llm, s, u: "A sandy channel.", None, EVIDENCE)
    assert ok == "A sandy channel." and err is None

    def broken(llm, s, u):
        raise RuntimeError("offline")

    fallback, err = desc.describe_cross_section(broken, None, EVIDENCE)
    assert fallback == EVIDENCE["layer_1_caption"] and "offline" in err

    empty, err = desc.describe_cross_section(broken, None, {})
    assert empty == "" and err == "no evidence"


def test_split_sentences_merges_short_fragments():
    text = "The section runs north to south. It is 2 km. Holocene sand overlies Pleistocene clay in the channel."
    sentences = split_sentences(text)
    assert len(sentences) == 2 and sentences[0].endswith("It is 2 km.")


def test_attach_descriptions_one_token_per_sentence_with_caption_fallback(tmp_path):
    path = tmp_path / "d.json"
    path.write_text(json.dumps({
        "REPORT-00000000000001|#/pictures/1": {"description": "First sentence is long enough. Second sentence is long too."}
    }))
    samples = [
        {"report": "REPORT-00000000000001 extra", "fig_id": "#/pictures/1", "caption": "cap"},
        {"report": "REPORT-00000000000001 extra", "fig_id": "#/pictures/2", "caption": "Only the caption here"},
    ]
    attach_descriptions(samples, path, TextEmbedder("hash"))
    assert samples[0]["tokens"].shape == (2, 64) and samples[0]["description_source"] == "llm"
    assert samples[1]["tokens"].shape == (1, 64) and samples[1]["description_source"] == "caption"
    assert isinstance(samples[0]["tokens"], np.ndarray)
