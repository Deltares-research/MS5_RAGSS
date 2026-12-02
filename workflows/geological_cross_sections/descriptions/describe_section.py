"""LLM-written description (max 200 words) of a cross-section figure.

Built from the evidence already collected for the figure: caption, VLM annotation,
text inside the figure and the paragraphs citing the figure. The description is the
only text that conditions the ML model.
"""

import pathlib
import re

MAX_WORDS = 200
_PROMPT_DIR = pathlib.Path(__file__).resolve().parents[1] / "prompts"
_FALLBACK_PROMPT = (
    "/no_think\nDescribe the geological cross-section in at most 200 words, "
    "using only the evidence. Return plain text only."
)


def load_prompt() -> str:
    files = sorted(
        _PROMPT_DIR.glob("describe_cross_section_v*.md"),
        key=lambda p: int(re.search(r"_v(\d+)\.md$", p.name).group(1)),
    )
    return files[-1].read_text(encoding="utf-8") if files else _FALLBACK_PROMPT


def build_description_prompt(evidence: dict, max_cites: int = 12, max_chars: int = 1500) -> str:
    parts = []
    cap = (evidence.get("layer_1_caption") or "").strip()
    ann = (evidence.get("layer_1_annotation") or "").strip()
    kids = [t for t in evidence.get("layer_1_children_texts") or [] if t]
    cites = [t.strip() for t in evidence.get("layer_2_citing_texts") or [] if t and t.strip()]
    if cap:
        parts.append(f"CAPTION:\n{cap}")
    if ann:
        parts.append(f"VISUAL DESCRIPTION OF FIGURE:\n{ann[:max_chars]}")
    if kids:
        parts.append("TEXT INSIDE THE FIGURE:\n" + " | ".join(kids)[:max_chars])
    if cites:
        parts.append(
            "PARAGRAPHS CITING THE FIGURE:\n"
            + "\n---\n".join(c[:max_chars] for c in cites[:max_cites])
        )
    return "\n\n".join(parts)


def clean_description(raw: str, max_words: int = MAX_WORDS) -> str:
    """Strip think tags and markdown, then hard-cap the word count."""
    text = (raw or "").split("</think>")[-1]
    text = re.sub(r"[`*#]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split(" ")
    if len(words) > max_words:
        text = " ".join(words[:max_words])
        # cut back to the last full sentence when possible
        cut = max(text.rfind(". "), text.rfind("."))
        if cut > len(text) * 0.6:
            text = text[: cut + 1]
    return text


def has_evidence(evidence: dict) -> bool:
    return bool(
        (evidence.get("layer_1_caption") or "").strip()
        or (evidence.get("layer_2_citing_texts") or [])
        or (evidence.get("layer_1_annotation") or "").strip()
    )


def call_llm(llm, system_prompt: str, user_content: str) -> str:
    if hasattr(llm, "chat_text"):  # Azure client (map_alignment_vlm.AzureMapClient)
        return llm.chat_text(system_prompt, user_content)
    from langchain_core.messages import HumanMessage, SystemMessage

    response = llm._generate(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_content)]
    )
    return response.generations[0].message.content


def describe_cross_section(call_llm, llm, evidence: dict) -> tuple[str, str | None]:
    """Return ``(description, error)``. On failure the description falls back to the caption."""
    caption = (evidence.get("layer_1_caption") or "").strip()
    if not has_evidence(evidence):
        return "", "no evidence"
    try:
        raw = call_llm(llm, load_prompt(), build_description_prompt(evidence))
        desc = clean_description(raw)
        if desc:
            return desc, None
        return clean_description(caption), "empty LLM response"
    except Exception as exc:  # LLM unavailable: keep the pipeline going
        return clean_description(caption), f"{type(exc).__name__}: {exc}"
