"""Geology text: the LLM-written section description (one embedding per sentence) as model conditioning.

Legacy: chunk docling markdown reports and embed chunks at section/site/unit level (used by train.py).
"""
import json
import re
from pathlib import Path

import numpy as np

DEFAULT_EMBEDDER = "intfloat/multilingual-e5-large"  # same model as ms5_ragss.chat
SETTING_RE = re.compile(r"geolog|setting|stratigraph|holocene|pleistocene|quaternary|depositional", re.I)
UNIT_CODES = ["ANAWA", "NAWA", "NAWO", "NIHO", "NIBA", "BX", "KW", "EE", "OO", "BR", "NAWOBE", "NIBA", "AAOM", "TOBA", "RUBO"]
UNIT_RE = re.compile(r"\b(" + "|".join(UNIT_CODES) + r")\b|Formation|Member", re.I)


def chunk_markdown(md_path, max_chars=1200):
    """Split a docling markdown into heading-aware chunks: list of dict(heading, text)."""
    chunks, heading, buf = [], "", []

    def flush():
        text = " ".join(buf).strip()
        for i in range(0, len(text), max_chars):
            piece = text[i:i + max_chars].strip()
            if len(piece) > 80:
                chunks.append(dict(heading=heading, text=piece))
        buf.clear()

    for line in Path(md_path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            flush()
            heading = line.lstrip("# ").strip()
        elif line.strip() and not line.startswith(("|", "<!--", "![")):
            buf.append(line.strip())
    flush()
    return chunks


def figure_number(caption):
    m = re.search(r"Fig(?:ure)?\.?\s*(\d+)\s*[-\u2013.]\s*(\d+)", caption or "")
    return f"{m.group(1)}-{m.group(2)}" if m else None


def select_chunks(chunks, caption, k_section=None, k_site=4, k_unit=4):
    """Pick chunk text at section / site / unit level. Returns dict level -> list[str].

    section = every chunk that mentions this figure ("Figure 4-1"); k_section=None keeps all of them.
    """
    num = figure_number(caption)
    fig_re = None
    if num:
        a, b = num.split("-")
        fig_re = re.compile(rf"Fig(?:ure)?s?\.?\s*{a}\s*[-\u2013.]\s*{b}\b")
    section = [c["text"] for c in chunks if fig_re and fig_re.search(c["text"])][:k_section]
    site = [c["text"] for c in chunks if SETTING_RE.search(c["heading"])][:k_site]
    unit = [c["text"] for c in chunks if UNIT_RE.search(c["heading"])][:k_unit]
    return dict(section=section, site=site, unit=unit)


def find_markdown(docling_dir, report):
    """Docling md name equals the report key (whitespace/newlines normalised)."""
    norm = lambda s: re.sub(r"\s+", "", s)
    for p in Path(docling_dir).glob("*.md"):
        if norm(p.stem) == norm(report):
            return p
    return None


class TextEmbedder:
    """Frozen sentence embedder with a deterministic TF-IDF/SVD fallback (offline)."""

    def __init__(self, model_name=DEFAULT_EMBEDDER, dim_fallback=64):
        self.dim = None
        self.model = None
        try:
            if model_name == "hash":
                raise RuntimeError("forced fallback")
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_name)
            self.dim = self.model.get_sentence_embedding_dimension()
        except Exception:  # offline or model not cached
            self.dim = dim_fallback
            self._vec = None

    def embed(self, texts):
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.model is not None:
            prefixed = [f"passage: {t}" for t in texts]
            return self.model.encode(prefixed, normalize_embeddings=True).astype(np.float32)
        from sklearn.feature_extraction.text import HashingVectorizer

        h = HashingVectorizer(n_features=self.dim, alternate_sign=True, norm="l2")
        return h.transform(texts).toarray().astype(np.float32)


def split_sentences(text, min_chars=25):
    """Split a description into sentences; fragments shorter than min_chars join the previous sentence."""
    out = []
    for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", (text or "").strip()):
        part = part.strip()
        if not part:
            continue
        if out and len(part) < min_chars:
            out[-1] += " " + part
        else:
            out.append(part)
    return out


def load_descriptions(path):
    """section_descriptions.json -> {"<report[:21]>|<fig_id>": description}."""
    if not path or not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: v["description"] for k, v in data.items() if v.get("description")}


def attach_descriptions(samples, descriptions_path, embedder):
    """Model text input: the LLM-written description of the section, one embedding per sentence.

    Sets s["description"] (str), s["sentences"] (list[str]) and s["tokens"] (n_sentences, dim).
    Sections without a description fall back to their caption (one token); none -> zero tokens.
    """
    descriptions = load_descriptions(descriptions_path)
    for s in samples:
        desc = descriptions.get(f"{s['report'][:21]}|{s['fig_id']}")
        s["description_source"] = "llm" if desc else ("caption" if s.get("caption") else "none")
        s["description"] = desc or s.get("caption") or ""
        s["sentences"] = split_sentences(s["description"])
        s["tokens"] = embedder.embed(s["sentences"])
    return samples


def attach_text(samples, docling_dir, embedder, levels=("section", "site", "unit")):
    """Add sample['text'] = {level: (n, dim) embeddings} and raw chunk text under sample['text_raw'] (legacy levels)."""
    cache = {}
    for s in samples:
        md = find_markdown(docling_dir, s["report"])
        if md is None:
            s["text_raw"], s["text"] = {}, {lv: embedder.embed([]) for lv in levels}
            continue
        if md not in cache:
            chunks = chunk_markdown(md)
            texts = [c["text"] for c in chunks]
            cache[md] = (chunks, dict(zip(texts, embedder.embed(texts))))   # whole report embedded once
        chunks, vectors = cache[md]
        raw = select_chunks(chunks, s["caption"])
        caption = [s["caption"]] if s["caption"] else []
        embed = lambda texts: (np.stack([vectors[t] if t in vectors else embedder.embed([t])[0] for t in texts])
                               if texts else embedder.embed([]))
        s["text_raw"] = dict(raw, section=caption + raw["section"])
        s["text"] = {lv: embed(s["text_raw"].get(lv, [])) for lv in levels}
    return samples
