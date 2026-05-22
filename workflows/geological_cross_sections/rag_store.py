"""
rag_store.py

Pluggable RAG context layer for extract_figure_context.py.

Each RagStore wraps a FAISS vector store (LangChain format) and declares
which LLM calls it feeds: "geolocation", "geo_data", or both.

Usage — in the extract_figure_context.py config block::

    _RAG_STORE_CONFIGS = [
        RagStore("dinoloket",  path=r"P:\\...\\faiss_index_dinoloket",
                 query_for=("geo_data",)),
        RagStore("geology_nl", path=r"P:\\...\\faiss_index_geology_nl",
                 query_for=("geo_data", "geolocation")),
    ]

When the list is empty (default) the pipeline behaves exactly as before —
no embedding model is loaded, no extra latency, no code changes needed.
"""

from __future__ import annotations

from typing import Sequence


class RagStore:
    """Wraps a single FAISS vector store for context injection into LLM prompts."""

    def __init__(
        self,
        name: str,
        path: str,
        query_for: Sequence[str] = ("geo_data",),
        k: int = 5,
    ):
        self.name = name
        self.path = str(path)
        self.query_for = set(query_for)  # "geo_data" | "geolocation"
        self.k = k
        self._store = None

    def load(self, embeddings) -> "RagStore":
        """Load the FAISS index from disk.

        Args:
            embeddings: a HuggingFaceEmbeddings (or compatible) instance.
        """
        from langchain_community.vectorstores import FAISS

        self._store = FAISS.load_local(
            self.path, embeddings, allow_dangerous_deserialization=True
        )
        print(f"  [RAG] Loaded '{self.name}' ({self.path})")
        return self

    @property
    def is_loaded(self) -> bool:
        return self._store is not None

    def query(self, text: str, k: int | None = None) -> str:
        """Retrieve top-k chunks and return them as a labelled string."""
        if not self.is_loaded or not text.strip():
            return ""
        docs = self._store.similarity_search(text, k=k or self.k)
        if not docs:
            return ""
        parts = [
            f"[{self.name} — excerpt {i + 1}]\n{d.page_content}"
            for i, d in enumerate(docs)
        ]
        return "\n\n".join(parts)


def load_rag_stores(
    stores: list[RagStore], embedding_model_path: str
) -> list[RagStore]:
    """Load the embedding model once and initialise all configured stores.

    Returns the subset that loaded successfully.
    Returns an empty list when no stores are configured or when
    langchain_community is unavailable.
    """
    if not stores:
        return []
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    except ImportError:
        print("Warning: langchain_community not available — RAG stores disabled.")
        return []

    print(f"Loading embedding model from {embedding_model_path} ...")
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model_path,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:
        print(f"Warning: could not load embedding model — RAG stores disabled. ({exc})")
        return []
    loaded = []
    for store in stores:
        try:
            store.load(embeddings)
            loaded.append(store)
        except Exception as exc:
            print(f"  [RAG] Warning: could not load store '{store.name}': {exc}")
    return loaded


def query_rag_stores(stores: list[RagStore], text: str, target: str) -> str:
    """Query all stores where *target* is in ``store.query_for``.

    Args:
        stores: list of loaded RagStore objects.
        text:   query string (e.g. figure caption + filename).
        target: ``"geolocation"`` or ``"geo_data"``.

    Returns:
        Combined context string, or ``""`` when nothing is retrieved.
    """
    if not stores:
        return ""
    parts = [store.query(text) for store in stores if target in store.query_for]
    parts = [p for p in parts if p]
    return "\n\n".join(parts) if parts else ""
