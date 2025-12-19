import json
import pickle
import os
import random
from typing import Dict, Any

import networkx as nx
import tqdm

from ms5_ragss.chat import ChatBot
from ollama import generate



prompt_to_define_if_title_or_reference = """
You are an expert at detecting non-body content in scientific documents. Analyze the following text chunk and return True if it is any of the following:

A section or subsection title (e.g., numbered titles like "1. Introduction", "2. Methods")

Headings like "References", "Bibliography", "Introduction", "Methods", "Conclusion", etc.

A reference to another work (e.g., citation, bibliography entry)

Names of journals, conferences, or authors

Parts of the above (e.g., partial titles or reference snippets)

Empty chunks or chunks consisting only of whitespace

One or two words that are not part of the body text but could be a title or reference

Web pages, reference links, or email addresses (e.g., "www.elsevier.com/locate/quascirev

")

Mentions of "ScienceDirect" or similar platforms

Copyright statements (e.g., "© 2024 by the authors. Licensee MDPI, Basel, Switzerland...")

Return False only if the chunk is normal body text that could appear as part of a section’s content.

Respond only with True or False. No explanation

Chunk: {chunk_text}
"""

import requests
import random


def is_valid_chunk(text: str) -> bool:
    stripped = text.strip()
    # Use LLM-based check for title/reference classification
    is_title_or_reference = generate("llama3.2:1b",prompt_to_define_if_title_or_reference.format(chunk_text=stripped)
    )

    if isinstance(is_title_or_reference.response, str) and is_title_or_reference.response.split("\n")[-1].lower() == "true":
        return False
    return True


def extract_embedded_nodes(G: nx.Graph, chat_bot: ChatBot) -> Dict[str, Dict[str, Any]]:
    embedded_nodes: Dict[str, Dict[str, Any]] = {}
    for n, d in tqdm.tqdm(G.nodes.items(), desc="Extracting embedded nodes"):
        if d.get("type", "") == "Chunk" and d.get("name", "") == "text":
            is_valid = is_valid_chunk(d.get("text", ""))
            # print randomly some texts and their validity
            if random.random() < 0.01:
                print(f"Node: {n}\nText: {d.get('text', '')}\nIs valid: {is_valid}\n")
            if is_valid:
                # Convert any non-JSON-serializable fields
                node_record = {}
                for k, v in d.items():
                    if k == "embedding":
                        # Expect list/array-like
                        try:
                            node_record[k] = list(v)
                        except Exception:
                            node_record[k] = v  # fallback
                    else:
                        node_record[k] = v
                embedded_nodes[n] = node_record
    return embedded_nodes


def main():
    graph_file = r"P:\11211476-ragss\vectorstores\graph_database_full/knowledge_graph_full.pkl"
    output_file = r"P:\11211476-ragss\vectorstores\graph_database_full/embedded_nodes_full.json"

    if not os.path.isfile(graph_file):
        raise FileNotFoundError(f"Graph file not found: {graph_file}")

    with open(graph_file, "rb") as f:
        G = pickle.load(f)
    if not isinstance(G, nx.Graph):
        raise TypeError("Loaded object is not a NetworkX Graph")

    chat_bot = ChatBot(base_url="http://localhost:11434", llm_model_name="llama3.1:1b")
    embedded_nodes = extract_embedded_nodes(G, chat_bot)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(embedded_nodes, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(embedded_nodes)} embedded nodes to {output_file}")


if __name__ == "__main__":
    main()
