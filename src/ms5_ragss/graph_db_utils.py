"""Graph retrieval utilities.

This module provides a `GraphRetriever` class and helper utilities
for retrieving and re-ranking text chunks stored in a graph-like
structure. It supports embedding-based retrieval, BM25 re-ranking,
and optional cross-encoder reranking. The helpers also include
filtering heuristics for discarding boilerplate or reference-like
chunks.

The module is intended for small-to-medium in-memory graphs used
for RAG-style retrieval workflows.
"""

import json
import os
import pickle
import re
import time

import numpy as np
import tqdm
from langchain.schema import HumanMessage
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity

from ms5_ragss.bm25_reranker_class import Bm25ReRanker
from ms5_ragss.chat import ChatBot

CITATION_LIKE = [
    r"^\[\d+\]\s",  # [1] Reference entry
    r"^\d+\.\s+[A-Z][a-z]+",  # 1. Author Name
    r".+\(\d{4}\)\.?$",  # (2020).
    r"https?:\/\/\S+",  # URLs
    r"DOI:\s*\S+",  # DOI entries
    r"([A-Z][a-z]+,\s*[A-Z]\.?)+(?:\s*(and|&)\s*[A-Z][a-z]+,\s*[A-Z]\.?)?",  # Author list with initials: "Lastname, A.B., Lastname, C.D."
    r"\b(19|20)\d{2}[.:]?\b",  # Year forms: 1999., 2020: , 1987
    r"\b\d{1,4},\s*\d{1,5}(-\d{1,5})?\b",  # Journal volume + pages: "22, 1579-87"
    r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){2,}",  # Title-case sequences typical in references
    r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,}\b",  # Quaternary, Geoscience, Science Reviews, etc. (capitalized academic words)
]

BOILERPLATE = [r"^page\s*\d+", r"© \d{4}", r"^(chapter|section)\s*\d+"]


class GraphRetriever:
    def __init__(
        self,
        graph,
        embedding_model,
        relational_similarity_db,
        relational_similarity_db_json,
        min_chunk_length=50,
        min_chunk_words=5,
        cross_encoder_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        """Initialize a GraphRetriever.

        Args:
            graph: Graph-like object (e.g., networkx.Graph) containing nodes
                with text chunks and vector nodes holding embeddings.
            embedding_model: Embedding model providing `embed_query`.
            relational_similarity_db (dict): Mapping of document pair
                keys to relational similarity scores.
            relational_similarity_db_json (dict): Metadata JSON for nodes
                (used to pre-filter nodes by type).
            min_chunk_length (int): Minimum number of characters for a
                chunk to be considered.
            min_chunk_words (int): Minimum number of words for a chunk to
                be considered.
            cross_encoder_model_name (str): Name of CrossEncoder model.

        The constructor collects embedded nodes from the graph and
        initializes helper objects such as a chat bot and a cross
        encoder instance.
        """
        self.graph = graph
        # Collect all nodes with embeddings
        self.min_chunk_length = min_chunk_length
        self.min_chunk_words = min_chunk_words
        self.chat_bot = ChatBot()
        self.embedded_nodes = {}
        # Pre-filter nodes by type first (much faster)
        chunk_nodes = [
            (n, d)
            for n, d in graph.nodes(data=True)
            if relational_similarity_db_json.get(n, {}).get("name") == "text"
        ]

        seen_texts = (
            set()
        )  # Use set for O(1) duplicate checking instead of list iteration

        for n, d in tqdm.tqdm(chunk_nodes, desc="Collecting embedded nodes"):
            text = d.get("text", "")

            # Check duplicate with set (much faster than iterating embedded_nodes)
            if text in seen_texts or not self.filter_chunk(text):
                continue

            seen_texts.add(text)
            self.embedded_nodes[n] = d

            # Get embedding directly from graph without list comprehension
            for neighbor in self.graph.neighbors(n):
                if "Vector" in neighbor:
                    self.embedded_nodes[n]["embedding"] = self.graph.nodes[neighbor].get(
                        "embedding", []
                    )
                    break  # Stop after first Vector node found
        self.embedded_node_ids = list(self.embedded_nodes.keys())
        self.embedded_node_embeddings = np.array(
            [d["embedding"] for d in self.embedded_nodes.values()]
        )
        self.embedding_model = embedding_model
        self.relational_similarity_db = relational_similarity_db
        self.cross_encoder = CrossEncoder(cross_encoder_model_name)

    def default_rag_prompt(self):
        """Return the default RAG prompt used when constructing queries.

        Returns:
            str: Instructional prompt for the language model.
        """
        return "Use the following context to answer the question below."

    def save_model(self, path):
        """Persist the retriever instance to disk using pickle.

        Non-picklable attributes (embedding model, chat bot, cross encoder)
        are temporarily removed before serialization and restored after.

        Args:
            path (str): Filesystem path where the pickled object will be
                written.
        """
        # Temporarily remove unpicklable objects
        embedding_model = self.embedding_model
        chat_bot = self.chat_bot
        cross_encoder = self.cross_encoder

        self.embedding_model = None
        self.chat_bot = None
        self.cross_encoder = None

        try:
            with open(path, "wb") as f:
                pickle.dump(self, f)
        finally:
            # Restore them
            self.embedding_model = embedding_model
            self.chat_bot = chat_bot
            self.cross_encoder = cross_encoder

    def invoke_and_ask_chat_bot(self, prompt):
        """Send a prompt to the chat bot and return the textual response.

        Args:
            prompt (str): The prompt text to send.

        Returns:
            str: Chat bot response content.
        """
        response = self.chat_bot.chat([HumanMessage(content=prompt)])
        return response.content

    def retrieve_using_bm25(self, query, top_k=5):
        """Retrieve top-k chunks using a simple BM25 re-ranker.

        This method builds a BM25 index over available chunk texts and
        returns the highest-scoring results for the tokenized query.

        Args:
            query (str): Raw query string.
            top_k (int): Number of top results to return.

        Returns:
            list[dict]: Each result contains `node`, `similarity`,
                `embedding`, `type`, and `text` keys.
        """
        node_names = list(self.embedded_nodes.keys())
        corpus = np.array([d["text"] for d in self.embedded_nodes.values()])
        # initialize BM25
        bm25 = Bm25ReRanker(corpus=corpus)
        query_tokens = bm25.tokenize(query)
        ranked_indices = bm25.rank(query_tokens)
        top_indices = [i[0] for i in ranked_indices[:top_k]]

        results = []
        for counteri, i in enumerate(top_indices):
            node_name = node_names[i]
            node_data = self.embedded_nodes[node_name]
            results.append(
                {
                    "node": node_name,
                    "similarity": float(ranked_indices[counteri][1]),
                    "embedding": node_data.get("embedding"),
                    "type": node_data.get("type"),
                    "text": node_data.get("text"),
                }
            )
        return results

    def rerank_using_cross_encoder(self, query, retrieved_chunks):
        """Re-rank retrieved chunks using a CrossEncoder.

        Args:
            query (str): The original query text.
            retrieved_chunks (list[dict]): Retrieved chunk dicts with a
                `text` field.

        Returns:
            list[dict]: The input chunks sorted by cross-encoder score
                (descending).
        """
        # prepare inputs for cross encoder
        cross_encoder_inputs = [[query, chunk["text"]] for chunk in retrieved_chunks]
        scores = self.cross_encoder.predict(cross_encoder_inputs)
        # pair each chunk with its score
        scored_chunks = list(zip(retrieved_chunks, scores))
        # sort by score descending
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        reranked_chunks = [chunk_score[0] for chunk_score in scored_chunks]
        return reranked_chunks

    def ask_chat_bot(self, query):
        """Assemble a prompt from retrieved context and ask the chat bot.

        The method retrieves context using :meth:`hybrid_retriever`, builds
        a prompt including the top contexts and the question, and forwards
        it to the underlying chat model.

        Args:
            query (str): User question.

        Returns:
            str: Raw model text response.
        """
        # retrieve the context from retriever
        context = self.hybrid_retriever(
            query, top_k=5, anchor_nodes=3, alpha=0.7, beta=0.3
        )
        prompt = "/nothink" + self.default_rag_prompt()
        prompt += f"\nQuestion: {query}\n\n"
        prompt += "Context:\n"
        for idx, ctx in enumerate(context):
            prompt += f"Context {idx + 1} (Score: {ctx['hybrid_score']:.4f}): {ctx['chunk']}\n"

        kwargs = {"temperature": 0.2, "max_tokens": 80000}
        response = self.chat_bot.llm._generate([HumanMessage(content=prompt)], **kwargs)
        return response.generations[0].text

    def check_if_chunk_is_duplicate(self, chunck):
        """Return True if a chunk with the same text already exists.

        Args:
            chunck (dict): A chunk dict that contains a `text` field.

        Returns:
            bool: True if a duplicate chunk text exists in `embedded_nodes`.
        """
        is_duplicate = [
            d for d in self.embedded_nodes.values() if d.get("text") == chunck["text"]
        ]
        if any(is_duplicate):
            return True
        return False

    def is_reference_line(self, line):
        """Detect whether a line looks like a bibliographic reference.

        Args:
            line (str): Single line of text.

        Returns:
            bool: True if the line matches any reference-like pattern.
        """
        return any(re.search(p, line) for p in CITATION_LIKE)

    def filter_chunk(self, chunk):
        """Apply heuristic filters to determine chunk usefulness.

        The heuristics remove very short text, chunks dominated by
        reference-like lines, boilerplate patterns, and likely labels
        or titles.

        Args:
            chunk (str): Raw chunk text.

        Returns:
            bool: True if the chunk should be kept, False to discard.
        """
        text = chunk.strip()

        # 1. Remove extremely short content
        if len(text.split()) < 5:
            return False

        # 2. Remove reference-like lines
        lines = text.split("\n")
        ref_like_lines = sum(self.is_reference_line(line) for line in lines)
        if ref_like_lines / max(1, len(lines)) > 0.5:
            return False

        # 3. Remove boilerplate
        if any(re.search(p, text.lower()) for p in BOILERPLATE):
            return False

        # 4.  checks for labels/titles
        if self.looks_like_label(text):
            return False

        return True

    def looks_like_label(self, chunk, min_words=10, uppercase_ratio=0.6):
        """Heuristic to detect label-like or title-like chunks.

        Args:
            chunk (str): Chunk text.
            min_words (int): If chunk has fewer than this many words,
                treat it as a label.
            uppercase_ratio (float): If fraction of uppercase words is at
                least this value, treat as a label/title.

        Returns:
            bool: True when the chunk likely represents a label/title
                or otherwise non-informative short snippet.
        """
        words = chunk.split()
        if len(words) < min_words:
            return True  # too short to be meaningful

        num_upper = sum(1 for w in words if w.isupper())
        ratio_upper = num_upper / max(1, len(words))

        # Many uppercase words → likely a label or title
        if ratio_upper >= uppercase_ratio:
            return True

        # Few alphabetic words → mostly numbers/abbreviations
        num_alpha = sum(1 for w in words if re.search(r"[a-zA-Z]", w))
        if num_alpha / len(words) < 0.5:
            return True

        return False

    def retrieve_from_text(self, query_text, top_k=5):
        """Retrieve top-k nearest chunks for a raw query string.

        Args:
            query_text (str): Raw textual query.
            top_k (int): Number of top matches to return.

        Returns:
            list[dict]: Retrieval results produced by :meth:`retrieve_from_vector`.
        """
        # Generate embedding for the query text
        query_vector = self.embedding_model.embed_query(query_text)
        return self.retrieve_from_vector(query_vector, top_k=top_k)

    def retrieve_from_vector(self, query_vector, top_k=5):
        """Retrieve nearest embedded nodes by cosine similarity.

        Args:
            query_vector (Sequence[float]): Query embedding vector.
            top_k (int): Number of top matches to return.

        Returns:
            list[dict]: Each element contains `node`, `similarity`,
                `embedding`, `type`, and `text` for a retrieved node.
        """
        # Compute cosine similarity with all embedded nodes
        node_names = list(self.embedded_nodes.keys())
        embeddings = np.array([d["embedding"] for d in self.embedded_nodes.values()])
        query_vector = np.array(query_vector).reshape(1, -1)

        similarities = cosine_similarity(query_vector, embeddings)[0]
        top_indices = similarities.argsort()[::-1][:top_k]

        results = []
        for i in top_indices:
            node_name = node_names[i]
            node_data = self.embedded_nodes[node_name]
            results.append(
                {
                    "node": node_name,
                    "similarity": float(similarities[i]),
                    "embedding": node_data.get("embedding"),
                    "type": node_data.get("type"),
                    "text": node_data.get("text"),
                }
            )
        return results

    def get_doc_from_vector_node(self, vector_node):
        """Return the document node and node data for a given vector node.

        The graph is assumed to connect vector nodes to chunk nodes and
        chunk nodes to document nodes; this returns the document neighbor
        (if found) and its node attributes.

        Args:
            vector_node: Graph node name of the vector node.

        Returns:
            tuple: (doc_node_name or None, node_attributes or None)
        """
        # Assuming vector_node is of format 'Vector:documentname_chunk_id'
        chunk_neighbors = list(self.G.neighbors(vector_node))
        # neighbor of chunk is document
        doc_node = [n for n in chunk_neighbors if "Doc" in n]
        node = None
        doc_found = None
        if len(doc_node) == 1:
            doc_found = doc_node[0]
            node = self.G.nodes[doc_found]
        return doc_found, node

    def hybrid_retriever(
        self, query_text, top_k=5, anchor_nodes=3, alpha=0.7, beta=0.3
    ):
        """Hybrid retriever combining semantic and relational scores.

        This method retrieves semantic neighbors, optionally computes
        relational similarity scores against a set of anchor nodes, and
        returns a final ranked list of nodes with hybrid scores.

        Args:
            query_text (str): Query string.
            top_k (int): Number of final results to return.
            anchor_nodes (int): Number of top semantic nodes to use as
                anchors for relational scoring.
            alpha (float): Weight for semantic similarity.
            beta (float): Weight for relational similarity.

        Returns:
            list[dict]: Each entry contains node id, hybrid_score, doc
                and chunk information.
        """
        sematic_results = self.retrieve_from_text(query_text, top_k=top_k)
        # rerank using BM25
        # sematic_results = self.retrieve_using_BM25(query_text, top_k=top_k)
        # sematic_results = self.rerank_using_cross_encoder(query_text, sematic_results)

        # get the top anchor nodes based on semantic similarity
        anchor_node_names = [res["node"] for res in sematic_results[: anchor_nodes + 1]]
        # collect relational similarity scores from the database
        relational_scores = {}
        final_scores = {}
        for sematic_node in range(len(sematic_results)):
            # get Doc reference of node
            doc_sematic_id, doc_sematic_find = self.get_doc_from_vector_node(
                sematic_results[sematic_node]["node"]
            )
            for anchor_node in range(len(anchor_node_names)):
                anchor_doc_id, anchor_doc = self.get_doc_from_vector_node(
                    anchor_node_names[anchor_node]
                )
                key_left = (doc_sematic_id, anchor_doc_id)
                key_right = (anchor_doc_id, doc_sematic_id)
                key = None
                if key_left in self.relational_similarity_db:
                    key = key_left
                elif key_right in self.relational_similarity_db:
                    key = key_right
                if key is not None and anchor_doc_id != doc_sematic_id:
                    relational_scores[key] = self.relational_similarity_db[key]
            max_relational_score = max(relational_scores.values(), default=0)
            hybrid_score = (
                alpha * float(sematic_results[sematic_node]["similarity"])
                + beta * max_relational_score
            )
            final_scores[sematic_results[sematic_node]["node"]] = hybrid_score

        # Sort final scores and return top results
        top_results = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)[
            :top_k
        ]
        final_results_with_doc_chunk = []
        for res in top_results:
            node = res[0]
            hybrid_score = res[1]
            doc = self.get_doc_from_vector_node(node)
            chunk_node = get_chuck_from_vector_node(self.G, node)
            if chunk_node:
                chunk = G.nodes[node].get("text", "")
            else:
                chunk = None
            final_results_with_doc_chunk.append(
                {
                    "node": node,
                    "hybrid_score": hybrid_score,
                    "doc_chunck": chunk_node,
                    "chunk": chunk,
                    "document": doc,
                }
            )

        return final_results_with_doc_chunk


def get_chuck_from_vector_node(graph, vector_node):
    """Return the chunk neighbor for a given vector node.

    Args:
        graph: Graph-like object.
        vector_node: Name of the vector node.

    Returns:
        The first neighboring chunk node name, or None if not found.
    """
    chunk_neighbors = list(graph.neighbors(vector_node))
    return chunk_neighbors[0] if chunk_neighbors else None


if __name__ == "__main__":
    main_path = r"graph_database_le_bench"
    # Example usage
    load_start = time.time()
    with open(f"{main_path}/knowledge_graph_full.pkl", "rb") as f:
        G = pickle.load(f)
    load_end = time.time()
    print(f"Loaded graph in {load_end - load_start:.2f} seconds.")
    print(f"Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    with open(f"{main_path}/relational_similarity_scores_full.pkl", "rb") as f:
        relational_similarity_db = pickle.load(f)
    print(f"Relational similarity DB has {len(relational_similarity_db)} entries.")
    with open(f"{main_path}/knowledge_graph_full.json", "r", encoding="utf-8") as f:
        relational_similarity_db_json = json.load(f)
    print(f"Embedded nodes JSON has {len(relational_similarity_db_json)} entries.")

    embedding_model = HuggingFaceEmbeddings(
        model_name=r"P:\11211476-ragss\embedding_snaps\Qwen3-Embedding-8B"
    )

    if "graph_retriever_full_bm.pkl" in os.listdir(main_path):
        with open(f"{main_path}/graph_retriever_full_bm.pkl", "rb") as f:
            retriever = pickle.load(f)
    else:
        retriever = GraphRetriever(
            G, embedding_model, relational_similarity_db, relational_similarity_db_json
        )
        # retriever.save_model(f"{main_path}/graph_retriever_full_bm.pkl")

    # open benchmark questions
    with open("src/ms5_ragss/benchmark_questions.json", "r", encoding="utf-8") as f:
        benchmark_questions = json.load(f)
    all_results = []

    for item in benchmark_questions:
        query = item["question"]
        print(f"Processing question: {query}")

        top_k = 20
        alphas = [0.7]

        question_results = {
            "question_id": item["id"],
            "question": query,
            "test_cases": [],
        }

        for alpha in alphas:
            beta = 1.0 - alpha
            # get retrieved chunks
            context = retriever.hybrid_retriever(
                query, top_k=top_k, anchor_nodes=3, alpha=alpha, beta=beta
            )
            context_text = ""
            for idx, ctx in enumerate(context):
                context_text += f"Context {idx + 1} (Score: {ctx['hybrid_score']:.4f}): {ctx['chunk']}\n"
            print(f"Running hybrid retriever with alpha={alpha}, beta={beta}")
            results = retriever.ask_chat_bot(query=query)

            test_case = {
                "alpha": alpha,
                "beta": beta,
                "results": results,
                "context": context,
            }
            question_results["test_cases"].append(test_case)

        all_results.append(question_results)

    # Save all results to a single JSON file
    import os

    os.makedirs("retrieval_results_le_bench", exist_ok=True)

    with open(
        "retrieval_results_le_bench/question_response.json", "w", encoding="utf-8"
    ) as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
