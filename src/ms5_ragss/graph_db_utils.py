import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from langchain_community.embeddings import HuggingFaceEmbeddings
import re
from langchain.schema import HumanMessage
import json
import tqdm
import time
import os
from sentence_transformers import CrossEncoder

from ms5_ragss.chat import ChatBot
from ms5_ragss.BM25_reranker import BM25



CITATION_LIKE = [
    r'^\[\d+\]\s',                # [1] Reference entry
    r'^\d+\.\s+[A-Z][a-z]+',      # 1. Author Name
    r'.+\(\d{4}\)\.?$',           # (2020).
    r'https?:\/\/\S+',            # URLs
    r'DOI:\s*\S+',                # DOI entries
    r'([A-Z][a-z]+,\s*[A-Z]\.?)+(?:\s*(and|&)\s*[A-Z][a-z]+,\s*[A-Z]\.?)?', # Author list with initials: "Lastname, A.B., Lastname, C.D."
    r'\b(19|20)\d{2}[.:]?\b', # Year forms: 1999., 2020: , 1987
    r'\b\d{1,4},\s*\d{1,5}(-\d{1,5})?\b', # Journal volume + pages: "22, 1579-87"
    r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+){2,}', # Title-case sequences typical in references
    r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,}\b', # Quaternary, Geoscience, Science Reviews, etc. (capitalized academic words)
]

BOILERPLATE = [
    r'^page\s*\d+',
    r'© \d{4}',
    r'^(chapter|section)\s*\d+'
]


class GraphRetriever:
    def __init__(self, G, embedding_model, relational_similarity_db, relational_similarity_db_json, min_chunk_length=50, min_chunk_words=5, cross_encoder_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.G = G
        # Collect all nodes with embeddings
        self.min_chunk_length = min_chunk_length
        self.min_chunk_words = min_chunk_words
        self.chat_bot = ChatBot()
        self.embedded_nodes = {}
        # Pre-filter nodes by type first (much faster)
        chunk_nodes = [(n, d) for n, d in G.nodes(data=True) 
                       if relational_similarity_db_json.get(n, {}).get("name") == "text"]

        seen_texts = set()  # Use set for O(1) duplicate checking instead of list iteration

        for n, d in tqdm.tqdm(chunk_nodes, desc="Collecting embedded nodes"):
            text = d.get("text", "")

            # Check duplicate with set (much faster than iterating embedded_nodes)
            if text in seen_texts or not self.filter_chunk(text):
                continue
            
            seen_texts.add(text)
            self.embedded_nodes[n] = d

            # Get embedding directly from graph without list comprehension
            for neighbor in G.neighbors(n):
                if "Vector" in neighbor:
                    self.embedded_nodes[n]["embedding"] = G.nodes[neighbor].get("embedding", [])
                    break  # Stop after first Vector node found
        self.embedded_node_ids = list(self.embedded_nodes.keys())
        self.embedded_node_embeddings = np.array([d["embedding"] for d in self.embedded_nodes.values()])
        self.embedding_model = embedding_model
        self.relational_similarity_db = relational_similarity_db
        self.cross_encoder = CrossEncoder(cross_encoder_model_name)
    
    def default_rag_prompt(self):
        return "Use the following context to answer the question below."""

    def save_model(self, path):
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
        response = self.chat_bot.chat([HumanMessage(content=prompt)])
        return response.content
    
    def retrieve_using_BM25(self, query, top_k=5):
        node_names = list(self.embedded_nodes.keys())
        corpus = np.array([d["text"] for d in self.embedded_nodes.values()])
        # initialize BM25
        bm25 = BM25(corpus=corpus)
        query_tokens = bm25.tokenize(query)
        ranked_indices = bm25.rank(query_tokens) 
        top_indices = [i[0] for i in ranked_indices[:top_k]]

        results = []
        for counteri, i in enumerate(top_indices):
            node_name = node_names[i]
            node_data = self.embedded_nodes[node_name]
            results.append({
                "node": node_name,
                "similarity": float(ranked_indices[counteri][1]),
                "embedding": node_data.get("embedding"),
                "type": node_data.get("type"),
                "text": node_data.get("text"),
            })
        return results
    
    def rerank_using_cross_encoder(self, query, retrieved_chunks):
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
        # retrieve the contecxt from retriever
        context = self.hybrid_retriever(query, top_k=5, anchor_nodes=3, alpha=0.7, beta=0.3)
        prompt = "/nothink" + self.default_rag_prompt() 
        prompt += f"\nQuestion: {query}\n\n"
        prompt += "Context:\n"
        for idx, ctx in enumerate(context):
            prompt += f"Context {idx+1} (Score: {ctx['hybrid_score']:.4f}): {ctx['chunk']}\n"
        
        kwargs = {"temperature": 0.2, "max_tokens": 80000}
        response = self.chat_bot.llm._generate([HumanMessage(content=prompt)], **kwargs)
        return response.generations[0].text

    def check_if_chunk_is_duplicate(self, chunck):
        is_duplicate = [d for d in self.embedded_nodes.values() if d.get("text") == chunck["text"]]
        if any(is_duplicate):
            return True
        return False

    def is_reference_line(self, line):
        return any(re.search(p, line) for p in CITATION_LIKE)

    def filter_chunk(self, chunk):
        text = chunk.strip()
    
        # 1. Remove extremely short content
        if len(text.split()) < 5:
            return False
    
        # 2. Remove reference-like lines
        lines = text.split('\n')
        ref_like_lines = sum(self.is_reference_line(l) for l in lines)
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
        words = chunk.split()
        if len(words) < min_words:
            return True  # too short to be meaningful

        num_upper = sum(1 for w in words if w.isupper())
        ratio_upper = num_upper / max(1, len(words))

        # Many uppercase words → likely a label or title
        if ratio_upper >= uppercase_ratio:
            return True

        # Few alphabetic words → mostly numbers/abbreviations
        num_alpha = sum(1 for w in words if re.search(r'[a-zA-Z]', w))
        if num_alpha / len(words) < 0.5:
            return True

        return False


    def retrieve_from_text(self, query_text, top_k=5):
        # Generate embedding for the query text
        query_vector = self.embedding_model.embed_query(query_text)
        return self.retrieve_from_vector(query_vector, top_k=top_k)

    def retrieve_from_vector(self, query_vector, top_k=5):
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
            results.append({
                "node": node_name,
                "similarity": float(similarities[i]),
                "embedding": node_data.get("embedding"),
                "type": node_data.get("type"),
                "text": node_data.get("text"),
            })
        return results
    
    def get_doc_from_vector_node(self, vector_node):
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

    def hybrid_retriever(self, query_text, top_k=5, anchor_nodes=3, alpha=0.7, beta=0.3):
        sematic_results = self.retrieve_from_text(query_text, top_k=top_k)
        # rerank using BM25
        #sematic_results = self.retrieve_using_BM25(query_text, top_k=top_k)
        #sematic_results = self.rerank_using_cross_encoder(query_text, sematic_results)

        # get the top anchor nodes based on semantic similarity
        anchor_node_names = [res["node"] for res in sematic_results[:anchor_nodes + 1]]
        # collect relational similarity scores from the database
        relational_scores = {}
        final_scores = {}
        for sematic_node in range(len(sematic_results)):
            # get Doc reference of node
            doc_sematic_id, doc_sematic_find = self.get_doc_from_vector_node(sematic_results[sematic_node]["node"])
            for anchor_node in range(len(anchor_node_names)):
                anchor_doc_id, anchor_doc = self.get_doc_from_vector_node(anchor_node_names[anchor_node])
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
            hybrid_score = alpha * float(sematic_results[sematic_node]["similarity"]) + beta * max_relational_score
            final_scores[sematic_results[sematic_node]["node"]] = hybrid_score

        # Sort final scores and return top results
        top_results = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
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
            final_results_with_doc_chunk.append({"node": node, "hybrid_score": hybrid_score, "doc_chunck": chunk_node, "chunk": chunk, "document": doc})

        return final_results_with_doc_chunk

def get_chuck_from_vector_node(G, vector_node):
    chunk_neighbors = list(G.neighbors(vector_node))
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

    embedding_model = HuggingFaceEmbeddings(model_name=r"P:\11211476-ragss\embedding_snaps\Qwen3-Embedding-8B")

    if 'graph_retriever_full_bm.pkl' in os.listdir(main_path):
        with open(f"{main_path}/graph_retriever_full_bm.pkl", "rb") as f:
            retriever = pickle.load(f)
    else:
        retriever = GraphRetriever(G, embedding_model, relational_similarity_db, relational_similarity_db_json)
        #retriever.save_model(f"{main_path}/graph_retriever_full_bm.pkl")
    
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
            "test_cases": []
        }
        
        for alpha in alphas:
            beta = 1.0 - alpha
            # get retrieved chunks
            context = retriever.hybrid_retriever(query, top_k=top_k, anchor_nodes=3, alpha=alpha, beta=beta)
            context_text = ""
            for idx, ctx in enumerate(context):
                context_text += f"Context {idx+1} (Score: {ctx['hybrid_score']:.4f}): {ctx['chunk']}\n"
            print(f"Running hybrid retriever with alpha={alpha}, beta={beta}")
            results = retriever.ask_chat_bot(query=query)
            
            test_case = {
                "alpha": alpha,
                "beta": beta,
                "results": results,
                "context": context
            }
            question_results["test_cases"].append(test_case)
        
        all_results.append(question_results)
    
    # Save all results to a single JSON file
    import os
    os.makedirs("retrieval_results_le_bench", exist_ok=True)
    
    with open("retrieval_results_le_bench/question_response.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)