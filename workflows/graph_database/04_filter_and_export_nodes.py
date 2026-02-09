import json
import pickle
from joblib import load
import os
import random
from typing import Dict, Any
import networkx as nx
import tqdm
from ms5_ragss.chat import ChatBot
from ollama import generate
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib

prompt_to_define_if_title_or_reference = """
You are an expert at detecting non-body content in scientific documents. Analyze the following text chunk and return True if it is any of the following:
A section or subsection title (e.g., numbered titles like "1. Introduction", "2. Methods")
Headings like "References", "Bibliography", "Introduction", "Methods", "Conclusion", etc.
A reference to another work (e.g., citation, bibliography entry)
Names of journals, conferences, or authors
Parts of the above (e.g., partial titles or reference snippets)
Empty chunks or chunks consisting only of whitespace
One or two words that are not part of the body text but could be a title or reference
Web pages, reference links, or email addresses (e.g., "www.elsevier.com/locate/quascirev")
Mentions of "ScienceDirect" or similar platforms
Copyright statements (e.g., "© 2024 by the authors. Licensee MDPI, Basel, Switzerland...")
Return False only if the chunk is normal body text that could appear as part of a section's content.
Respond only with True or False. No explanation
Chunk: {chunk_text}
"""

# Common patterns to filter before LLM call
TITLE_PATTERNS = [
    r'^\d+\.\s+\w+',  # "1. Introduction"
    r'^(References|Bibliography|Introduction|Methods|Conclusion|Abstract|Results|Discussion)',
    r'^(https?://|www\.|ftp://)',  # URLs
    r'^©.*?(MDPI|Elsevier|Springer)',  # Copyright
    r'^\[?\d+\]?$',  # Just citations like [1]
    r'^ScienceDirect',
]

class ChunkValidator:
    def __init__(self, cache_file: str = "chunk_validation_cache.json"):
        self.cache_file = cache_file
        self.cache = self._load_cache()
        self.cache_hits = 0
        self.cache_misses = 0
        self.llm_calls = 0
    
    def _load_cache(self) -> Dict[str, bool]:
        """Load validation cache from file"""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r") as f:
                    return json.load(f)
            except Exception as e:
                print(f"Warning: Could not load cache: {e}")
                return {}
        return {}
    
    def _save_cache(self):
        """Save validation cache to file"""
        try:
            with open(self.cache_file, "w") as f:
                json.dump(self.cache, f)
        except Exception as e:
            print(f"Warning: Could not save cache: {e}")
    
    def _get_text_hash(self, text: str) -> str:
        """Get hash of text for caching"""
        return hashlib.md5(text.encode()).hexdigest()
    
    def is_valid_chunk(self, text: str, use_llm: bool = True, use_cache: bool = True) -> bool:
        stripped = text.strip()
        
        # Quick filters before anything else
        if not stripped or len(stripped) < 10:
            return False
        
        # Check regex patterns first (fast)
        for pattern in TITLE_PATTERNS:
            if re.match(pattern, stripped, re.IGNORECASE):
                return False
        
        # Check cache
        if use_cache:
            text_hash = self._get_text_hash(stripped)
            if text_hash in self.cache:
                self.cache_hits += 1
                return self.cache[text_hash]
        else:
            text_hash = None
        
        # Use LLM if enabled
        if use_llm:
            try:
                self.llm_calls += 1
                result = generate(
                    "llama3.2:1b",
                    prompt_to_define_if_title_or_reference.format(chunk_text=stripped)
                )
                if isinstance(result.response, str):
                    response_text = result.response.split("\n")[-1].lower().strip()
                    is_valid = response_text != "true"
                else:
                    is_valid = True
            except Exception as e:
                print(f"LLM error: {e}, defaulting to True")
                is_valid = True
            
            # Cache the result
            if use_cache and text_hash:
                self.cache[text_hash] = is_valid
                self.cache_misses += 1
            
            return is_valid
        
        return True
    
    def print_stats(self):
        """Print cache statistics"""
        print(f"\n=== Validation Stats ===")
        print(f"Cache hits: {self.cache_hits}")
        print(f"Cache misses (LLM calls): {self.cache_misses}")
        print(f"LLM calls: {self.llm_calls}")
        print(f"Total cached items: {len(self.cache)}")
        if self.cache_hits + self.cache_misses > 0:
            hit_rate = self.cache_hits / (self.cache_hits + self.cache_misses) * 100
            print(f"Cache hit rate: {hit_rate:.1f}%")
        print("========================\n")

def process_node_batch(nodes_list, validator: ChunkValidator, llm_sample_rate: float = 1.0, use_cache: bool = True):
    """Process a batch of nodes with optional LLM sampling"""
    results = {}
    for node_id, node_data in nodes_list:
        if node_data.get("type", "") == "Chunk" and node_data.get("name", "") == "text":
            # Decide whether to use LLM based on sample rate
            use_llm = random.random() < llm_sample_rate
            is_valid = validator.is_valid_chunk(
                node_data.get("text", ""), 
                use_llm=use_llm,
                use_cache=use_cache
            )
            
            if is_valid:
                node_record = {}
                for k, v in node_data.items():
                    if k == "embedding":
                        try:
                            node_record[k] = list(v)
                        except Exception:
                            node_record[k] = v
                    else:
                        node_record[k] = v
                results[node_id] = node_record
    return results

def extract_embedded_nodes(
    G: nx.Graph, 
    chat_bot: ChatBot, 
    batch_size: int = 32, 
    num_workers: int = 2,
    sample_print: float = 0.01,
    llm_sample_rate: float = 1.0,
    use_cache: bool = True
) -> Dict[str, Dict[str, Any]]:
    """
    Extract embedded nodes with batching, caching, and optional LLM sampling.
    
    Args:
        G: NetworkX graph
        chat_bot: ChatBot instance (for compatibility)
        batch_size: Number of nodes to process per batch
        num_workers: Number of parallel workers (0 to disable)
        sample_print: Fraction of results to print for debugging
        llm_sample_rate: Fraction of chunks to run through LLM (0.0-1.0)
                        Lower values = faster but less accurate
                        Combine with caching for best results
        use_cache: Whether to cache LLM validation results
    """
    validator = ChunkValidator()
    embedded_nodes: Dict[str, Dict[str, Any]] = {}
    nodes_list = list(G.nodes.items())
    
    # Print stats
    text_chunks = sum(1 for _, d in nodes_list if d.get("type") == "Chunk" and d.get("name") == "text")
    print(f"Processing {text_chunks} text chunks from {len(nodes_list)} total nodes")
    print(f"LLM sample rate: {llm_sample_rate*100:.0f}%")
    print(f"Cache enabled: {use_cache}")
    
    if num_workers > 0:
        # Parallel processing with batches
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = []
            for i in range(0, len(nodes_list), batch_size):
                batch = nodes_list[i:i + batch_size]
                futures.append(
                    executor.submit(
                        process_node_batch, 
                        batch, 
                        validator,
                        llm_sample_rate,
                        use_cache
                    )
                )
            
            for future in tqdm.tqdm(as_completed(futures), total=len(futures), desc="Processing batches"):
                batch_results = future.result()
                embedded_nodes.update(batch_results)
    else:
        # Sequential processing with batches
        for i in tqdm.tqdm(range(0, len(nodes_list), batch_size), desc="Processing batches"):
            batch = nodes_list[i:i + batch_size]
            batch_results = process_node_batch(batch, validator, llm_sample_rate, use_cache)
            embedded_nodes.update(batch_results)
    
    # Save cache
    validator._save_cache()
    validator.print_stats()
    
    # Sample print results
    if sample_print > 0 and embedded_nodes:
        sample_keys = random.sample(list(embedded_nodes.keys()), 
                                   max(1, int(len(embedded_nodes) * sample_print)))
        for key in sample_keys:
            node_data = embedded_nodes[key]
            print(f"Node: {key}\nText: {node_data.get('text', '')[:100]}...\nValid: True\n")
    
    return embedded_nodes

def main():
    graph_file = r"graph_database_le_bench/knowledge_graph_full.pkl"
    output_file = r"graph_database_le_bench/knowledge_graph_full.json"
    
    if not os.path.isfile(graph_file):
        raise FileNotFoundError(f"Graph file not found: {graph_file}")
    
    print("Loading graph...")
    G = load(graph_file)
    
    if not isinstance(G, nx.Graph):
        raise TypeError("Loaded object is not a NetworkX Graph")
    
    print(f"Graph loaded: {len(G.nodes)} nodes, {len(G.edges)} edges")
    
    chat_bot = ChatBot(base_url="http://localhost:11434", llm_model_name="llama3.1:1b")
    
    # Extract with caching and sampling
    # Use llm_sample_rate < 1.0 to skip LLM on some chunks (must pass regex + cache first)
    embedded_nodes = extract_embedded_nodes(
        G, 
        chat_bot, 
        batch_size=128, 
        num_workers=20,
        llm_sample_rate=1.0,  # 1.0 = check all, 0.5 = check 50%, etc.
        use_cache=True
    )
    
    print(f"Saving {len(embedded_nodes)} embedded nodes to {output_file}")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(embedded_nodes, f, ensure_ascii=False, indent=2)
    
    print(f"Done! Saved to {output_file}")

if __name__ == "__main__":
    main()