import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import pathlib
import json
from pyvis.network import Network
import pickle
from collections import defaultdict
from itertools import combinations
from tqdm import tqdm
import multiprocessing as mp
from functools import partial

from plotting_tools import (
    plot_similarity_distribution,
    plot_top_similarity_pairs,
    plot_pair_neighbor_overlap,
)

edge_weights = {
    "AUTHORED": 2.0,
    "HAS_KEYWORD": 1.5,
    "HAS_TYPE": 1.0,
    "LOCATED_IN": 1.5,
    "SURVEY_OF_TYPE": 1.0,
    "CONTAINS_CHUNK": 0.5,
    "ON_PAGE": 0.2,
}

def relational_similarity_optimized(G, node_a, node_b, edge_weights=None, depth=1):
    """Optimized version of relational similarity calculation."""
    if node_a not in G or node_b not in G:
        return 0.0

    edge_weights = edge_weights or defaultdict(lambda: 1.0)

    # Pre-compute neighbor sets with weights
    def get_weighted_neighbors(node):
        neighbors = {}
        if depth == 1:
            # Direct neighbors only - much faster
            for neighbor in G.neighbors(node):
                edge_data = G.edges[node, neighbor]
                relation = edge_data.get('relation', 'UNKNOWN')
                weight = edge_weights[relation]
                neighbors[neighbor] = neighbors.get(neighbor, 0) + weight
        else:
            # Multi-hop neighbors
            subgraph = nx.single_source_shortest_path_length(G, node, cutoff=depth)
            subgraph.pop(node, None)
            for neighbor in subgraph:
                # Simplified weight calculation for multi-hop
                neighbors[neighbor] = 1.0
        return neighbors

    neighbors_a = get_weighted_neighbors(node_a)
    neighbors_b = get_weighted_neighbors(node_b)

    if not neighbors_a or not neighbors_b:
        return 0.0

    # Calculate intersection and union weights
    all_neighbors = set(neighbors_a.keys()) | set(neighbors_b.keys())
    w_intersection = sum(min(neighbors_a.get(n, 0), neighbors_b.get(n, 0)) for n in all_neighbors)
    w_union = sum(max(neighbors_a.get(n, 0), neighbors_b.get(n, 0)) for n in all_neighbors)

    return w_intersection / w_union if w_union else 0.0

def calculate_relational_similarity_for_graph(G, edge_weights=None, depth=1):
    similarity_scores = {}
    rel_sim_cache = []
    
    doc_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "Document"]
    total_pairs = len(doc_nodes) * (len(doc_nodes) - 1) // 2
    
    for a, b in tqdm(combinations(doc_nodes, 2), total=total_pairs, desc="Calculating similarities"):
        score = relational_similarity_optimized(G, a, b, edge_weights=edge_weights, depth=depth)
        if score > 0:
            similarity_scores[(a, b)] = score
            rel_sim_cache.append({
                "node_a": a,
                "node_b": b,
                "similarity": score
            })
    
    return similarity_scores, rel_sim_cache


def load_json_files_to_dataframe(directory="output_metadata"):
    data = []
    json_dir = pathlib.Path(directory)
    # tqdm to show progress
    for json_file in tqdm(json_dir.glob("*.json"), desc="Loading JSON files"):
        with open(json_file, "r", encoding="utf-8") as f:
            record = json.load(f)
            data.append(record)
    df = pd.DataFrame(data)
    return df

def create_knowledge_graph(df):
    G = nx.Graph()
    
    # Collect all nodes and edges first
    nodes_to_add = []
    edges_to_add = []
    
    for idx, row in tqdm(df.iterrows(), total=df.shape[0], desc="Processing documents"):
        doc_node = f'Doc:{row["document_name"]}'
        nodes_to_add.append((doc_node, {"type": "Document", "title": row["title"], "year": row["publication_year"]}))

        # Authors
        for author in row["authors"]:
            author_node = f'Author:{author}'
            nodes_to_add.append((author_node, {"type": "Author", "name": author}))
            edges_to_add.append((author_node, doc_node, {"relation": "AUTHORED"}))

        # Keywords
        for kw in row["keywords"]:
            kw_node = f'Keyword:{kw}'
            nodes_to_add.append((kw_node, {"type": "Keyword", "name": kw}))
            edges_to_add.append((doc_node, kw_node, {"relation": "HAS_KEYWORD"}))

        # Publication Type
        pub_type_node = f'PublicationType:{row["publication_type"]}'
        nodes_to_add.append((pub_type_node, {"type": "PublicationType", "name": row["publication_type"]}))
        edges_to_add.append((doc_node, pub_type_node, {"relation": "HAS_TYPE"}))

        # Geographical Locations
        if row["geographical_location"] == 'metadata.geographical_location':
            loc_node = f'Location:Unknown'
            nodes_to_add.append((loc_node, {"type": "Location", "name": "Unknown"}))
            edges_to_add.append((doc_node, loc_node, {"relation": "LOCATED_IN"}))
        else:
            try:
                geo_data = row["geographical_location"]
                cities = geo_data.get('cities', [])
                countries = geo_data.get('countries', [])
                for loc in cities + countries:
                    loc_node = f'Location:{loc}'
                    nodes_to_add.append((loc_node, {"type": "Location", "name": loc}))
                    edges_to_add.append((doc_node, loc_node, {"relation": "LOCATED_IN"}))
            except:
                pass

        # Survey Type
        survey_node = f'SurveyType:{row["survey_type"]}'
        nodes_to_add.append((survey_node, {"type": "SurveyType", "name": row["survey_type"]}))
        edges_to_add.append((doc_node, survey_node, {"relation": "SURVEY_OF_TYPE"}))

        # Chunks and pages
        for id_c, (chunk, page, vector) in enumerate(zip(row["type_of_chunk"], row["page_no"], row['vector'])):
            chunk_node = f'Chunk:{row["document_name"]}_{chunk}_{id_c}'
            page_node = f'Page:{row["document_name"]}_{page}'
            vector_node = f'Vector:{row["document_name"]}_{chunk}_{id_c}'
            
            chunk_text = row["text"][id_c] if id_c < len(row["text"]) else ""
            
            nodes_to_add.extend([
                (chunk_node, {"type": "Chunk", "name": chunk, "text": chunk_text}),
                (page_node, {"type": "Page", "number": page}),
                (vector_node, {"type": "Vector", "embedding": vector})
            ])
            
            edges_to_add.extend([
                (doc_node, chunk_node, {"relation": "CONTAINS_CHUNK"}),
                (chunk_node, page_node, {"relation": "ON_PAGE"}),
                (chunk_node, vector_node, {"relation": "HAS_EMBEDDING"})
            ])
    
    # Add all nodes and edges at once
    G.add_nodes_from(nodes_to_add)
    G.add_edges_from(edges_to_add)
    
    return G

def plot_dynamic_graph_html(G, output_file="knowledge_graph.html"):
    net = Network(notebook=False, height="750px", width="100%", bgcolor="#222222", font_color="white")
    net.from_nx(G)
    net.save_graph(output_file)  # Use save_graph instead of show


def add_relational_Scores_to_graph(G, similarity_scores):
    for (a, b), score in similarity_scores.items():
        G.add_edge(a, b, relation="RELATIONAL_SIMILARITY", weight=score)
    return G


def calculate_similarity_chunk(node_pairs, G, edge_weights, depth):
    """Calculate similarities for a chunk of node pairs."""
    results = []
    for a, b in node_pairs:
        score = relational_similarity_optimized(G, a, b, edge_weights=edge_weights, depth=depth)
        if score > 0:
            results.append({"node_a": a, "node_b": b, "similarity": score})
    return results

def calculate_relational_similarity_parallel(G, edge_weights=None, depth=1, n_processes=None):
    """Parallel version of similarity calculation."""
    doc_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "Document"]
    all_pairs = list(combinations(doc_nodes, 2))
    
    if n_processes is None:
        n_processes = mp.cpu_count() - 1
    
    # Split pairs into chunks for parallel processing
    chunk_size = max(1, len(all_pairs) // n_processes)
    pair_chunks = [all_pairs[i:i + chunk_size] for i in range(0, len(all_pairs), chunk_size)]
    
    # Create partial function with fixed parameters
    calc_func = partial(calculate_similarity_chunk, G=G, edge_weights=edge_weights, depth=depth)
    
    with mp.Pool(n_processes) as pool:
        chunk_results = pool.map(calc_func, pair_chunks)
    
    # Combine results
    rel_sim_cache = []
    similarity_scores = {}
    
    for chunk_result in chunk_results:
        for result in chunk_result:
            rel_sim_cache.append(result)
            similarity_scores[(result["node_a"], result["node_b"])] = result["similarity"]
    
    return similarity_scores, rel_sim_cache

if __name__ == "__main__":
    # create database directory if it doesn't exist
    pathlib.Path("graph_database").mkdir(parents=True, exist_ok=True)
    df = load_json_files_to_dataframe("output_metadata")
    # use just first 10 records for testing
    #df = df.head(10)
    print(f"Loaded {len(df)} records from JSON files.")
    G = create_knowledge_graph(df)
    # save the graph to a pickle file
    with open("graph_database/knowledge_graph_full.pkl", "wb") as f:
        pickle.dump(G, f)
    similarity_scores, rel_sim_cache = calculate_relational_similarity_parallel(G, edge_weights=edge_weights, depth=2)
    plot_similarity_distribution(similarity_scores)
    plot_top_similarity_pairs(similarity_scores)
    # Example pair overlap (choose highest pair if exists)
    if similarity_scores:
        (pa, pb), _ = max(similarity_scores.items(), key=lambda x: x[1])
        plot_pair_neighbor_overlap(G, pa, pb, edge_weights, depth=1)
    
    with open("graph_database/relational_similarity_cache_full.pkl", "wb") as f:
        pickle.dump(rel_sim_cache, f)
    with open("graph_database/relational_similarity_scores_full.pkl", "wb") as f:
        pickle.dump(similarity_scores, f)
    #G = add_relational_Scores_to_graph(G, similarity_scores)
    print(f"Created knowledge graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    plot_dynamic_graph_html(G, output_file="graph_database/knowledge_graph_full.html")
    print("Knowledge graph saved to graph_database/knowledge_graph_full.html")