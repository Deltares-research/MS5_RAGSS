"""Utility script to benchmark and validate faster relational similarity calculations."""
import argparse
import json
import multiprocessing as mp
import pickle
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, Tuple
import shutil
from pathlib import Path
from typing import List, Optional


import networkx as nx
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from create_knowledge_graph import (  # type: ignore
    edge_weights as DEFAULT_EDGE_WEIGHTS,
    calculate_relational_similarity_parallel,
    create_knowledge_graph,
    load_json_files_to_dataframe,
    plot_dynamic_graph_html,
)

WeightedNeighborMap = Dict[str, Dict[str, float]]


def _make_weight_lookup(edge_weights: Dict[str, float]) -> defaultdict:
    lookup = defaultdict(lambda: 1.0)
    if edge_weights:
        lookup.update(edge_weights)
    return lookup


def build_neighbor_cache(
    G: nx.Graph,
    nodes: Iterable[str],
    edge_weights: Dict[str, float],
    depth: int = 1,
) -> WeightedNeighborMap:
    lookup = _make_weight_lookup(edge_weights)
    cache: WeightedNeighborMap = {}

    if depth == 1:
        adjacency = G.adj
        for node in nodes:
            neighbor_weights: Dict[str, float] = {}
            for neighbor, attr in adjacency[node].items():
                relation = attr.get("relation", "UNKNOWN")
                weight = lookup[relation]
                neighbor_weights[neighbor] = neighbor_weights.get(neighbor, 0.0) + weight
            cache[node] = neighbor_weights
    else:
        for node in nodes:
            neighbor_weights: Dict[str, float] = {}
            lengths = nx.single_source_shortest_path_length(G, node, cutoff=depth)
            lengths.pop(node, None)
            for neighbor in lengths:
                neighbor_weights[neighbor] = 1.0
            cache[node] = neighbor_weights

    return cache


def weighted_jaccard_from_cache(neighbors_a: Dict[str, float], neighbors_b: Dict[str, float]) -> float:
    if not neighbors_a or not neighbors_b:
        return 0.0

    intersection = 0.0
    union = 0.0
    all_neighbors = set(neighbors_a) | set(neighbors_b)

    for neighbor in all_neighbors:
        weight_a = neighbors_a.get(neighbor, 0.0)
        weight_b = neighbors_b.get(neighbor, 0.0)
        intersection += min(weight_a, weight_b)
        union += max(weight_a, weight_b)

    return intersection / union if union else 0.0


def calculate_relational_similarity_cached(
    G: nx.Graph,
    edge_weights: Dict[str, float],
    depth: int = 1,
    show_progress: bool = True,
) -> Tuple[Dict[Tuple[str, str], float], list]:
    doc_nodes = [n for n, data in G.nodes(data=True) if data.get("type") == "Document"]
    total_pairs = len(doc_nodes) * (len(doc_nodes) - 1) // 2

    if total_pairs == 0:
        return {}, []

    neighbor_cache = build_neighbor_cache(G, doc_nodes, edge_weights=edge_weights, depth=depth)
    iterator = combinations(doc_nodes, 2)
    if show_progress:
        iterator = tqdm(iterator, total=total_pairs, desc="Cached similarities")

    similarity_scores: Dict[Tuple[str, str], float] = {}
    rel_sim_cache = []

    for node_a, node_b in iterator:
        score = weighted_jaccard_from_cache(neighbor_cache[node_a], neighbor_cache[node_b])
        if score > 0:
            similarity_scores[(node_a, node_b)] = score
            rel_sim_cache.append({"node_a": node_a, "node_b": node_b, "similarity": score})

    return similarity_scores, rel_sim_cache


def scores_dict_to_list(scores: Dict[Tuple[str, str], float]) -> list:
    return [
        {"node_a": node_a, "node_b": node_b, "similarity": score}
        for (node_a, node_b), score in scores.items()
    ]


def compare_similarity_dicts(
    reference: Dict[Tuple[str, str], float],
    candidate: Dict[Tuple[str, str], float],
    tolerance: float = 1e-9,
) -> Tuple[int, int]:
    missing = 0
    mismatched = 0

    for key, ref_value in reference.items():
        cand_value = candidate.get(key)
        if cand_value is None:
            missing += 1
            continue
        if abs(ref_value - cand_value) > tolerance:
            mismatched += 1

    extra = len(set(candidate) - set(reference))
    return missing + extra, mismatched


def run_graph_database(metadata_dir, depth=1, sample=None, graph_path= None, no_progress=False, export="") -> None:
    df = load_json_files_to_dataframe(metadata_dir)
    if sample:
        df = df.head(sample)
    print(f"Loaded {len(df)} metadata records.")

    start_build = time.perf_counter()
    G = create_knowledge_graph(df)
    build_time = time.perf_counter() - start_build
    print(
        f"Graph build: {build_time:.2f}s | nodes={G.number_of_nodes()} edges={G.number_of_edges()}"
    )

    if graph_path:
        graph_path = Path(graph_path)
        graph_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = graph_path.suffix.lower()
        if suffix in {".pkl", ".pickle", ".gpickle"}:
            with graph_path.open("wb") as fh:
                pickle.dump(G, fh)
        elif suffix in {".graphml", ".xml"}:
            nx.write_graphml(G, graph_path)
        elif suffix in {".gexf"}:
            nx.write_gexf(G, graph_path)
        else:
            with graph_path.open("wb") as fh:
                pickle.dump(G, fh)
            print(f"Unknown graph extension '{suffix}' -> defaulted to pickle format.")
        print(f"Saved graph to {graph_path}")

    start_cached = time.perf_counter()
    cached_scores, cached_cache = calculate_relational_similarity_cached(
        G,
        edge_weights=DEFAULT_EDGE_WEIGHTS,
        depth=depth,
        show_progress=not no_progress,
    )
    cached_time = time.perf_counter() - start_cached
    print(
        f"Cached similarity: {cached_time:.2f}s | pairs={len(cached_scores)}"
    )


    if export:
        export_path = Path(export)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_payload = {
            "cached_scores": scores_dict_to_list(cached_scores),
            "cached_cache": cached_cache,
        }
        export_path.write_text(json.dumps(export_payload, indent=2))
        print(f"Exported raw results to {export_path}")
    plot_dynamic_graph_html(G, output_file="knowledge_graph_small.html")

def main() -> None:
    run_graph_database(
        metadata_dir="output_metadata_le",
        depth=3,
        sample=3,
        graph_path="graph_database_le\\benchmark_graph_test.pkl",
        no_progress=False,
        export="graph_database_le",
    )



def copy_files_by_name(
    source_names_dir: str,
    source_files_dir: str,
    destination_dir: str,
    extensions: Optional[List[str]] = None,
    verbose: bool = True
) -> List[Path]:
    """
    Get file names from one directory, find them in a second directory, and copy to a third.
    
    Args:
        source_names_dir: Directory to get the list of file names from
        source_files_dir: Directory to find and copy the actual files from
        destination_dir: Directory to copy the files to
        extensions: Optional list of file extensions to filter (e.g., ['.txt', '.json'])
        verbose: Whether to print progress information
    
    Returns:
        List of paths to successfully copied files
    """
    source_names_path = Path(source_names_dir)
    source_files_path = Path(source_files_dir)
    destination_path = Path(destination_dir)
    
    # Validate directories
    if not source_names_path.exists():
        raise FileNotFoundError(f"Source names directory does not exist: {source_names_dir}")
    if not source_files_path.exists():
        raise FileNotFoundError(f"Source files directory does not exist: {source_files_dir}")
    
    # Create destination directory if it doesn't exist
    destination_path.mkdir(parents=True, exist_ok=True)
    
    # Get file names from the first directory
    file_names = []
    for item in source_names_path.iterdir():
        if item.is_file():
            if extensions is None or item.suffix.lower() in extensions:
                file_names.append(item.name)
    
    if verbose:
        print(f"Found {len(file_names)} file names in {source_names_dir}")
    
    # Copy files from second directory to third directory
    copied_files = []
    not_found = []
    
    for file_name in file_names:
        source_file = source_files_path / file_name
        
        if source_file.exists() and source_file.is_file():
            destination_file = destination_path / file_name
            if destination_file.exists():
                continue
            shutil.copy2(source_file, destination_file)
            copied_files.append(destination_file)
            if verbose:
                print(f"Copied: {file_name}")
        else:
            not_found.append(file_name)
            if verbose:
                print(f"Not found in source: {file_name}")
    
    if verbose:
        print(f"\nSummary: {len(copied_files)} files copied, {len(not_found)} not found")
    
    return copied_files

if __name__ == "__main__":
    copy_files_by_name(
    source_names_dir="output_metadata",
    source_files_dir=r"P:\11211476-ragss\output_metadata_2",
    destination_dir="output_metadata_le",
    extensions=[".json"],
    verbose=True
    )
    main()
