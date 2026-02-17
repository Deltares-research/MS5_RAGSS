import json
import pathlib
import pickle
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# Edge weights
edge_weights = {
    "HAS_AUTHOR": 2.0,
    "HAS_KEYWORD": 1.5,
    "HAS_TYPE": 1.0,
    "LOCATED_IN": 1.5,
    "SURVEY_OF_TYPE": 1.0,
    "CONTAINS_CHUNK": 0.0,
    "ON_PAGE": 0.0,
}


def compute_document_similarity(graph, method="relational", verbose=True):
    """
    Compute similarity between documents in a knowledge graph with optional tracking.

    Parameters:
    - graph: nx.MultiDiGraph containing documents, chunks, vectors, etc.
    - method: "relational" for weighted neighbor-based Jaccard similarity,
              "embedding" for cosine similarity of averaged chunk vectors
    - verbose: whether to show progress bars and info

    Returns:
    - similarities: dict with keys (doc1, doc2) and similarity value
    """
    # Select only document nodes
    doc_nodes = [n for n, attr in graph.nodes(data=True) if attr.get("type") == "Document"]
    similarities = {}
    num_docs = len(doc_nodes)

    if verbose:
        print(f"Computing '{method}' similarity for {num_docs} documents...")

    if method == "relational":
        # Precompute weighted neighbors for all documents
        doc_neighbors = {}
        for doc in tqdm(
            doc_nodes, desc="Processing document neighbors", disable=not verbose
        ):
            weighted_neighbors = {}
            for succ in graph.successors(doc):
                for key, attr in graph.get_edge_data(
                    doc, succ
                ).items():  # MultiDiGraph edges
                    relation = attr.get("relation")
                    weight = edge_weights.get(relation, 1.0)
                    weighted_neighbors[succ] = weighted_neighbors.get(succ, 0) + weight
            doc_neighbors[doc] = weighted_neighbors

        # Compute weighted Jaccard similarity
        doc_pairs = list(combinations(doc_nodes, 2))
        for d1, d2 in tqdm(
            doc_pairs, desc="Computing relational similarity", disable=not verbose
        ):
            neighbors1 = doc_neighbors[d1]
            neighbors2 = doc_neighbors[d2]

            # Intersection weight
            intersection_nodes = set(neighbors1) & set(neighbors2)
            intersection = sum(
                min(neighbors1[n], neighbors2[n]) for n in intersection_nodes
            )

            # Union weight
            all_nodes = set(neighbors1) | set(neighbors2)
            union = sum(
                max(neighbors1.get(n, 0), neighbors2.get(n, 0)) for n in all_nodes
            )

            similarities[(d1, d2)] = intersection / union if union else 0

    elif method == "embedding":
        # Aggregate chunk embeddings per document
        doc_vectors = {}
        for doc in tqdm(
            doc_nodes, desc="Aggregating document embeddings", disable=not verbose
        ):
            chunks = [
                succ for succ in graph.successors(doc) if graph.nodes[succ]["type"] == "Chunk"
            ]
            vectors = []
            for chunk in chunks:
                for vec_node in graph.successors(chunk):
                    if graph.nodes[vec_node]["type"] == "Vector":
                        vectors.append(graph.nodes[vec_node]["embedding"])
            if vectors:
                doc_vectors[doc] = np.mean(vectors, axis=0)
            else:
                doc_vectors[doc] = np.zeros(300)  # default vector size

        # Compute cosine similarity matrix
        nodes = list(doc_vectors.keys())
        embeddings = np.stack([doc_vectors[n] for n in nodes])
        sim_matrix = cosine_similarity(embeddings)

        # Fill the dictionary (upper triangle only)
        for i, d1 in enumerate(nodes):
            for j, d2 in enumerate(nodes):
                if i < j:
                    similarities[(d1, d2)] = sim_matrix[i, j]

        if verbose:
            print("Embedding similarity computed.")

    else:
        raise ValueError("Method must be either 'relational' or 'embedding'")

    if verbose:
        print(f"Similarity computation finished. Total pairs: {len(similarities)}")

    return similarities


def load_metadata_to_dataframe(directory="output_metadata", use_optimized=True):
    """
    Load metadata from either optimized formats (Feather/Parquet) or individual JSON files.

    Args:
        directory: Directory containing metadata files
        use_optimized: If True, try to load from feather/parquet first (much faster)

    Returns:
        DataFrame with all metadata
    """
    # Try optimized formats first (10-100x faster)
    if use_optimized:
        feather_path = pathlib.Path(f"{directory}.feather")
        parquet_path = pathlib.Path(f"{directory}.parquet")

        if feather_path.exists():
            print(f"Loading from optimized Feather file: {feather_path}")
            import time

            start = time.time()
            df = pd.read_feather(feather_path)
            print(f"Loaded {len(df)} records in {time.time() - start:.2f}s")
            return df
        elif parquet_path.exists():
            print(f"Loading from optimized Parquet file: {parquet_path}")
            import time

            start = time.time()
            df = pd.read_parquet(parquet_path)
            print(f"Loaded {len(df)} records in {time.time() - start:.2f}s")
            return df
        else:
            print(
                "Note: No optimized file found. Run 02b_optional_convert_to_feather.py for faster loading."
            )

    # Fallback to loading individual JSON files
    print(f"Loading from individual JSON files in {directory}/")
    return load_json_files_to_dataframe(directory)


def load_json_files_to_dataframe(directory="output_metadata"):
    """Load metadata from individual JSON files (slower but works without preprocessing)"""
    data = []
    json_dir = pathlib.Path(directory)

    for json_file in tqdm(json_dir.glob("*.json"), desc="Loading JSON files"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                # Try normal load first
                record = json.load(f)
                data.append(record)
        except MemoryError:
            # Fall back to streaming for large files
            print(f"File too large, skipping: {json_file.name}")
            continue

    df = pd.DataFrame(data)
    return df


def create_knowledge_graph(df):
    graph = nx.MultiDiGraph()

    # Registries to avoid duplicates
    node_registry = {}
    edge_registry = set()

    def add_node(node_id, attrs):
        """Add a node only if it doesn’t exist"""
        if node_id not in node_registry:
            node_registry[node_id] = attrs
            graph.add_node(node_id, **attrs)

    def add_edge(src, dst, relation):
        """Add an edge only if it doesn’t exist"""
        key = (src, dst, relation)
        if key not in edge_registry:
            graph.add_edge(src, dst, relation=relation)
            edge_registry.add(key)

    for idx, row in tqdm(df.iterrows(), total=df.shape[0], desc="Processing documents"):
        doc_node = f"Doc:{row['document_name']}"
        add_node(
            doc_node,
            {
                "type": "Document",
                "title": row["title"],
                "year": row["publication_year"],
            },
        )

        # Authors
        for author in row["authors"]:
            author_id = f"Author:{author.strip().lower()}"
            add_node(author_id, {"type": "Author", "name": author})
            add_edge(doc_node, author_id, "HAS_AUTHOR")

        # Keywords
        for kw in row["keywords"]:
            kw_id = f"Keyword:{kw.strip().lower()}"
            add_node(kw_id, {"type": "Keyword", "name": kw})
            add_edge(doc_node, kw_id, "HAS_KEYWORD")

        # Publication Type
        publication_type = row.get("publication_type", "Unknown")
        if publication_type is None:
            publication_type = "Unknown"
        pub_type_id = f"PublicationType:{publication_type.strip().lower()}"
        add_node(pub_type_id, {"type": "PublicationType", "name": publication_type})
        add_edge(doc_node, pub_type_id, "HAS_TYPE")

        # Geographical Locations
        geo_data = row.get("geographical_location", {})
        locations = []
        if geo_data == "metadata.geographical_location" or not geo_data:
            locations = ["Unknown"]
        else:
            cities = (
                geo_data.get("cities") if geo_data.get("cities") is not None else []
            )
            countries = (
                geo_data.get("countries")
                if geo_data.get("countries") is not None
                else []
            )
            locations = [*cities, *countries]
        for loc in locations:
            loc_id = f"Location:{loc.strip().lower()}"
            add_node(loc_id, {"type": "Location", "name": loc})
            add_edge(doc_node, loc_id, "LOCATED_IN")

        # Survey Type
        survey_type = row.get("survey_type", "Unknown")
        if survey_type is None:
            survey_type = "Unknown"
        survey_id = f"SurveyType:{survey_type.strip().lower()}"
        add_node(survey_id, {"type": "SurveyType", "name": survey_type})
        add_edge(doc_node, survey_id, "SURVEY_OF_TYPE")

        # Chunks and Pages
        for id_c, (chunk, page, vector) in enumerate(
            zip(row["type_of_chunk"], row["page_no"], row["vector"])
        ):
            chunk_text = row["text"][id_c] if id_c < len(row["text"]) else ""
            if chunk == "text":
                # Chunk node
                chunk_id = f"Chunk:{row['document_name']}_{chunk}_{id_c}"
                add_node(chunk_id, {"type": "Chunk", "name": chunk, "text": chunk_text})
                add_edge(doc_node, chunk_id, "CONTAINS_CHUNK")

                # Page node (unique per document + page)
                page_id = f"Page:{row['document_name']}_{page}"
                add_node(
                    page_id,
                    {"type": "Page", "number": page, "document": row["document_name"]},
                )
                add_edge(page_id, chunk_id, "CONTAINS_CHUNK")  # Page → Chunk

                # Vector node
                vector_id = f"Vector:{row['document_name']}_{chunk}_{id_c}"
                add_node(vector_id, {"type": "Vector", "embedding": vector})
                add_edge(chunk_id, vector_id, "HAS_EMBEDDING")

    return graph


def plot_network_interactive(graph, output_file="graph_network.html", limit_nodes=4000):
    """
    Create an interactive visualization using pyvis.
    Limited to first N nodes for performance.
    """
    from pyvis.network import Network

    # Sample nodes if too large
    nodes_to_plot = list(graph.nodes())[:limit_nodes]
    subgraph = graph.subgraph(nodes_to_plot)

    net = Network(height="800px", width="100%", bgcolor="#f8fafc", font_color="black")
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=200)

    color_map = {
        "Document": "#3b82f6",
        "Author": "#10b981",
        "Keyword": "#f59e0b",
        "PublicationType": "#8b5cf6",
        "Location": "#ec4899",
        "SurveyType": "#06b6d4",
        "Chunk": "#6366f1",
        "Page": "#14b8a6",
        "Vector": "#94a3b8",
    }

    # Add nodes
    for node in subgraph.nodes():
        node_type = graph.nodes[node].get("type", "Unknown")
        color = color_map.get(node_type, "#cbd5e1")
        size = 30 if node_type == "Document" else 15
        title = f"{node_type}: {graph.nodes[node].get('name', node)}"
        net.add_node(node, label=node_type, color=color, size=size, title=title)

    # Add edges
    for u, v, key, data in subgraph.edges(keys=True, data=True):
        relation = data.get("relation", "")
        net.add_edge(u, v, title=relation, label=relation)

    # Fix for template issue - use write_html instead of show
    try:
        net.write_html(output_file)
    except AttributeError:
        # Fallback: use show with CDN option
        net.show(output_file, notebook=False)

    print(f"Interactive graph saved to {output_file}")


if __name__ == "__main__":
    # create database directory if it doesn't exist
    pathlib.Path("graph_database_le_bench").mkdir(parents=True, exist_ok=True)

    # Load metadata - will use optimized format (feather/parquet) if available
    df = load_metadata_to_dataframe("output_metadata_le", use_optimized=True)

    # Build graph with first 10 documents (for testing)
    # df_small = df.head(10)
    # G_small = create_knowledge_graph(df_small)
    # plot_network_interactive(G_small, output_file="graph_database_le_bench/knowledge_graph_small.html")
    # print(f"Small knowledge graph created with {G_small.number_of_nodes()} nodes and {G_small.number_of_edges()} edges.")

    print(f"Building knowledge graph from {len(df)} documents...")
    graph = create_knowledge_graph(df)
    # save the graph to a pickle file
    with open("graph_database_le_bench/knowledge_graph_full.pkl", "wb") as f:
        pickle.dump(graph, f)
    print(
        f"Knowledge graph created with {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges."
    )
    # Weighted relational similarity
    rel_sim = compute_document_similarity(graph, method="relational")
    with open(
        "graph_database_le_bench/relational_similarity_scores_full.pkl", "wb"
    ) as f:
        pickle.dump(rel_sim, f)
#
