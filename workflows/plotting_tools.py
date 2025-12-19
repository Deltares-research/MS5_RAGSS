import matplotlib.pyplot as plt
import networkx as nx

def plot_similarity_distribution(similarity_scores, save_path="graph_database/similarity_hist.png"):
    """Histogram + basic stats for similarity scores."""
    if not similarity_scores:
        return
    sims = list(similarity_scores.values())
    plt.figure(figsize=(6,4))
    plt.hist(sims, bins=30, color="#4C72B0", alpha=0.8)
    plt.title("Relational Similarity Distribution")
    plt.xlabel("Similarity")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_top_similarity_pairs(similarity_scores, top_k=20, save_path="graph_database/top_pairs.png"):
    """Bar plot for top-k similarity pairs."""
    if not similarity_scores:
        return
    top = sorted(similarity_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    labels = [f"{a.split(':',1)[1]} | {b.split(':',1)[1]}" for (a,b),_ in top]
    values = [v for _,v in top]
    plt.figure(figsize=(10, max(4, 0.4*len(top))))
    plt.barh(range(len(top)), values, color="#55A868")
    plt.yticks(range(len(top)), labels, fontsize=7)
    plt.gca().invert_yaxis()
    plt.xlabel("Similarity")
    plt.title(f"Top {len(top)} Document Pairs (Relational Similarity)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def _get_weighted_neighbors_for_plot(G, node, edge_weights, depth):
    """Internal helper mirroring logic in relational_similarity_optimized."""
    neighbors = {}
    if depth == 1:
        for nbr in G.neighbors(node):
            relation = G.edges[node, nbr].get("relation", "UNKNOWN")
            weight = edge_weights.get(relation, 1.0)
            neighbors[nbr] = neighbors.get(nbr, 0) + weight
    else:
        subgraph = nx.single_source_shortest_path_length(G, node, cutoff=depth)
        subgraph.pop(node, None)
        for nbr in subgraph:
            neighbors[nbr] = 1.0
    return neighbors

def plot_pair_neighbor_overlap(G, node_a, node_b, edge_weights, depth=1,
                               save_path="graph_database/pair_overlap.png"):
    """Bar chart showing weighted neighbor overlap for a given pair."""
    if node_a not in G or node_b not in G:
        return
    na = _get_weighted_neighbors_for_plot(G, node_a, edge_weights, depth)
    nb = _get_weighted_neighbors_for_plot(G, node_b, edge_weights, depth)
    union_keys = sorted(set(na) | set(nb))
    if not union_keys:
        return
    wa = [na.get(k, 0) for k in union_keys]
    wb = [nb.get(k, 0) for k in union_keys]

    plt.figure(figsize=(0.6*len(union_keys)+2, 4))
    x = range(len(union_keys))
    plt.bar(x, wa, width=0.4, label=node_a, color="#4C72B0")
    plt.bar([i+0.4 for i in x], wb, width=0.4, label=node_b, color="#DD8452")
    plt.xticks([i+0.2 for i in x],
               [k.split(':',1)[0] for k in union_keys],
               rotation=45, ha="right", fontsize=8)
    plt.ylabel("Weighted Neighbor Contribution")
    plt.title("Neighbor Weight Overlap")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def add_similarity_edges_with_threshold(G, similarity_scores, threshold=0.2):
    """Add similarity edges above a threshold (non-destructive copy returned)."""
    G2 = G.copy()
    for (a,b), s in similarity_scores.items():
        if s >= threshold:
            G2.add_edge(a, b, relation="RELATIONAL_SIMILARITY", weight=s)
    return G2
