import random
import networkx as nx


def add_advanced_features(G):

    degrees = dict(G.degree())
    centrality = nx.degree_centrality(G)

    max_degree = max(degrees.values()) if degrees else 1

    for node in G.nodes():
        x, y = G.nodes[node]["pos"]

        dist_center = ((x - 0.5)**2 + (y - 0.5)**2) ** 0.5

        demand = max(0, 1 - dist_center) + random.uniform(0, 0.1)

        # NORMALIZATION FIX
        norm_degree = degrees[node] / max_degree

        G.nodes[node]["demand"] = demand
        G.nodes[node]["degree"] = norm_degree
        G.nodes[node]["centrality"] = centrality[node]
        G.nodes[node]["dist_center"] = dist_center

    return G