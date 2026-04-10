import networkx as nx
import random


def generate_labels(G):
    """
    Creates a cluster of class 1 nodes (transformer locations)
    surrounded by class 0 nodes (normal locations).
    """
    nodes = list(G.nodes())
    random.seed(42)

    # pick a seed node
    seed = random.choice(nodes)

    # BFS expansion for class 1 cluster
    cluster = set([seed])
    frontier = [seed]

    target_size = int(0.2 * len(nodes))  # 20%

    while frontier and len(cluster) < target_size:
        current = frontier.pop(0)

        for nbr in G.neighbors(current):
            if nbr not in cluster:
                cluster.add(nbr)
                frontier.append(nbr)

            if len(cluster) >= target_size:
                break

    # assign labels
    for node in nodes:
        if node in cluster:
            G.nodes[node]["label"] = 1
        else:
            G.nodes[node]["label"] = 0

    print("\nLabel distribution:")
    print("Class 1:", len(cluster))
    print("Class 0:", len(nodes) - len(cluster))

    return G