import networkx as nx
import random


def create_spatial_graph(num_nodes=50, connection_radius=0.3):
    """
    Creates a spatial graph where nodes are connected
    based on physical proximity.
    """

    G = nx.Graph()

    # Assign random 2D coordinates
    for i in range(num_nodes):
        x = random.uniform(0, 1)
        y = random.uniform(0, 1)

        G.add_node(i, pos=(x, y))

    # Step 2: Connect nearby nodes
    for i in G.nodes:
        for j in G.nodes:
            if i != j:
                x1, y1 = G.nodes[i]["pos"]
                x2, y2 = G.nodes[j]["pos"]

                distance = ((x1 - x2)**2 + (y1 - y2)**2) ** 0.5

                if distance < connection_radius:
                    G.add_edge(i, j)

    return G