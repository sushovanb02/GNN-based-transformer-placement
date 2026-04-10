import torch
from torch_geometric.data import Data


def convert_to_pyg_graph(G):

    nodes = list(G.nodes())

    x = []
    y = []

    for node in nodes:
        x.append([
            G.nodes[node].get("demand", 0),
            G.nodes[node].get("degree", 0),
            G.nodes[node].get("centrality", 0),
            G.nodes[node].get("dist_center", 0),
        ])

        y.append(G.nodes[node].get("label", 0))

    edge_index = torch.tensor(list(G.edges()), dtype=torch.long).t().contiguous()

    x = torch.tensor(x, dtype=torch.float)
    y = torch.tensor(y, dtype=torch.long)

    return Data(x=x, edge_index=edge_index, y=y)