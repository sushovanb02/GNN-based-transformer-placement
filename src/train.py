import torch
from src.model import GAT
from src.loss import compute_loss
from sklearn.metrics import precision_score, recall_score, f1_score

def train_model(data):
    model = GAT(input_dim=data.x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)

    model.train()

    for epoch in range(100):
        optimizer.zero_grad()
        out = model(data)

        loss = compute_loss(out, data.y)

        loss.backward()
        optimizer.step()

        pred = out.argmax(dim=1).cpu()
        true = data.y.cpu()

        precision = precision_score(true, pred, zero_division=0)
        recall = recall_score(true, pred, zero_division=0)
        f1 = f1_score(true, pred, zero_division=0)
        acc = (pred == data.y).float().mean().item()

        if epoch % 10 == 0:
            print(f"Epoch {epoch} | Loss: {loss:.4f} | Acc: {acc:.3f} | F1: {f1:.3f}")

    return model