import torch

def get_predictions(model, data):
    model.eval()

    with torch.no_grad():
        out = model(data)
        probs = torch.softmax(out, dim=1)

        # enforce same ratio as training labels
        k = int(0.2 * len(probs))  # 20% nodes

        topk_indices = torch.topk(probs[:, 1], k).indices

        preds = torch.zeros(len(probs), dtype=torch.long)
        preds[topk_indices] = 1

    return preds