
import torch
import torch.nn.functional as F

def compute_loss(logits, targets):
    return F.cross_entropy(
        logits,
        targets,
        weight=torch.tensor([1.0, 2.5]).to(logits.device)
    )