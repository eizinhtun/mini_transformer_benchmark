import random
import numpy as np
import torch


PAD_TOKEN_ID = 0
VOCAB_SIZE = 5   # PAD=0, A=1, B=2, C=3, D=4
MAX_LEN = 20


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def binary_accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).float()
    correct = (preds == labels).sum().item()
    total = labels.numel()
    return correct / total


def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f} sec"
    return f"{seconds / 60:.2f} min"
