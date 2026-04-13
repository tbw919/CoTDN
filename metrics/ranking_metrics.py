import math
from typing import Dict

import torch
from tqdm import tqdm


@torch.no_grad()
def evaluate_main_metrics(model, dataloader, device,
                          mode: str, lambda_global: float = 1.0) -> Dict[str, float]:
    model.eval()
    metrics = {"Recall@5": 0.0, "Recall@10": 0.0, "NDCG@5": 0.0, "NDCG@10": 0.0, "MRR": 0.0}
    total = 0

    for batch in tqdm(dataloader, desc=f"Eval[{mode}]", leave=False):
        if batch is None:
            continue
        batch = {k: v.to(device) for k, v in batch.items()}
        B = batch["user"].size(0)

        scores = model.score_all_pois(batch, mode=mode, lambda_global=lambda_global)
        top = torch.topk(scores, k=10, dim=1).indices
        target = (batch["target_poi"] - 1).unsqueeze(1)

        hit = (top == target)
        hit5 = hit[:, :5].any(dim=1).float()
        hit10 = hit.any(dim=1).float()

        metrics["Recall@5"] += hit5.sum().item()
        metrics["Recall@10"] += hit10.sum().item()

        for i in range(B):
            pos = torch.nonzero(hit[i], as_tuple=False)
            if pos.numel() == 0:
                continue
            rank = int(pos[0, 0].item()) + 1
            if rank <= 5:
                metrics["NDCG@5"] += 1.0 / math.log2(rank + 1)
            metrics["NDCG@10"] += 1.0 / math.log2(rank + 1)
            metrics["MRR"] += 1.0 / rank

        total += B

    if total == 0:
        return {k: 0.0 for k in metrics}
    for k in metrics:
        metrics[k] /= total
    return metrics
