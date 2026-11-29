import torch
from torch.nn import functional as F

@torch.inference_mode()
def retrieval_metrics(image, audio):
    scores = F.normalize(image.float(), dim=-1) @ F.normalize(audio.float(), dim=-1).T
    if len(scores) != scores.shape[1]: raise ValueError('One-to-one equal candidate sets required.')
    labels = torch.arange(len(scores), device=scores.device); result = {}; ranks_all = []
    for prefix, matrix in [('i2a', scores), ('a2i', scores.T)]:
        positive = matrix.diag()[:, None]
        ranks = 1 + (matrix > positive).sum(1) + ((matrix == positive) & (labels[None] < labels[:, None])).sum(1)
        ranks_all.append(ranks)
        for k in [1, 5, 10]: result[f'{prefix}_R{k}'] = float((ranks <= k).float().mean())
        result[f'{prefix}_MRR'] = float((1 / ranks.float()).mean())
        result[f'{prefix}_MedR'] = float(ranks.float().quantile(.5))
    result['mean_recall'] = sum(result[f'{d}_R{k}'] for d in ['i2a', 'a2i'] for k in [1, 5, 10]) / 6
    result['mean_MRR'] = (result['i2a_MRR'] + result['a2i_MRR']) / 2
    result['overall_MedR'] = float(torch.cat(ranks_all).float().quantile(.5))
    return result
