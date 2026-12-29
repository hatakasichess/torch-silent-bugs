import torch
from torch.nn import functional as F


def contrast(queries, documents, ids, log_scale):
    """How well does every query find its document among all documents, and every document its query? Row i of both is
    a pair. If the document of a pair is in the batch again, the other copy is not counted as a wrong answer."""
    scores = log_scale.exp() * queries @ documents.T
    copies = (ids[:, None] == ids) & ~torch.eye(len(ids), dtype=torch.bool)
    scores = scores.masked_fill(copies, -torch.inf)
    right = torch.arange(len(ids))
    return (F.cross_entropy(scores, right) + F.cross_entropy(scores.T, right)) / 2
