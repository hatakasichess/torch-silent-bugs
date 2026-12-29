from torch.nn import functional as F

IGNORE = -100


def tag_loss(scores, tags):
    """The mean over the words that have a tag. 0 if there is none."""
    total = F.cross_entropy(scores.flatten(0, 1), tags.flatten(), ignore_index=IGNORE, reduction="sum")
    return total / (tags != IGNORE).sum().clamp(min=1)
