import torch


def split(batch, replicas):
    """Deals the sentences out in turn, like cards. Returns one tuple of tensors per replica that got any."""
    parts = [tuple(tensor[rank::replicas] for tensor in batch) for rank in range(replicas)]
    return [part for part in parts if len(part[0])]


def average_gradients(models):
    """Replaces the gradient of every replica by the average over the replicas."""
    for copies in zip(*(model.parameters() for model in models)):
        found = [copy.grad for copy in copies if copy.grad is not None]
        if not found:
            continue
        average = torch.stack(found).mean(dim=0)
        for grad in found:
            grad.copy_(average)
