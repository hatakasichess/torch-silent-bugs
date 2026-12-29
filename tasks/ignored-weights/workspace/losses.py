import torch


def gaussian_loss(mean, log_variance, targets, weights):
    """Weighted mean of the negative log likelihood, without the constant term. Returns a scalar."""
    squared = (targets - mean) ** 2
    losses = 0.5 * (log_variance + squared * torch.exp(-log_variance))
    return (weights * losses).mean() / weights.mean()


def weighted_error(mean, targets, weights):
    """Weighted mean of the absolute error. Returns a scalar."""
    errors = (targets - mean).abs()
    return (weights * errors).mean() / weights.mean()
