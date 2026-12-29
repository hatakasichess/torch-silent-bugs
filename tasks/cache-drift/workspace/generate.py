import torch

from batch import pad_left
from cache import Cache


@torch.no_grad()
def generate(model, prompts, max_new, stop=None, use_cache=True):
    """Completes every prompt with the most likely tokens. Returns the new tokens, one list per prompt."""
    model.eval()
    answers = [[] for _ in prompts]
    done = [False] * len(prompts)
    tokens, real = pad_left(prompts)
    cache = Cache(model.layers, model.context) if use_cache else None
    fresh = True
    for _ in range(max_new):
        if cache is not None and not fresh:
            scores = model(tokens[:, -1:], cache=cache)
        else:
            scores = model(tokens[:, -model.context :], real[:, -model.context :], cache)
        fresh = False
        newest = scores[:, -1].argmax(dim=-1)
        for row, token in enumerate(newest.tolist()):
            if not done[row]:
                answers[row].append(token)
                done[row] = token == stop
        if all(done):
            break
        tokens = torch.cat([tokens, newest[:, None]], dim=1)
        real = torch.cat([real, torch.ones(len(prompts), 1, dtype=torch.bool)], dim=1)
    return answers
