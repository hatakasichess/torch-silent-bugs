import cases
import torch


def load(seed):
    from model import GPT

    model = GPT(cases.VOCABULARY, cases.WIDTH, cases.HEADS, cases.LAYERS, cases.CONTEXT)
    model.load_state_dict(cases.start_weights(seed))
    return model


def probe_generate(record, seed):
    from generate import generate

    for name, (prompts, max_new) in cases.runs(seed).items():
        for use_cache in (True, False):
            answers = generate(load(seed), [list(prompt) for prompt in prompts], max_new, use_cache=use_cache)
            record(f"{name}_{'cache' if use_cache else 'plain'}", [list(map(int, answer)) for answer in answers])


def probe_stop(record, seed):
    """Every row stops at another step. The stop token is taken from the answer of one prompt."""
    from generate import generate

    prompts, max_new = cases.runs(seed)["mixed"]
    for stop in range(1, cases.VOCABULARY):
        answers = generate(load(seed), prompts, max_new, stop=stop)
        record(f"stop_{stop}", [list(map(int, answer)) for answer in answers])


def probe_work(record, seed):
    """How many tokens go through the network?"""
    from generate import generate

    count, length, max_new = cases.WORK
    for name, use_cache in (("cache", True), ("plain", False)):
        model, seen = load(seed), []
        model.tokens.register_forward_hook(lambda module, inputs, output, seen=seen: seen.append(inputs[0].numel()))
        generate(model, cases.prompts([length] * count, seed + 9), max_new, use_cache=use_cache)
        record(f"work_{name}", sum(seen))


def probe_scores(record, seed):
    for length in cases.SCORED:
        tokens = torch.tensor(cases.prompts([length] * 3, seed + 10))
        with torch.no_grad():
            record(f"scores_{length}", load(seed)(tokens))
