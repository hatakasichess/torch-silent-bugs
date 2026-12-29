# eventlog

A small language model that completes logs of events. Events are numbers.

- `model.py`: a transformer with learned positions
- `cache.py`: keys and values of the tokens that the model has already seen
- `batch.py`: puts prompts of different lengths into one tensor
- `generate.py`: `generate`, the only function that the service calls
- `train.py`: `python train.py` trains on made-up logs and completes some of them
- `tests/`: `python -m pytest tests`

## What `generate` returns

`generate(model, prompts, max_new, stop=None, use_cache=True)` takes a list of prompts, each a list with at least one
token. It returns one list of new tokens per prompt, at most `max_new`. If `stop` is generated, it is the last token of that list.

The answer to a prompt is defined without batch and cache. In every step

1. the model gets the last `model.context` tokens of the text so far (prompt and new tokens), at the positions 0, 1, 2, ...
2. the most likely next token is added to the text.

A text may be longer than the context, already as a prompt or after some steps.

## What the cache is for

As long as the texts fit into the context, a step with the cache computes only the newest token of every text, not the whole text again.

The service and other projects use `GPT(vocabulary, width, heads, layers, context)`, `model(tokens)` for the scores of full texts,
`generate`, and stored weights. Keep the names, arguments and results, and the names of the weights.
