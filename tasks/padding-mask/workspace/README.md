# urgency

Gives a support message a score between 0 and 1.

- `model.py`: a small transformer
- `score.py`: tokenizer, batches and `score_messages`
- `train.py`: `python train.py` trains on made-up messages
- `tests/`: `python -m pytest tests`

Facts that other code relies on:

- `Scorer(vocabulary, width, heads, layers)`, `Scorer.forward(tokens, real)`, `encode`, `pad` and `score_messages` keep
  their names, arguments and results.
- The names and shapes of the weights stay, because trained models are stored as files.
- `real` is a boolean mask of the same shape as `tokens`. It is true for words and false for padding.
- A message without any known word is allowed. It gets a normal, finite score.
