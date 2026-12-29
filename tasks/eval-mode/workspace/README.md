# finetune

Trains a small classifier from scratch, or fine-tunes only its head on top of an encoder that is already trained.

- `model.py`: `Classifier` = `encoder` (with batch normalisation) + `head` (with dropout)
- `trainer.py`: `Trainer`, the training loop with validation
- `run.py`: `python run.py` trains on made-up data
- `tests/`: `python -m pytest tests`

| Setting | Meaning |
|---|---|
| `steps` | number of updates |
| `eval_every` | validate after every so many updates, 0 for never |
| `freeze_encoder` | the encoder stays exactly as it is, including the running statistics of its normalisation layers, and works as it does in production. Only the head is trained |

`Trainer.fit` returns the validation history as a list of `(step, loss, accuracy)`. These numbers describe the model as
it is used in production.

Other projects use `Classifier`, `Config`, `Trainer(model, config)`, `fit` and `evaluate`, and stored weights. Keep the names,
arguments, results and the names of the weights.
