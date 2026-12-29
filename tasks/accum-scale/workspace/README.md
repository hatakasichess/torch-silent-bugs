# tagger

A small part-of-speech tagger. Sentences have different lengths and are padded inside a batch.

- `data.py`: makes the sentences and the batches
- `model.py`: the network
- `train.py`: the training loop. `python train.py` trains on made-up data
- `tests/`: `python -m pytest tests`

## Training settings

| Setting | Meaning |
|---|---|
| `batch_size` | sentences that go through the network at once |
| `accumulate` | batches per update of the weights. It exists only to save memory: `batch_size=8, accumulate=4` is meant to train the same model as `batch_size=32, accumulate=1` |
| `clip` | the largest norm of the gradient of one update |

One update minimises the mean loss per word over all sentences of the update. When an epoch ends in the middle of a group of
batches, the sentences that are left make one smaller update.

Other projects import `Tagger`, `TrainConfig`, `train` and `pad_batch`, so keep their names, arguments and results,
and the names of the weights.
