# tagger

Gives every word of a sentence a tag. The sentences come in several languages, and every language has a layer of its own.

- `model.py`: the tagger
- `loss.py`: the loss
- `replicas.py`: splits a batch and brings the gradients of the replicas together
- `trainer.py`: `Trainer`, one step of the training on one or more replicas
- `train.py`: `python train.py` trains on made-up sentences with one and with four replicas
- `tests/`: `python -m pytest tests`

The replicas run one after the other in one process here. In production every replica is a machine of its own.

## One step

`Trainer(model, replicas=1, lr=1e-3, decay=0.01, clip=1.0)` makes the copies. `step(words, languages, tags)` takes one batch: `words` and
`tags` have the shape (sentences, length), `languages` has the shape (sentences,). Words without a tag, for example the filling after a
short sentence, have the tag `IGNORE`.

The number of replicas changes only who does the work. The result of a step is that of one replica with the whole batch:

1. the loss is the mean over all words of the batch that have a tag
2. if the norm of the gradient of this loss is larger than `clip`, the gradient is scaled down to `clip`
3. AdamW makes one step. A layer whose language is not in the batch has no gradient, and AdamW leaves it as it is, without decay.

`step` returns `{"loss": ..., "norm": ...}`: the loss of point 1 and the norm of its gradient before point 2, as numbers.

After every step all replicas (`trainer.models`) have the same weights. A batch may have any number of sentences from 1, also fewer than there
are replicas. A replica has memory for its share only: of `n` sentences it gets `n / replicas`, rounded up, or fewer.

Other code uses `Trainer`, `step`, `trainer.models` and `Tagger`. Keep the names, arguments and results, and the names of the weights.
