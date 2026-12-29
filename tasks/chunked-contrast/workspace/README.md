# search

Turns queries and documents into vectors, so that a query is close to its document.

- `encoder.py`: text -> vector. The search service runs the same file, leave it as it is.
- `contrast.py`: the loss
- `trainer.py`: `Trainer`, one step of the training
- `train.py`: `python train.py` trains on made-up texts with several values of `chunk`
- `tests/`: `python -m pytest tests`

## One step

`Trainer(encoder, chunk, lr=0.1, momentum=0.9)` has a `step(queries, documents, ids)`. `queries` and `documents` are texts of the shape
(pairs, words), row by row a pair. `ids` has the shape (pairs,) and says which document it is. The same document can be in the batch several times.

The loss is defined for the whole batch, see `contrast.py`: every query is compared with every document of the batch, and every document with
every query. `step` makes one step of SGD with the gradient of this loss for the encoder and for `trainer.log_scale`, and returns the loss
as a number.

`chunk` is there for memory only. The results that the encoder keeps for `backward` are the largest part of the memory. They exist for at most
`chunk` pairs at any time. The vectors of the whole batch are small and may be kept. More computing time is fine.

The encoder has dropout. In one step every text gets one dropout mask, the loss and its gradient belong to the same masks. Different texts get
different masks, and the next step new ones.

`step` works for any number of pairs from 1, also if it is not a multiple of `chunk`.

Other code uses `Trainer`, `step`, `trainer.encoder`, `trainer.log_scale` and `contrast`. Keep the names, arguments and results.
