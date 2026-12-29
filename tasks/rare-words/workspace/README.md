# topic-classifier

Finds the topic of a short text from its words.

- `model.py`: word vectors, their mean, a normalisation and two linear layers
- `optimizer.py`: the optimizer and the learning rate of every update
- `train.py`: the training loop. `python train.py` prints the size of the vectors of rare and frequent words
- `tests/`: `python -m pytest tests`

## Optimizer

Adam with a warm-up: during the first `warmup` updates the learning rate grows in equal steps up to `lr`, then it stays there.

`weight_decay` makes the weights smaller, apart from what Adam does for the loss: at every update, each weight loses the share
`learning rate of this update * weight_decay` of its value. How large its gradient is does not matter. This applies to all
weight matrices, including the word vectors of words that are not in the batch. Biases and the normalisation have no
weight decay.

Other projects use `TextClassifier`, `Config`, `make_optimizer`, `learning_rate` and `train`, and stored weights. Keep the names,
arguments, results and the names of the weights.
