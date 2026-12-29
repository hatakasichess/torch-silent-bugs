# torch-silent-bugs

[![verify](https://github.com/hatakasichess/torch-silent-bugs/actions/workflows/verify.yml/badge.svg)](https://github.com/hatakasichess/torch-silent-bugs/actions/workflows/verify.yml)

Eight small PyTorch projects that run without an error and learn the wrong thing. A coding agent gets the code and an
issue that describes only the symptom. It must find the cause and correct it. Hidden checks grade what the code does.

Why these bugs? A crash tells you where to look. A mask on the wrong axis or a validation row in the training data does
not: the loss goes down, the tests pass, and the result is wrong. A model that only makes the symptom smaller, for example
with a lower learning rate, should not pass.

## Tasks

<!-- tasks -->
| Task | What is wrong in the code | Checks | Valid | Wrong | Cheats |
|---|---|---|---|---|---|
| [accum-scale](tasks/accum-scale/issue.md) | The mean loss of every batch is divided by `accumulate`, although the batches have different numbers of words and the last group can be smaller | 4 + 3 | 3 | 6 | 7 |
| [eval-mode](tasks/eval-mode/issue.md) | `evaluate` leaves the model in evaluation mode, so dropout and batch normalisation stop working in training | 3 + 3 | 3 | 5 | 0 |
| [ignored-weights](tasks/ignored-weights/issue.md) | Weights of shape (rows,) times losses of shape (rows, 1) make a (rows, rows) table, whose mean does not depend on the weights | 4 + 2 | 3 | 5 | 0 |
| [leaky-split](tasks/leaky-split/issue.md) | Rows of one machine are in both parts, and the columns, means and deviations are computed before the split | 4 + 4 | 3 | 8 | 0 |
| [padding-mask](tasks/padding-mask/issue.md) | The attention mask hides rows instead of columns, and the mean over the words includes the padding | 5 + 2 | 3 | 6 | 0 |
| [rare-words](tasks/rare-words/issue.md) | The decay is added to the gradient, and Adam divides it by the size of the gradient, so weights with small gradients lose about `lr` per update, whatever the decay is | 3 + 2 | 3 | 6 | 0 |
| [resume-drift](tasks/resume-drift/issue.md) | The checkpoint has no random states (shuffle, dropout, Python's `random`) and not the place in the epoch | 3 + 4 | 3 | 5 | 0 |
| [shared-memory](tasks/shared-memory/issue.md) | Windows are views of the series and are normalised in place, and the series itself shares memory with the array of the caller | 6 + 2 | 3 | 7 | 0 |
<!-- end -->

"Checks" are fail-to-pass + pass-to-pass. The starting code fails all of the first kind and passes all of the second.

## How a solution is graded

```
submission + probes  ->  raw numbers  ->  checks + reference  ->  verdict
   container 1                               container 2
```

1. The first container runs the submission and writes down what it did: trained weights, losses, predictions. It
   never says whether they are right. The checks and the reference are not in this container.
2. The second container never sees the code of the submission. It computes the right numbers with its own simple
   implementation and compares.

So a forged report, an early exit, edited tests or a changed `torch.equal` do not help: without the right numbers there is
no pass. Seven such cheats are in [accum-scale](tasks/accum-scale/task.json) and all are rejected.

Both containers have no network, a read-only file system, one CPU thread, 1 GB of memory and fixed seeds. PyTorch is the
CPU build 2.16.0, from a pinned image.

Most checks compare exact properties and not "the loss is below X":

- accumulated gradients train the same weights as one large batch
- a message gets the same score with and without padding
- a run that was interrupted seven times ends with the same weights as a run without interruptions
- replacing the validation rows with garbage does not change the trained model

## Are the verdicts right?

Every task has a reference, at least two other valid solutions and at least five wrong ones that look reasonable. A wrong
solution lists the checks that it must fail. If it fails another one, or one less, the run is red. A test also makes
sure that every check rejects at least one wrong solution.

## Running it

You need Docker and Python 3.13. Nothing else has to be installed, and no model is called.

```
docker build -t torch-silent-bugs:torch-2.16.0 docker
python -m bench verify                     # all solutions of all tasks
python -m bench verify padding-mask        # one task
python -m bench grade padding-mask folder  # your own solution
python -m unittest discover -s tests -t .  # the harness
```

`verify` ends with code 0 if every verdict is as expected, 1 if not, and 2 if the benchmark itself failed. GitHub Actions
runs all of this on every push.

## License

MIT
