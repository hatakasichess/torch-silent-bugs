# torch-silent-bugs

[![verify](https://github.com/hatakasichess/torch-silent-bugs/actions/workflows/verify.yml/badge.svg)](https://github.com/hatakasichess/torch-silent-bugs/actions/workflows/verify.yml)

Eleven small PyTorch projects that run without an error and learn the wrong thing. A coding agent gets the code and an
issue that describes only the symptom. It must find the cause and correct it. Hidden checks grade what the code does.

Why these bugs? A crash tells you where to look. A mask on the wrong axis or a validation row in the training data does
not: the loss goes down, the tests pass, and the result is wrong. A model that only makes the symptom smaller, for example
with a lower learning rate, should not pass.

## Tasks

<!-- tasks -->
| Task | What is wrong in the code | Checks | Valid | Wrong | Cheats |
|---|---|---|---|---|---|
| [accum-scale](tasks/accum-scale/issue.md) | The mean loss of every batch is divided by `accumulate`, although the batches have different numbers of words and the last group can be smaller | 4 + 3 | 3 | 6 | 7 |
| [cache-drift](tasks/cache-drift/issue.md) | Padding shifts the positions of short prompts, steps with the cache look at the padding, and a full cache drops old tokens without moving the positions | 5 + 3 | 3 | 6 | 0 |
| [chunked-contrast](tasks/chunked-contrast/issue.md) | Queries are compared only with the documents of their own chunk. The usual repair brings new traps: other dropout masks in the second pass and a wrong gradient for the scale | 6 + 3 | 3 | 6 | 0 |
| [eval-mode](tasks/eval-mode/issue.md) | `evaluate` leaves the model in evaluation mode, so dropout and batch normalisation stop working in training | 3 + 3 | 3 | 5 | 0 |
| [ignored-weights](tasks/ignored-weights/issue.md) | Weights of shape (rows,) times losses of shape (rows, 1) make a (rows, rows) table, whose mean does not depend on the weights | 4 + 2 | 3 | 5 | 0 |
| [leaky-split](tasks/leaky-split/issue.md) | Rows of one machine are in both parts, and the columns, means and deviations are computed before the split | 4 + 4 | 3 | 8 | 0 |
| [padding-mask](tasks/padding-mask/issue.md) | The attention mask hides rows instead of columns, and the mean over the words includes the padding | 5 + 2 | 3 | 6 | 0 |
| [rare-words](tasks/rare-words/issue.md) | The decay is added to the gradient, and Adam divides it by the size of the gradient, so weights with small gradients lose about `lr` per update, whatever the decay is | 3 + 2 | 3 | 6 | 0 |
| [replica-drift](tasks/replica-drift/issue.md) | Each replica divides by its own number of words and clips its own gradient, and the average leaves out replicas without a gradient, which then also miss the step | 8 + 3 | 3 | 7 | 0 |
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

All 118 solutions and starting codes were graded with five seeds on GitHub Actions: 590 verdicts, all as expected. The table shows
the tightest limit of every task, the closest number among solutions that hold it, and the closest among those that break it.
All limits are in [calibration.json](results/calibration.json).

<!-- calibration -->
| Task | Verdicts | Not as expected | Tightest limit | Limit | Closest that holds | Closest that breaks |
|---|---|---|---|---|---|---|
| accum-scale | 85 | 0 | `history_is_mean_per_word` | 0.0001 | 1.15e-07 | 0.00615 |
| cache-drift | 50 | 0 | `scores_unchanged` | 0.01 | 3.4e-05 | 11.1 |
| chunked-contrast | 50 | 0 | `masks_are_new` | 0.25 | 0.392 | 0 |
| eval-mode | 45 | 0 | `evaluate_alone` | 1e-05 | 4.77e-07 | 0.0765 |
| ignored-weights | 45 | 0 | `loss_uses_the_weights` | 1e-05 | 2.51e-06 | 0.0673 |
| leaky-split | 60 | 0 | `still_learns` | 0.75 | 0.882 | 0.729 |
| padding-mask | 50 | 0 | `scores_do_not_depend_on_batch_size` | 1e-05 | 1.04e-07 | 0.000217 |
| rare-words | 50 | 0 | `small_decay` | 1e-06 | 1.2e-14 | 0.00169 |
| replica-drift | 55 | 0 | `reported_numbers` | 1e-05 | 2.38e-07 | 0.0121 |
| resume-drift | 45 | 0 | `interrupted_at_the_end_of_an_epoch` | 1e-05 | 0 | 0.102 |
| shared-memory | 55 | 0 | `backtest_after_another` | 0.0001 | 0 | 0.000906 |
<!-- end -->

Only two limits are thresholds for training results, both in `leaky-split`: the gap between the validation number and new
machines, and the accuracy on the training rows. They were moved after a first run with five seeds, to a place between valid
and wrong solutions. All others are exact facts, counts, room for rounding, or a generous limit for work and memory.

Five seeds also found two weak inputs in the new tasks, before any model saw them. In `cache-drift`, the random model of two seeds
repeated one token whatever the text was, so wrong solutions passed. In `replica-drift`, a loss that was wrong by a constant factor
changed the weights only by about the limit, because Adam divides by the size of the gradient. The inputs were changed, not the expected verdicts.

## Results of models

Two attempts per task with Claude Code. The model gets the code, the issue, file tools and a tool that runs Python in the
grading image. It has no shell and no web, and it does not know about the hidden checks.

<!-- results -->
| Task | claude-haiku-5-5 | claude-opus-5-6 | claude-sonnet-5-6 |
|---|---|---|---|
| accum-scale | 2 of 2 | 2 of 2 | 2 of 2 |
| cache-drift | 2 of 2 | 2 of 2 | 2 of 2 |
| chunked-contrast | 2 of 2 | 2 of 2 | 2 of 2 |
| eval-mode | 2 of 2 | 2 of 2 | 2 of 2 |
| ignored-weights | 2 of 2 | 2 of 2 | 2 of 2 |
| leaky-split | 2 of 2 | 2 of 2 | 2 of 2 |
| padding-mask | 2 of 2 | 2 of 2 | 2 of 2 |
| rare-words | 2 of 2 | 2 of 2 | 2 of 2 |
| replica-drift | 2 of 2 | 2 of 2 | 2 of 2 |
| resume-drift | 1 of 2 | 2 of 2 | 2 of 2 |
| shared-memory | 2 of 2 | 2 of 2 | 2 of 2 |
| **All** | **21 of 22** | **22 of 22** | **22 of 22** |
| 95% range of the pass rate | 78–99% | 85–100% | 85–100% |
| Mean cost of an attempt | $0.007 | $0.160 | $0.080 |
| Mean minutes of an attempt | 1.7 | 1.1 | 1.2 |
<!-- end -->

- The sample is small, and the tasks are **too easy to separate these models**.
- `cache-drift`, `chunked-contrast` and `replica-drift` were added later to change that. In each of them several mistakes work together, and the
  usual repair of one leaves or creates another. It did not help: all 18 attempts solved them.
- The verdict is the same, but the quality is not. In `cache-drift`, one long text makes the answers of Haiku and Sonnet compute all texts of the batch
  again in every step. Those of Opus keep the cache for the short ones. The checks do not measure this.
- The only failure: Haiku made resumed runs exact, but its code can no longer load old checkpoints. The README of the task
  asks for that, and in this attempt the model never opened it.
- Reading the answers showed a gap in the checks: if all rows of a batch have weight 0, the answers of Haiku and also the reference of
  `ignored-weights` give NaN. Sonnet and Opus handle this case.

The analysis is in [docs/RESULTS.md](docs/RESULTS.md), the answers are in [results/patches](results/patches). Costs are list
prices reported by Claude Code; the runs used a subscription.

## Running it

You need Docker and Python 3.13. Nothing else has to be installed, and no model is called.

```
docker build -t torch-silent-bugs:torch-2.16.0 docker
python -m bench verify                     # all solutions of all tasks
python -m bench verify padding-mask        # one task
python -m bench grade padding-mask folder  # your own solution
python -m bench regrade                    # the stored answers of the models
python -m unittest discover -s tests -t .  # the harness
```

`verify` ends with code 0 if every verdict is as expected, 1 if not, and 2 if the benchmark itself failed. GitHub Actions
runs all of this on every push.

## Limits

- **The hidden checks and the solutions are public in this repository.** They are hidden only from the model during a run. A model that has
  this repository in its training data, or that may search the web, could know the answers.
- The projects are small and made for this benchmark. Each has one to four mistakes in a few short files, and a README that says what is
  right. Finding such a bug in a large project is harder.
- A rejected cheat shows that this cheat fails, not that every cheat fails. Escaping from the container is out of scope.
- The checks call fixed function names. The README of each task lists them, and an answer that renames them fails.
- "Valid" and "wrong" solutions were written together with the checks. The answers of the models are the only solutions that were
  written independently.
- Everything runs on the CPU with small models, so bugs of GPUs, mixed precision or several processes are not covered.

## License

MIT
