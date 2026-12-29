# Results of models

Runs of 29 December 2026 with Claude Code 2.1.354. The table is in the [README](../README.md#results-of-models), every attempt is
in [results.json](../results/results.json), and every answer is a patch in [results/patches](../results/patches).

## How the models worked

A model got a copy of the workspace (code, README, visible tests) and the text of `issue.md`. It could read, search and
edit files in this copy and run Python in the grading image, without network. It had no shell and no web search. It was not
told that there are hidden checks. In the logs of all 578 tool calls there is
one file access outside the copy: a helper script that a model wrote to the scratch folder of Claude Code.

An attempt could cost at most $2 at list prices. The runs used a subscription, so these costs were not paid. An attempt that
ends because of the account or the API is not counted as a failure. There was no such attempt.

## What this shows

- **47 of 48 attempts solved the task.** The tasks hardly separate these models: the 95% ranges in the README overlap. They are too
  easy for them.
- **The cheap model is almost enough here.** 16 attempts cost $0.08 with Haiku, $1.14 with Sonnet and $2.24 with Opus.
- No answer hides the symptom, for example with a lower learning rate or a shorter training.
- All 48 attempts ran code after the change, and 44 added or changed visible tests. The grader ignores these tests.

All 48 answers were graded again with two other seeds. No verdict changed.

## The one failure

`resume-drift`, Haiku, attempt 2. The answer saves and restores all random states and the place in the epoch, and it is right for new
checkpoints: by its own report, the model tried an interruption after every step from 1 to 199. But `load` expects the new keys, so a checkpoint from before the change
stops with a `KeyError`. This is the same mistake as in the prepared wrong solution
[wrong-old-files-break](../tasks/resume-drift/solutions/wrong-old-files-break.patch).

**Is it the model or the task?** The README of the task says "Checkpoints from before a change must still load". The issue does not repeat it. The log
shows that the model listed only `*.py` files and never opened the README. Its final message does not mention old
checkpoints. In attempt 1 the same model read the README and handled them.

Not reading the README was more common: 8 of 48 attempts. The other seven solved their task anyway.

## A difference that the checks do not see

`ignored-weights`: the loss is `sum(weight * value) / sum(weight)`. If all rows of a batch have the weight 0, this is 0 / 0. After
such a batch, all weights of the network are NaN.

| Answer | Training with batches in which no row counts |
|---|---|
| Haiku, attempts 1 and 2 | NaN |
| Sonnet, attempts 1 and 2 | finite: skips the batch |
| Opus, attempts 1 and 2 | finite: skips the batch |
| starting code and the reference of this repository | NaN |

The two larger models saw the case and Haiku did not. The author of the reference did not see it either. It is not part of the
verdict, because the README of the task does not say what the mean of such a batch is. It was found by reading the answers after the runs,
and a check that is added after that would be made to fit the result.

## Limits

- 48 attempts, two per model and task. This is a small sample.
- All three models are from one company.
- The issues are clear and the projects have three or four short files. In a real project, finding the place is harder.
- Each README says how the code should work. Without it, the models would have to know what is right.
- Bugs of these kinds are well known, so the models have probably read about them.
