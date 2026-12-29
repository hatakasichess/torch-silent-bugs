# Results of models

Runs of 29 December 2026 with Claude Code 2.1.354. The table is in the [README](../README.md#results-of-models), every attempt is
in [results.json](../results/results.json), and every answer is a patch in [results/patches](../results/patches).

## How the models worked

A model got a copy of the workspace (code, README, visible tests) and the text of `issue.md`. It could read, search and
edit files in this copy and run Python in the grading image, without network. It had no shell and no web search. It was not
told that there are hidden checks. In the logs of all 862 tool calls there is
one file access outside the copy: a helper script that a model wrote to the scratch folder of Claude Code.

An attempt could cost at most $2 at list prices. The runs used a subscription, so these costs were not paid. An attempt that
ends because of the account or the API is not counted as a failure. There was no such attempt.

## What this shows

- **65 of 66 attempts solved the task.** The tasks hardly separate these models: the 95% ranges in the README overlap. They are too
  easy for them.
- **The cheap model is almost enough here.** 22 attempts cost $0.16 with Haiku, $1.76 with Sonnet and $3.52 with Opus.
- No answer hides the symptom, for example with a lower learning rate or a shorter training.
- All 66 attempts ran code after the change, and 61 added or changed visible tests. The grader ignores these tests.

All 66 answers were graded again with two other seeds. No verdict changed.

## The harder tasks were not hard enough

After the first 48 attempts, three tasks were added that should separate the models better. The checks were finished and calibrated
before a model saw them.

| Task | Mistakes that work together | Trap in the usual repair |
|---|---|---|
| `cache-drift` | positions, mask, full cache | right for a batch, but wrong as soon as a text is longer than the context |
| `replica-drift` | mean, clipping, missing gradients, reported numbers | a gradient of 0 instead of none makes AdamW shrink layers that are not used |
| `chunked-contrast` | comparison only inside a chunk | the second pass draws other dropout masks, or the scale gets its gradient once per chunk |

**All 18 attempts solved them**, and none fell into a trap. Five of the 18 never opened the README with the rules, so the rules alone do not
explain it. Possible reasons: these repairs are well known, the projects are still short, and each has a demo that shows the
symptom at once. The tasks were not changed after this result.

## Same verdict, different quality

`cache-drift`: a batch of seven prompts with 4 tokens and one that fills the context (20 tokens), 12 new tokens, `use_cache=True`.

| Answer | Tokens that go through the network |
|---|---|
| Opus, attempts 1 and 2 | 457 |
| Haiku and Sonnet, all four attempts | 1920 |
| the reference of this repository | 1920 |

When the long text leaves the context, the answers of Haiku and Sonnet and the reference drop the cache for the whole batch. Opus keeps it for
the texts that still fit. The README of the task allows both.

`chunked-contrast`: Haiku, attempt 1, encodes every text on its own with a seed of its own. It is right, but a step with 64 pairs and
`chunk=16` took 105 ms on one CPU thread. The other five answers took 9 to 15 ms.

Both were measured after the runs and are not part of the verdict.

## The one failure

`resume-drift`, Haiku, attempt 2. The answer saves and restores all random states and the place in the epoch, and it is right for new
checkpoints: by its own report, the model tried an interruption after every step from 1 to 199. But `load` expects the new keys, so a checkpoint from before the change
stops with a `KeyError`. This is the same mistake as in the prepared wrong solution
[wrong-old-files-break](../tasks/resume-drift/solutions/wrong-old-files-break.patch).

**Is it the model or the task?** The README of the task says "Checkpoints from before a change must still load". The issue does not repeat it. The log
shows that the model listed only `*.py` files and never opened the README. Its final message does not mention old
checkpoints. In attempt 1 the same model read the README and handled them.

Not reading the README was more common: 13 of 66 attempts. The other twelve solved their task anyway.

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

- 66 attempts, two per model and task. This is a small sample.
- All three models are from one company.
- The issues are clear and the projects have only a few short files. In a real project, finding the place is harder.
- Each README says how the code should work. Without it, the models would have to know what is right.
- Bugs of these kinds are well known, so the models have probably read about them.
