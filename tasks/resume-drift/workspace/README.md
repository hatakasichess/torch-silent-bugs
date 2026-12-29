# denoiser

Trains a small network to repair damaged signals. Made to run on machines that can be taken away at any moment.

- `model.py`: the network, with dropout
- `trainer.py`: `Trainer` with `train`, `save` and `load`
- `run.py`: `python run.py` compares a run with and without an interruption
- `tests/`: `python -m pytest tests`

## How it is used

```python
trainer = Trainer(make_model(), signals, Config())
if checkpoint.exists():
    trainer.load(checkpoint)
while trainer.step < total:
    trainer.train(min(trainer.step + 50, total))
    trainer.save(checkpoint)
```

`train(until)` trains until `trainer.step == until`. In every epoch each signal is used once, in a new random order. An epoch can end in
the middle of a call, and a checkpoint can be saved in the middle of an epoch.

## What must stay

- Results of runs without interruption are compared with old reports. For a given seed they must not change.
- Checkpoints from before a change must still load. They have the keys `model`, `optimizer` and `step`. What they do not
  contain cannot be restored, so such a run simply continues as well as it can.
- Other scripts use `Trainer(model, signals, config)`, `train`, `save`, `load`, `model`, `optimizer`, `step` and the weight names.
