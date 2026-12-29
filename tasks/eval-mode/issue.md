# Looking at the validation loss changes the training

I wanted a finer validation curve, so I set `eval_every=5` in place of `eval_every=100`. With the same seed I got a different
model, and a worse one: the training loss drops faster and the validation loss is higher at the end. With
`eval_every=0` (no validation at all) I get the best result of the three.

Validation should only look. The trained model must be the same for every value of `eval_every`, both when we train
everything and when we fine-tune with `freeze_encoder=True`.
