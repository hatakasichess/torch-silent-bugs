# Setting the weight of bad measurements to 0 changes nothing

One of our sensors was broken for a week. I set `weight` to 0 for its rows and trained again. The new model is just as bad as the
old one: near the broken sensor it still predicts the broken values. With weight 0.01, or with weight 100 for the good
rows, I get the same picture.

The weights do reach the training loop, I printed them. The loss goes down as always, and the report from `evaluate` looks
the same with and without weights too.
