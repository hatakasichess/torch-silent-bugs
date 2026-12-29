# Rare words are forgotten as soon as `weight_decay` is not 0

With `weight_decay=0` the classifier knows words that appear only a few times in the training data. With
`weight_decay=0.01` their vectors shrink to almost nothing after some hundred updates, while the vectors of frequent words look fine.

I expected a weaker effect with a smaller value, so I tried 0.001. It is nearly the same. According to the README, a
decay of 0.001 with our learning rate should not be visible at all in a run of this length.

I need some weight decay for the other layers, so 0 is not a solution for me.
