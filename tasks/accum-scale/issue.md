# `accumulate` changes the result

I train the tagger on a small machine, so I use `batch_size=8, accumulate=4`. My colleague has more memory and uses
`batch_size=32, accumulate=1`. Everything else is the same: data, seed, learning rate.

We expected the same model, but we do not get it. The two loss curves drift apart from the first updates, and at the end
the models give different tags to the same words. Nothing crashes, both losses go down and both models look good, so
it took us a while to notice.

Please make accumulation do what the README says.
