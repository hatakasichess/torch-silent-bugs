# `accumulate` changes the result

I train the tagger on a small machine, so I use `batch_size=8, accumulate=4`. My colleague has more memory and uses
`batch_size=32, accumulate=1`. Everything else is the same: data, seed, learning rate.

We expected the same model, but we do not get it. Mine is worse every time, mostly on long sentences, and the
two loss curves drift apart from the first updates. Nothing crashes and both losses go down, so it took us a while to
notice.

Please make accumulation do what the README says.
