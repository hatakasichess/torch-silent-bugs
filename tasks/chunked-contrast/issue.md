# The search gets worse when I make `chunk` smaller

We train our search with pairs of a query and its document. A batch of 64 pairs does not fit into memory at once, so `Trainer` works on
`chunk` pairs at a time. It should only be a matter of memory. But the smaller I make `chunk`, the more often the search finds the wrong
document, with the same batches and the same number of steps. The loss even looks better with small chunks.

With `chunk` as large as the batch everything is fine, but that is just what we cannot afford.

Please make the result independent of `chunk`. The memory must stay as small as it is now.
