# The score of a message depends on its neighbours

We score support messages for urgency, in batches. The same message gets a different score when it is scored alone, or
in a batch with other messages. The difference is not rounding: 0.95 alone and 0.15 next to longer messages.

Training looks normal and the validation accuracy is acceptable, so nobody noticed until a customer asked why the same
text was urgent on Monday and not on Tuesday.

A message must get the same score whatever else is in the batch. Models that we have already trained must still load, and
a message that is scored alone must keep the score that it has now.
