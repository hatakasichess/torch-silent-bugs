# The answer to a prompt changes with the other prompts in the batch

We complete event logs with `generate`. A prompt on its own gives a sensible answer. In a batch with longer prompts, the same
prompt gives another answer, and usually a wrong one. The longest prompt of the batch is always fine.

I think that this is not everything. Now and then a prompt on its own also gives different answers with `use_cache=True` and
`use_cache=False`, but I have not found out when. Most of the time they agree.

`use_cache` and the batch are there to save time. They must not change any answer. Please do not simply switch the cache off, without it
our service is too slow.
