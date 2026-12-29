# Validation says 92%, new machines say otherwise

We trained the fault detector on the recordings of our 40 machines. `val_accuracy` was above 90% with every seed, so we
installed it at a customer with machines that were not in the data. There it is right in about 2 cases out of 3.

The sensors and the machine type are the same, and we checked the labels. It looks like the number that we get
in validation does not mean what we think it means.

I do not expect the model to get better from this. I want `val_accuracy` to tell us the truth before we visit the next
customer.
