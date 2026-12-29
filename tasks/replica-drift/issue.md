# With four replicas the tagger learns something else than with one

We moved the training of our tagger from one replica to four. The batches are the same, the seed is the same, nothing crashes and the
loss goes down. But the loss is not the same as with one replica, and the finished tagger makes more mistakes. The languages with few sentences
suffer most.

My test with two replicas passes: there the weights are equal to those from one replica. So the averaging of the gradients works, and
I do not know where to look. I also saw once that the replicas did not have the same weights at the end of the training.

The number of replicas must not change what is learned. Please find out what is wrong and correct it.
