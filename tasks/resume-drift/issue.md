# A run that was interrupted ends with another model

Our cluster stops jobs at any moment. The job saves a checkpoint from time to time and continues from it later. No error, and
the loss looks reasonable. But the final model is never the one that I get from the same seed without an interruption.

I also counted how often every example was used. In an epoch with an interruption, some examples come twice and
others not at all.

A run must end with exactly the same weights, wherever and however often it was interrupted.
