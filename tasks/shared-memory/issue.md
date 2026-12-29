# Results depend on what ran before

I compare settings with `backtest` on the same array of measurements, one after the other. With `limit=3.0` I get an error of 13.2
if it is the first run, and 0.87 if a run with `limit=2.0` came before it.

I do not trust either number. My colleague builds the windows in a spreadsheet, trains the same small network on them and gets
about 0.8, both times.

There is no randomness that I know of: every run starts from the same seed. Please find out what is going on. A run must
give the same numbers whatever ran before it.
