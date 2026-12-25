# One hour at a milling machine (written 2026-12-25, before any model run)

Question: how many good parts does a language model make in one hour of machine tending, when the clock runs while it thinks?

The job: one robot arm, one milling machine with a door, a vise and a start button, a tray of blanks and a tray for finished parts.
The shift is 60 minutes. The score is the number of good finished parts, with scrap and misplaced parts counted separately.
For scale: our programmed robot makes 10 good parts in the hour. A person at standard work pace would make about 27 by our motion-time estimate.

Runs: code mode, reasoning effort low, GPT-6.3 Astra and Claude Opus 5.6, layouts 0 to 2, one attempt per layout, as far as the budget reaches.

Prediction, good parts per hour:
- Claude Opus 5.6: 7 to 9 (median 8), with 0 or 1 scrapped.
- GPT-6.3 Astra: 8 to 11 parts run, 1 to 3 of them scrapped or misplaced (median 8 good).
- Neither beats the programmed robot's 10 on the mean.
