# One hour at a milling machine: result (runs of 2026-12-25, written 2026-12-26)

The prediction is in [2026-12-25-one-hour-shift.md](2026-12-25-one-hour-shift.md). Every cut is in [2026-12-25-one-hour-shift-cuts.csv](2026-12-25-one-hour-shift-cuts.csv).

| Model | Layout 0 | Layout 1 | Layout 2 | Mean | Scrap |
|---|---|---|---|---|---|
| Claude Opus 5.6 | 14 | 0 | 16 | 10.0 | 0 of 30 cuts |
| GPT-6.3 Astra | 14 | 15 | 9 | 12.7 | 6 of 48 cuts |
| Our program | | | | 10 | |

Against the prediction:

- Good parts, median 8 for each model: too low. The medians were 14 and 14.
- Claude Opus 5.6, 0 or 1 scrapped: right.
- GPT-6.3 Astra, 8 to 11 parts run: too low, it ran 16 in every hour. 1 to 3 scrapped or misplaced: right for two hours (2 and 1). In the third it was 7.
- Neither beats the program's 10 on the mean: right for Claude Opus 5.6, which averaged exactly 10. Wrong for GPT-6.3 Astra.

Claude Opus 5.6 made no parts on layout 1 because the arm hit the emergency stop at 652 seconds, before the first cut. In the simulation nothing releases that button, and the job text does not say so. The hour counts as zero.

Four of the six hours used all 16 blanks. The next version of the job needs a longer supply and an emergency stop that can be released.

The page with the chart and a film of the third hour: https://www.ternfieldrobotics.com/research/one-hour-shift-2026-12
