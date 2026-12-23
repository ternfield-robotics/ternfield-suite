# Prediction: does the simulated ranking match a real robot arm?

Written on 23 December 2026, before any of the attempts marked "to run". This file is not edited after the first
of them; the result goes in a new file next to it.

## The question

RoboColosseum rates systems from trials on real robots (https://robocolosseum.ai/leaderboard, Open track). Five
language models with a rating on its single Franka arm are, or can be, on the Ternfield job panel. If the panel
says something about real arms, it should put these five in about the same order.

## The two sides

Real arm: RoboColosseum, Open track, Franka, read on 23 December 2026. Simulation: attempts passed on the six
shortest jobs of the panel, code mode, public layouts 0 to 4, one attempt per layout, task version 3.

| model | rating on the real arm | whole instruction done, real arm | simulation, known today | to run |
|---|---|---|---|---|
| GPT-6.3 Astra | 1953 | 88 of 153 | 30 of 30 | none |
| Gemini 4 Neon | 1868 | 88 of 198 | 27 of 30 | none |
| Claude Fable 5.2 | 1745 | 94 of 336 | 11 of 15 on three jobs | the other three jobs |
| GPT-6.2 Astra | 1656 | 39 of 194 | none | all six jobs |
| Claude Opus 5.5 | 1609 | 17 of 206 | none | all six jobs |

The six jobs: `shop_press_start`, `lab_load_one`, `fry_drop_basket`, `shop_open_door`, `shop_unload`, `pick_one`.

## The prediction

If the panel ranks models as the real arm does, attempts passed come out in this order:

GPT-6.3 Astra, Gemini 4 Neon, Claude Fable 5.2, GPT-6.2 Astra, Claude Opus 5.5.

## How it is decided

- Five models make ten pairs. A pair agrees when the model with the higher real rating has more passes in
  simulation. A tie counts as half.
- 8 or more of 10: the order agrees. 5 to 7.5: unclear. Under 5: it does not agree. A random order of five models
  reaches 8 or more about one time in nine, so agreement here is weak evidence and will be reported as such.
- The pass counts, Kendall's tau and a plot of the two sides are published whatever they show.
- The panel's stop rule applies: a model with no pass on two jobs in a row gets no longer job. Jobs it does not
  reach count as not passed.
- Attempts lost to an infrastructure fault are run again. Every counted attempt is replayed and reviewed first, as
  for the leaderboard.

## Our own guess

Seven or eight of ten. We expect Claude Opus 5.5 last, and GPT-6.2 Astra above Claude Fable 5.2, against the real
arm.

## What this cannot show

The tasks, the harness and the arm differ on the two sides. RoboColosseum's robots wait while a model thinks and
its evaluators write a new instruction for each trial; our clock runs and our jobs are fixed. A match says that both
measure something in common. It does not say that a pass rate here is a pass rate on a real arm. On RoboColosseum's
two-arm robot the same models come in another order, so nothing here carries over to two-arm work.
