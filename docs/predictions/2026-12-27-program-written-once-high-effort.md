# Prediction: GPT-6.3 Astra at high reasoning effort as the robotics engineer

Written on 27 December 2026, before any of these sessions.

## Why

In the first two sessions per model, all at low reasoning effort, Claude Opus 5.6 passed 22 and 22 of 25 unseen layouts on the machine part change. GPT-6.3 Astra passed 3 and 0. The programs differ in size. The two from Opus are 30,153 and 24,922 characters long and check their own movements for collisions before making them. The two from Astra are 2,982 and 2,420 characters.

Low effort may be what keeps Astra's programs short. This run tests that.

## Runs

The same writing session as before: 60 replies, 20 trials, five practice layouts, then the finished program alone on layouts 0 to 24. The only change is `reasoning_effort: high`. One session on `shop_change_part` and one on `fry_one_batch`.

## Prediction

| Job | Low effort, sessions 1 and 2 | High effort, predicted |
| --- | --- | --- |
| Machine part change | 3, 0 | 12 |
| Fry one batch | 22, 12 | 23 |

- The part-change program will be longer than 6,000 characters.
- It will still be shorter than either program from Opus.

One session shows what can happen. It cannot show how often.
