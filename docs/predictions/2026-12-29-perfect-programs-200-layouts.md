# Prediction: the programs with a perfect score, on 200 more layouts each

Written 29 December 2026, before any of these runs.

In [the engineer test](2026-12-28-program-vendor-agents.md) a model writes a robot program, then the program works alone
on 25 layouts nobody showed it. 22 of the 39 programs in our published result passed all 25. That does not mean they
never fail. A program that fails one job in ten passes 25 in a row about 7 times in 100, and we picked these 22 because
they passed. A shop that lets a robot work without a person next to it needs to know how often somebody has to come and
help. 25 layouts cannot answer that.

## What we run
- The 22 programs, exactly as the models handed them in: 12 for the blood tube, 6 for the fryer, 4 for the part change.
  They were written by Claude Opus 5.6 and 5.5 (in Claude Code) and by GPT-6.3 Astra, GPT-6.2 Astra and GPT-6.2 Sol (in
  Codex), all at low reasoning effort. No model is called in this study.
- 200 layouts per job that no program and no model has seen: slots 1000 to 1199 of the public split. All programs for a
  job get the same 200. The code of the suite, the job texts and the judges are those of the engineer test (ed4d4d5).
- We run them in blocks of 50, every program once per block. If we have to stop early, the last full block is the end for
  all programs of that job.
- Every failed layout is run two more times with the same program. A run can differ from the one before because the time
  a program spends computing counts as job time.
- As a check of our machine, every program also runs once more on the 25 layouts it passed on the Harbor Hub.

The score is the first run on each of the 200 layouts. The repeats only sort the failures.

## What I expect

| Job | Programs | Passed of all runs |
|---|---|---|
| Load a blood tube | 12 | 98% |
| Fry one batch | 6 | 97% |
| Change the part | 4 | 91% |

1. At most 6 of the 22 programs pass all 200 layouts (70%).
2. At least one program passes fewer than 170 of 200 (75%).
3. More than half of the failed layouts fail again in both repeats: the program cannot handle that layout, it was not bad
   luck (60%).
4. On the 25 layouts they passed on the Hub, at most 5 of the 550 repeated runs fail (80%).

## How the result will be read
For each program we give the passes of 200 with a 95% interval, and the average number of jobs until one fails. We do not
rank the models: they have between 2 and 8 programs in this set, and only perfect ones got in.

## Result (30 December 2026)
Everything above is as published before the runs. The study: https://www.ternfieldrobotics.com/research/perfect-programs-2026-12

| Job | Expected | Passed |
|---|---|---|
| Load a blood tube | 98% | 2,393 of 2,400 (99.7%) |
| Fry one batch | 97% | 1,196 of 1,200 (99.7%) |
| Change the part | 91% | 789 of 800 (98.6%) |

1. Wrong. 16 of the 22 programs passed all 200 layouts, not at most 6.
2. Wrong. The lowest was 194 of 200.
3. Right. 21 of the 22 failed layouts failed again in both repeats.
4. Right. One of the 550 check runs failed. That program had passed all 200 new layouts, and the same layout then passed four more times.
