# Prediction: a program written once against the same model working live

Written 24 December 2026, before either model had a session. Not changed after the first session; results go in a new file.

## Question
On the same three jobs, does a program that a model wrote and tested beforehand pass as often as the same model
working live, and after how many jobs is it cheaper?

## Setup
- Writing: one conversation, at most 60 replies and 20 trials, on practice layouts 30 to 34. The model sees each
  trial's verdict and pictures. Its thinking time does not count.
- A session also ends when it has cost $18 (GPT-6.3 Astra) or $8 (GPT-6.2 Sol).
- First round: one session per model and job, on 26 December. The code for writing and running such programs is
  tested with a small model that is not part of the study and joins this repository with the result.
- Scoring: the program runs alone on layouts 0 to 24. No model is called. The job clock runs.
- Live comparison: the same model in code mode, already run on layouts 0 to 4.

Live results so far (code mode, layouts 0 to 4):

| Job | GPT-6.3 Astra | cost per attempt | GPT-6.2 Sol | cost per attempt |
|---|---|---|---|---|
| Load one tube | 5 of 5 | $0.39 | 5 of 5 | $0.05 |
| Change the part | 2 of 5 | $2.86 | 0 of 5 | $1.63 |
| Fry one batch | 3 of 5 | $3.57 | 0 of 5 | $0.65 |

## What I expect (passes of 25 layouts, one program each)

| Job | GPT-6.3 Astra | GPT-6.2 Sol |
|---|---|---|
| Load one tube | 21 (range 15 to 25) | 17 (8 to 25) |
| Change the part | 12 (2 to 20) | 3 (0 to 10) |
| Fry one batch | 13 (3 to 21) | 4 (0 to 12) |

1. On the tube, live work passes at least as often as the program. Here the model's eyes help and time does not hurt.
2. On the fry job the program is at least level with live work: the program does not think while the food cooks. In the
   clock study, stopping the clock did not raise code mode's passes (3 of 5 running, 2 of 5 stopped), so the gain, if
   any, comes from testing beforehand and not from saved seconds.
3. The program that failed on one layout fails again on every rerun of it, and its misses share one cause. I expect one
   cause to explain at least half of a program's misses.
4. A session costs $5 to $15 with Astra. If so, a program pays for itself after 2 to 5 jobs on part changes and frying,
   and after 13 to 40 on the tube.

## How the result will be read
- One session gives one program. Twenty-five layouts say how good that program is, not how good the model is at writing
  programs. A statement about a model needs at least three sessions on the job.
- "Passes more often" is said only when the 95% intervals of the two pass rates do not overlap. With 5 live attempts
  that takes a large gap, so the live arm is extended first if a comparison is close and matters.
- Sessions that end by the cost limit count with the program as it stood. Sessions ended by an API failure are listed and
  not counted.
- What this cannot say: the practice layouts come from the same simulator as the scored ones. A real programmer tests on
  the real station; a program tested in simulation also has to survive the step to the real robot.
