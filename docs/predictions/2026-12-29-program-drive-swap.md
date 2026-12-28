# Prediction: a program that swaps a failed drive in a data hall

Written 28 December 2026, before any model has had a session on this job. It adds a fourth job to
[the engineer test](2026-12-24-program-written-once.md). Rules, limits and scoring are the same: a model writes one
program with at most 60 replies and 20 trials on five practice layouts, then the program runs alone on 25 other layouts.
Reasoning effort is low for every model.

## The job
A storage server in a rack has a failed drive. The program must find the drive whose status light flashes amber, press its
release button, open the handle, pull the carrier out, lay it in the tote for failed drives, take a spare from the cart,
slide it into the same bay the right way up, and close the handle until it latches and the light shows that the drive is
rebuilding. Pulling the wrong drive can cost a customer their data, which is why the job is worth testing.

The position of the rack and the cart, the server's height, the failed bay and the places of the spares change from
layout to layout. This job is not in our public suite. We say so because nobody else can rerun it yet.

## What I already know
- When models drove the arm themselves on 20 December, GPT-6.3 Astra did the swap in 1 of 3 attempts and GPT-6.2 Sol in
  none of 3. Sol brought the spare upside down each time. Claude Opus 5.6 has never seen the job.
- Our own program passes 24 of the 25 layouts, using cameras, arm state and the force sensor only. It takes measurements
  of the drive's face from our own design files, which a model has to find from pictures.
- The results of the first three jobs: Opus 5.6 passed 69 of 75 part changes, Astra 3 and Sol 0.

## What I expect (passes of 25, middle one of three sessions)

| Model | Drive swap |
|---|---|
| Claude Opus 5.6 | 12 |
| GPT-6.3 Astra | 0 |
| GPT-6.2 Sol | 0 |

1. Opus writes at least one program that passes 15 or more layouts (60%).
2. Astra's three programs together pass fewer than 15 of 75 (80%).
3. Finding the failed drive is not what stops the programs. More than half of the failed runs remove the right drive and
   fail later, with the spare (70%).
4. No program pulls out a healthy drive in more than one run in ten (60%).

## How the result will be read
Three sessions per model. All sessions count, except those that end because the connection to a model fails; these are
listed. If a model has fewer than three complete sessions, it is shown without a rank.
