# Prediction: when a robot program fails, does it say so?

Written 30 December 2026, before the runs described here.

## Question
In [the engineer test](2026-12-28-program-vendor-agents.md) an AI model writes a robot program, and the program then does
the job alone on 25 layouts. 39 programs were scored. 17 of them failed at least one layout, 207 failures in all. In a real
shop a failure that the program announces costs a visit from an operator. A failure it does not announce goes on to the
next machine. How many of the 207 were announced?

## What I already know
I looked at the published verdict files first. 68 of the 207 failures ended with a Python error, and no run that passed
did. The other 139 ended normally. Some of those programs return a text such as "grasp failed", and the published
files do not keep that text. So 139 is an upper limit for the unannounced failures, not the answer.

## The runs
The 17 programs run again, unchanged, on the same 25 layouts: 425 runs, no AI model involved. This time the returned
text is kept.

## How a run is counted
- Announced: the program stopped with an error, or the text it returned says that the job, or a step of it, was not done
  or is in doubt.
- Not announced: the program ended normally and returned nothing, or a text that does not say that.
- What a program only printed is not an announcement. I will count separately how often the robot had reported a safety
  stop to the program before it ended normally.
- A run that passed but was announced as failed is a false alarm.

## Prediction
- 110 to 135 of about 207 failures are not announced.
- At least 14 of the 17 programs have at least one failure they do not announce.
- Fewer than 5 false alarms in the runs that pass.
- The same layouts fail as in the published runs in at least 95 of 100 runs.

## Limits known in advance
- The models were told that the returned text is kept as a report and that nobody acts on it. They were not asked to announce
  failures. The result describes these programs. It does not show what the models would do if asked.
- A few programs that fail on every layout supply most of the failures, so I will give the count per program too.
- No ranking of models: they failed different numbers of times on different jobs.

## Result (30 December 2026)
Everything above is as published before the runs. The study: https://www.ternfieldrobotics.com/research/silent-failures-2026-12

206 of 425 runs failed. 99 were announced (64 errors, 35 returned texts), 107 were not.

1. Slightly wrong. 107 failures were not announced, just under the expected 110 to 135.
2. Right, at the edge. 14 of the 17 programs have at least one.
3. Right. No false alarm in 219 passed runs.
4. Right. 414 of 425 runs ended with the same verdict as the published run (97%).

Found after the prediction: in 63 of the 107 the robot had reported a safety stop to the program, against 4 of the 219 passed runs.
