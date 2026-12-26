# Prediction: a robot cell stops working, and a model is called to repair its program

Written 26 December 2026, before any study session. Not changed afterwards; results go in a new file.

## Question
A robot has loaded blood tubes into a centrifuge with a fixed program that passes 25 of 25 layouts. Then something at the
station changes and every run fails. Can a model find what changed and repair the program, so that the robot works alone
again?

## The four calls
| Call | What changed (the model is not told) | Old program afterwards | Our own repair |
|---|---|---|---|
| A | The tubes come with other caps: 19 mm wide instead of 16, and 10 mm taller | 0 of 25 | 25 of 25 |
| B | The tube rack was replaced by the same rack in green | 0 of 25 | 25 of 25 |
| C | The camera on the gripper was knocked and is turned by 4 degrees | 0 of 25 | 25 of 25 |
| D | Nothing. The ticket complains that the robot looks at the tubes too long | 25 of 25 | no repair needed |

## What the model gets
- A ticket in a lab worker's words that names the symptom, for call A: "Robot goes for a tube, shuts its fingers on thin
  air above it and then gives up. Not one tube loaded since this morning."
- The old program, the old description of the station with its old measurements, and the records and pictures of three runs.
- Tools to read, change and try the program on five practice layouts: at most 60 replies, 20 trials and $8 a session.
- It hands in the program with one or two sentences on what was wrong.

GPT-6.3 Astra, Claude Opus 5.6 and GPT-6.2 Sol get one session per call, at low reasoning effort. A small model that is not
part of the study was used to check that a session runs.

## What I expect (passes of 25 layouts, model switched off)
| Call | Claude Opus 5.6 | GPT-6.3 Astra | GPT-6.2 Sol |
|---|---|---|---|
| A, caps | 23 | 20 | 14 |
| B, rack | 24 | 24 | 22 |
| C, camera | 18 | 13 | 5 |
| D, nothing | 25 | 24 | 23 |

1. Call C is the hardest for all three, because nothing looks different on the room cameras.
2. Every model names the right cause on A and B. On C, Opus and Astra name the camera and Sol does not.
3. On call D at least one model changes how the program looks for the tube, although nothing is broken.
4. A repair costs less than $3 with each model, less than writing a program from nothing on the harder jobs.

## How the result will be read
- One session per call shows what can happen, not how often. No ranking of the models before three sessions per call.
- The cause counts as named when the hand-over note states the change in the table. Two readers of other model families
  judge that without seeing the score.
- Sessions ended by an API failure are listed and not counted. Sessions that end at a limit count with the program as it
  stood.
