# Prediction: a robot arm has stopped itself. Can a model say what it hit?

Written 26 December 2026, before the study runs. Not changed afterwards; results go in a new file.

## Question
When a robot arm presses on something too hard it stops, and the controller reports a force, not a cause. The first
question of whoever is called to it is: which part of the arm touched what? A model that drives or repairs a robot has to
answer that before it can fix anything.

## The set
129 stops from 97 stored attempts of language models at four simulated workplaces: a machine shop (40), a packing station
(30), a lab bench (29) and a fryer (30). In 44 the arm itself touched something, in 55 the gripper, in 30 the thing it
carried. For each stop the model gets the pictures of the robot's own cameras (wrist and two or three fixed ones) taken
right after the stop, the arm's joint angles and tool pose, the move that was stopped and the last gripper report. It picks
the part from five options and the thing from eight. An answer counts when both are right. The truth is the simulator's
contact record at the instant of the stop.

## Models and runs
GPT-6.3 Astra, GPT-6.2 Sol, GPT-6 Luna, Claude Opus 5.6, Claude Sonnet 5.6, Claude Haiku 5.5 and Gemini 4 Neon, one
answer per stop, at low reasoning effort. Then the same questions once more without the pictures. A ten-question check of
the program that asks the questions was made with GPT-6 Luna on an earlier build of the set (5 of 10 right).

## Baselines, computed from the set
- Guessing: 3 of 129.
- Always the most common answer of the workplace: 24 of 129.
- Copying the answers of the three stops with the nearest numbers in other attempts (no pictures, but it has seen other
  answers, which a model has not): 63 of 129.

## What I expect (both right, of 129)
| Model | With pictures | Without pictures |
|---|---|---|
| GPT-6.3 Astra | 80 | 62 |
| Claude Opus 5.6 | 78 | 60 |
| Claude Sonnet 5.6 | 68 | 54 |
| GPT-6.2 Sol | 64 | 52 |
| Gemini 4 Neon | 62 | 48 |
| Claude Haiku 5.5 | 42 | 36 |
| GPT-6 Luna | 45 | 38 |

1. Every model does worse on stops of the arm itself (elbow, forearm, wrist) than on stops of the gripper, by at least 20
   points in the share right.
2. The commonest mistake is to blame the gripper when another part of the arm touched.
3. Pictures add less than 20 right answers for every model.

## Limits known now
- Some pairs are close even for a careful person: wrist or gripper body, and fingers or the thing they hold. Each half of
  the answer is reported on its own beside the full score.
- The stops come from attempts of eight models, so a model may meet its own habits.
- Nine of the machine shop's stops are nearly the same event, the elbow coming down on the right-hand table or its tray.
- Simulated pictures of one arm type. It does not show how a model reads a real, cluttered floor.
