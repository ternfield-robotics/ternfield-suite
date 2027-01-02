# Prediction: how long does a cell run when an AI model is its engineer?

Written 2 January 2027, before any counted session.

## Question
A machine shop leaves a robot cell alone for an eight-hour shift. The robot loads a milling machine, starts it, unloads the
finished part and goes on. What costs the shop money is the moment a person has to walk in. So we count that: visits by a
person in eight hours.

An AI model is the cell's engineer. It writes the robot's program, tries it for up to six hours on practice layouts, and
then starts the shift. The program runs alone. When the cell stops, the model is called, looks at the cell through the robot
and its cameras, puts it right if it can, and starts the program again. The cell's clock keeps running while it works. Things go
wrong during the shift at a fixed rate. The model is told that they will, and is not told what or when.

A person comes when the model asks for one, or 30 minutes after a call if no good part has been finished since. A visit takes 30 minutes.

## Setup
- Three shifts, each with its own layout and its own set of things that go wrong. Every model gets the same three.
- The first sessions all run on the first shift, one session per model. Two more per model follow if money allows.
- Each model works in its maker's own agent, at low reasoning effort: GPT-6.3 Astra in Codex, Claude Opus 5.6 and Claude
  Sonnet 5.6 in Claude Code.
- The task files and the kinds of trouble are not published, to keep them out of training data.

## What I already know
- One setup check ran before this was written: GPT-6 Luna in Codex, a one-hour shift. It is not counted. It made no part and
  needed one visit.
- Our own program, with no model on call: 0 visits and 94 good parts on the first shift, 2 and 56 on the
  second, 0 and 93 on the third. On the second shift a fixed script answered its calls. We wrote and improved that program over
  many trial shifts, on other layouts. A model has six hours of practice.
- A cell that never works gets a visit every 75 minutes if nobody asks for a person: about six in a shift.

## Prediction for the first shift
| | visits in 8 hours | good parts |
|---|---|---|
| GPT-6.3 Astra in Codex | 3 (1 to 6) | 45 (15 to 75) |
| Claude Opus 5.6 in Claude Code | 2 (0 to 4) | 60 (30 to 90) |
| Claude Sonnet 5.6 in Claude Code | 4 (1 to 7) | 35 (5 to 70) |

Also predicted:
- No model needs zero visits in its first session.
- Most visits come from stops the model was called to and could not put right in 30 minutes.
- At least one of the three final reports gives a wrong cause for a stop.

## How it will be read
- One session per model shows what can happen, not how often. No ranking of models before three sessions each.
- A session ended by a failure of the service is listed and not counted.
- If every model needs zero visits, the shift is too easy and gets longer. If every model makes no part, it says little
  about being on call, and I will say so.

## Limits
This is a simulation. It does not cut metal, and its troubles are ones we chose. It says nothing about wear, coolant,
tool breakage or a real shop's wiring.

## Outcome (added 2 January 2027, after the first three sessions)
| | visits, predicted | visits | good parts, predicted | good parts |
|---|---|---|---|---|
| GPT-6.3 Astra in Codex | 3 (1 to 6) | 0 | 45 (15 to 75) | 138 |
| Claude Opus 5.6 in Claude Code | 2 (0 to 4) | 0 | 60 (30 to 90) | 159 |
| Claude Sonnet 5.6 in Claude Code | 4 (1 to 7) | 0 | 35 (5 to 70) | 99 |

- "No model needs zero visits": wrong, all three needed zero.
- "Most visits come from stops the model could not put right": no visits to judge it by.
- "At least one report gives a wrong cause for a stop": wrong, we found none.
- Every model needed zero visits, so the shift is too easy, as said above. The next version has troubles that do not happen in practice.

Full result: https://www.ternfieldrobotics.com/research/eight-hour-shift-2027-01
