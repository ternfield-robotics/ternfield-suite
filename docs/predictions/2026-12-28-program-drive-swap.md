# Models write the program for a data-hall drive swap: prediction

Written on 28 December 2026, before any session on this job in the vendors' own agents was started.

The job is a private one: neither its code nor its layouts are published, so no model can have seen them. A robot arm replaces a
failed drive in a server rack and puts the old one away. A session is set up as in the [public engineer tasks](2026-12-28-program-vendor-agents.md):
the model writes one program, with up to 20 trials on five practice layouts, and the program then runs alone on 25 other layouts.

GPT-6.3 Astra and GPT-6.2 Sol work in Codex, Claude Opus 5.6 in Claude Code. Reasoning effort is set to low. Three sessions per model.

What I have seen before writing this:

- Our own program for this job passed 24 of 25 on the same layouts.
- Driving the arm itself in our own harness, Astra passed 1 of 3 attempts at this job and Sol 0 of 3.
- One session with a small model, to test the setup.
- On the three public jobs in the same agents, Opus passed 221 of 225, Astra 196 and Sol 150.

I expect:

- Opus 5.6: a median of 15 or more of 25, and not 25 in all three sessions.
- Astra: a median between 5 and 20.
- Sol: a median of 5 or less.

How I will read it, fixed in advance:

- Model A is better than model B on this job only if all three of A's sessions pass at least as many as B's best, or if A's total is
  higher by 25 of 75 or more. Otherwise it is undecided.
- A session that ends through a failure of the service or of our simulator is listed and not counted. It is run again.
- A session run only to check the setup is not counted, and is named as such before its score is known.
