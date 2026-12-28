# Models write the robot's program, in the vendors' own agents: prediction

Written on 28 December 2026, after the sessions were started and before any of them had finished.

The task is the public one at https://hub.harborframework.com/datasets/ternfield/robot-programs: load one tube, change the
part, fry one batch. A session writes one program with up to 20 trials on five practice layouts. The program then runs alone on
25 layouts the model has not seen.

GPT-6.3 Astra and GPT-6.2 Sol work in Codex, Claude Opus 5.6 in Claude Code. Reasoning effort is set to low for all three.
Three sessions per model and job.

What I had seen before writing this: the results in [our own harness](2026-12-28-program-written-once-result.md), and Codex
sessions at its default effort. Those gave Astra 25 of 25 on the part change (one session), and Sol 25, 21, 19 and 25 on the
tube, 24 on the fry job and 0 on the part change (one session each).

I expect:

- Opus 5.6: 22 or more of 25 in every session on every job.
- Astra on the part change: a median of 20 or more. In our harness the median was 0.
- Sol on the part change: 0 to 10 in every session.

How I will read it, fixed in advance:

- Sol on the fry job at low effort: if the first two sessions pass 15 or more each, the harness explains the difference from our
  0, 0 and 0. If both pass 5 or fewer, reasoning effort does. Anything else leaves it open.
- A session that ends through a failure of the service is listed and not counted.
- A result is a result of a model in an agent, and is reported with the name of the agent.
