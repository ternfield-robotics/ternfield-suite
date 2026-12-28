# Models write the robot's program: the releases before the current ones, prediction

Written on 28 December 2026, before any of these sessions was started.

GPT-6.2 Astra in Codex and Claude Opus 5.5 in Claude Code do the three public jobs at
https://hub.harborframework.com/datasets/ternfield/robot-programs, three sessions per model and job, at low reasoning effort.
They are compared with the current releases, GPT-6.3 Astra and Claude Opus 5.6, in the same agents at the same versions
(Codex 0.180.0, Claude Code 2.1.358). Those sessions are described in [an earlier prediction](2026-12-28-program-vendor-agents.md).

What I had seen: single sessions of both older models in [our own harness](2026-12-28-program-written-once-result.md). GPT-6.2
Astra passed 22, 0 and 0 of 25 on tube, part change and fry job, Opus 5.5 passed 13, 0 and 0. We now know that harness held
models back. Of the current releases in the vendors' agents, GPT-6.3 Astra has passed 25, 25, 25 (tube), 16, 13, 25 (part change)
and 25, 25, 17 (fry). Opus 5.6 has passed every layout in the five sessions that have finished.

I expect the median of three sessions, of 25:

| | Load one tube | Change the part | Fry one batch |
|---|---|---|---|
| GPT-6.2 Astra | 25 | 6 | 18 |
| Claude Opus 5.5 | 24 | 12 | 20 |

Reading rule, fixed in advance: I call a newer release better on a job only if all three of its sessions pass at least as many
layouts as the best session of the older one, or if its total over three sessions is higher by 25 or more of 75. Anything less is
reported as undecided.
