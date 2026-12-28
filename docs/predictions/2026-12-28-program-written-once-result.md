# Models write the robot's program: results (sessions of 26 to 28 December 2026)

**Correction, 28 December 2026. Do not read this table as a ranking of the models.** All of these sessions ran in our own
harness. After publication GPT-6.3 Astra did the part change once in Codex, at Codex's default reasoning effort, and its program
passed 25 of 25. Here its three programs passed 3, 0 and 0. GPT-6.2 Sol's fry program passed 24 of 25 in Codex and 0, 0 and 0 here.
The test is being repeated in the vendors' own agents: [prediction](2026-12-28-program-vendor-agents.md).

Predictions: [Astra and Sol](2026-12-24-program-written-once.md), [Opus 5.6](2026-12-26-program-written-once-opus.md),
[six more models](2026-12-26-program-written-once-more-models.md), [high effort](2026-12-27-program-written-once-high-effort.md).
Every session and every run: https://www.ternfieldrobotics.com/research/robot-programs-2026-12

Passes of 25 new layouts per program. Predicted value in brackets. Low reasoning effort unless marked.

| Model | Sessions per job | Load one tube | Change the part | Fry one batch |
|---|---|---|---|---|
| Claude Opus 5.6 | 3 | 25, 25, 25 (24) | 22, 22, 25 (17) | 25, 25, 25 (15) |
| GPT-6.3 Astra | 3 | 25, 25, 25 (21) | 3, 0, 0 (12) | 22, 12, 5 (13) |
| GPT-6.2 Sol | 3 | 0, 15, 25 (17) | 0, 0, 0 (3) | 0, 0, 0 (4) |
| GPT-6.3 Astra, high effort | 1 | not run | 0 (12) | 25 (23) |
| Claude Sonnet 5.6 | 1 | 25 (20) | 1 (9) | 25 (8) |
| GPT-6.2 Astra | 1 | 22 (20) | 0 (8) | 0 (9) |
| Gemini 4 Neon | 1 | 20 (17) | 0 (4) | 0 (6) |
| Claude Opus 5.5 | 1 | 13 (22) | 0 (12) | 0 (11) |
| Claude Haiku 5.5 | 1 | 0 (5) | 0 (0) | 0 (0) |
| GPT-6 Luna | 1 | 0 (5) | 0 (0) | 0 (1) |

## Against the predictions

- Opus 5.6 above Astra on the part change and the fry job: right.
- All of the first three models at 15 or more on the tube: wrong. Sol's first program passed none.
- A session on the part change or the fry job costs Opus $8 to $18: wrong. They cost $1.60 to $4.93.
- Astra at high effort writes a part-change program of more than 6,000 characters: wrong. It has 3,716, and passed none.
- The newer release passes more in both pairs: right for the first session of each model. The older two have one session each,
  so this is not settled. Sessions 2 and 3 follow.
- Neither small model passes 5 of 25 on the part change: right.
- A mid-priced model writes a tube program that passes 24 or 25 for less than $2: right. Sonnet 5.6 did it for $0.87.

Two sessions of Opus 5.6 on the part change ended when the connection to the model failed. They were repeated and are not counted.
