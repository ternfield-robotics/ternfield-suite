# GPT-6.3 Astra at high reasoning effort on three long jobs (written 2026-12-25, before any of these runs)

Question: does Astra fail long jobs because it thinks little?

Known when this was written, all at reasoning effort low, code mode:

| Job | GPT-6.3 Astra | Claude Opus 5.6 |
|---|---|---|
| Three part changes in a row (shop_run_3) | 1 of 3 | 3 of 3 |
| Four fry batches (fry_four_batches) | 0 of 3 | 1 of 1 |
| Swap a failed drive in a server (rack_swap_drive) | 1 of 3 | 2 of 3 |
| Together | 2 of 9 | 6 of 7 |

The same setting does not mean the same amount of thinking. In the shop and fryer jobs Astra wrote 2,900 to 4,900 output tokens per attempt.
Opus wrote 54,000 to 114,000 in its seven. Astra ended all three fryer attempts with two of the four batches still uncooked, and reported that correctly.

Runs: the same frozen code and the same three layouts per job, one attempt per layout, reasoning effort high in every request.

Prediction: 5 of 9. We call it a real gain at 6 or more, and no clear difference at 3 or fewer.
Second prediction: Astra writes at least five times as many output tokens per attempt as at low.
