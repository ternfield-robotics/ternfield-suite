# GPT-6.2 Sol at high reasoning effort (written 2026-12-25, before any of these runs)

Question: does the leaderboard, which runs every model at the gateway's default (close to low effort for Sol), understate GPT-6.2 Sol?

Known when this was written: at high effort Sol passed fry_one_batch on 2 of 4 layouts (0 of 10 at the default). No other job has been run.

Runs: same frozen code, code mode, layouts 0-4, one attempt per layout, reasoning effort high in every request.
Jobs, chosen because Sol misses some of them at the default: shop_open_door (3 of 5 at the default), pick_one (4), shop_unload (4),
fry_drop_basket (3), fridge_open_hold (3), shop_change_part (0). Together 17 of 30. Order as listed, until the day's budget ends.

Prediction: 23 of 30, with the gain mainly in fridge_open_hold, fry_drop_basket and shop_change_part (1 or 2 of 5).
The board understates Sol if high effort passes at least 6 more than the default on the same jobs. At 3 or fewer we call it no clear difference.
Second prediction: an attempt takes at least twice as long on the job clock, and no attempt that passed at the default runs out of time at high effort.

Selection: the jobs were picked for their misses at the default, so some gain is expected by chance alone. Only a repeat of the default on the same
jobs can tell how much; if the gain is 6 or more we run that repeat before publishing.

Correction, same day and before the runs: "the default" in this file is reasoning effort low. The gateway sends low when a request names no effort.
