# Prediction: the same tilted basket, with the clock running and with the clock stopped

Written 24 December 2026, before any live run. Not changed after the first run; results go in a new file.

## Question
Two recorded GPT-6.3 Astra attempts at frying one batch of nuggets went wrong at the same kind of moment: the basket hung tilted
in the vat with nine of 12 nuggets under the oil. Was the time the model spent thinking what cost the batch from there? The design
was suggested by a reader on X: save the simulation at that moment and go on from it twice, stopping the clock during thinking in one of the two.

## Runs
- Start: the recorded attempt is replayed to the moment above (layout 0: after 20 model replies, 2:06.6 on the job clock; layout 4:
  after 12 replies, 1:19.1). From there the model goes on live, with the same history, tools and limits.
- Arm R: the clock runs while the model thinks, as in all our jobs. Arm S: it stands still while the model thinks.
- Three runs per arm and layout, 12 in all. A judged run is never repeated. A run lost to a technical error is repeated and listed.

## Counted
1. The head start: at the moment all 12 nuggets are under the oil, how many more seconds the longest-fried nugget has had than the
   shortest-fried one. A run that never gets all 12 under counts as over the limit. A batch needs every nugget between 3 and 4
   minutes, so 60 seconds is the most it can take. In the recorded attempts the basket hung half in for 65 and 73 seconds, 49 and 45 of them thinking.
2. Nuggets served that fried for 3 to 4 minutes, and whether the batch was right.

## Readings, fixed now (on count 1, six runs per arm)
- S stays under 60 seconds in at least 5 of 6 and R in at most 2 of 6: the thinking time is what costs the batch at this moment.
- R also stays under 60 seconds in 4 or more of 6: the recorded failures were that attempt's bad luck, and thinking time does not explain them.
- Anything else does not settle it, and we say so.

## Guess
Under 60 seconds: S 6 of 6, R 2 of 6. Batches right: S 4 of 6, R 1 of 6.

## Limits
One model, one job and two starting points, both chosen because they went wrong.
