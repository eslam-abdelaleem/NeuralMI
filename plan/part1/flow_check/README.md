# The flow check of 18 Nov 2026

The flow check ran 42 checks through the public calls of `neural_mi`, on the source at commit
`52ab085`. Forty-one passed. The one failure is the fault that step B-15 fixes. Four follow-ups
looked closer at single points, and the last section gives their results.

| File | What it contains |
|---|---|
| `flow_check.py` | The 42 checks. It has no `__main__` guard, so run it with one worker only. |
| `flow_check_results.json` | The outcome of each check, as the script wrote it. |
| `followup.py` | The raw terms of the two routes of transfer entropy, the sign of the lag, the ladder with KSG, and trained estimates. |
| `heldout.py` | Trained estimates over six repeats, on the training rows and on the held-out rows. |

## Group A: Two routes give one number

Each check runs one quantity on two routes with the same seed. "diff" is the difference of the two values.

| Check | Result | Values |
|---|---|---|
| same seed twice | PASS | a=0.007385 b=0.007385 diff=+0.00e+00 |
| estimate vs sweep with one repeat | PASS | estimate=0.007385 sweep=0.007385 diff=+0.00e+00 |
| n_workers 1 vs 2 | PASS | 1 worker=0.006884 2 workers=0.006884 diff=+0.00e+00 |
| rows given vs windows of one sample | PASS | given=0.007385 window=1=0.007385 diff=+0.00e+00 |
| block_mi vs run with a windowed Processing | PASS | block_mi=0.000921 run=0.000921 diff=+0.00e+00 |
| lag at 0 vs estimate, windows of 4 | PASS | lag 0=0.000921 estimate=0.000921 diff=+0.00e+00 |
| grid over window_size vs separate calls | PASS | grid w=2=0.001072 call w=2=0.001072 diff=+0.00e+00 / grid w=4=0.000921 call w=4=0.000921 diff=+0.00e+00 |
| pairwise for one pair vs estimate | PASS | pair (0,1)=0.007385 estimate=0.007385 diff=+0.00e+00 |
| bits vs nats | PASS | bits=0.007385 nats/ln2=0.007385 diff=+0.00e+00 |
| transfer_entropy vs offset_quantity with te_spec | PASS | mode='transfer'=0.000000 offsets=0.000000 diff=+0.00e+00 |
| conditional_transfer_entropy vs offset_quantity | PASS | mode='transfer'=0.000000 offsets=0.000000 diff=+0.00e+00 |
| bidirectional forward value vs one direction | PASS | bidirectional=0.000000 forward only=0.000000 diff=+0.00e+00 |
| mode='conditional' vs offset_quantity at offset 0 | PASS | plan=0.000548 offsets=0.000548 diff=+0.00e+00 |
| interaction_information vs mode=interaction | PASS | function=0.000649 mode=0.000649 diff=+0.00e+00 |
| named function with a list vs separate calls | PASS | list k=1=0.007029 call k=1=0.007029 diff=+0.00e+00 / list k=2=0.002825 call k=2=0.002825 diff=+0.00e+00 |
| save and load | PASS | dataframe equal after load: True |

## Group B: Known answers with KSG, in bits

Each check uses `estimator='ksg'` on a `LatentGaussian` series and compares with `LatentGaussian.exact`. KSG has a bias at this sample size, so the tolerance is loose.

| Check | Result | Values |
|---|---|---|
| run(x, y) | PASS | estimate=0.3042 exact=0.3176 bits |
| instantaneous_mi | PASS | estimate=0.3042 exact=0.3176 bits |
| active_information_storage k=2 | PASS | estimate=0.3515 exact=0.3937 bits |
| predictive_information k=2 | PASS | estimate=0.4060 exact=0.4679 bits |
| cross_predictive_information k=2 | PASS | estimate=0.2832 exact=0.3055 bits |
| block_mi window=2 | PASS | estimate=0.4420 exact=0.4683 bits |
| transfer_entropy x to y | PASS | estimate=0.0000 exact=0.0134 bits |
| transfer_entropy y to x (arguments swapped) | PASS | estimate=0.0432 exact=0.0335 bits |
| transfer_entropy bidirectional, reverse column | PASS | estimate=0.0432 exact=0.0335 bits |
| conditional_transfer_entropy | PASS | estimate=0.0110 exact=0.0175 bits |
| instantaneous_exchange k=2 | PASS | estimate=0.0702 exact=0.0698 bits |
| directed_information_rate k=2 | PASS | estimate=0.0668 exact=0.0832 bits |
| mi_rate h=2 half_width=1 | PASS | estimate=0.0990 exact=0.0996 bits |
| mode='conditional' | PASS | estimate=0.3294 exact=0.3369 bits |
| mode='interaction' | PASS | estimate=0.0145 exact=0.0193 bits |
| mode='lag' sign of the lag | PASS | got -2:0.162 -1:0.230 +0:0.304 +1:0.238 +2:0.169 / exact if y later -2:0.192 -1:0.245 +0:0.318 +1:0.245 +2:0.192 / matches: ['y later by lag', 'x later by lag'] |
| mode='pairwise' map | PASS | (x,y) 0.304/0.318 (x,w) 0.215/0.238 (y,w) 0.035/0.019 |

## Group C: Nulls

Each check runs a quantity whose exact value is zero, or compares two values that must be equal.

| Check | Result | Values |
|---|---|---|
| independent signals give about zero | PASS | MI=0.0015 bits |
| transfer entropy between independent series | PASS | TE=0.0242 bits |
| conditioning on an independent signal changes nothing | PASS | I(X;Y)=0.3042 I(X;Y/W)=0.3196 bits |
| interaction with an independent signal is about zero | PASS | II=0.0299 bits |

## Group D: Calls that only have to run

These calls were checked only for running to the end and for returning a table.

| Check | Result | Values |
|---|---|---|
| mode='rigorous' runs | PASS | mi_mean=nan |
| rigorous on a difference quantity runs | PASS | mi_mean=nan |
| mode='dimensionality' runs | PASS | rows=3 |
| permutation test runs | PASS | p_value=0.25 |
| summary and plot of every kind of result | FAIL | estimate_ksg.plot ValueError: This result holds no training history to draw. Each repeat records 'test_mi_hist |

## Follow-ups

1. The two routes of transfer entropy agree term by term. `transfer_entropy` reported
   `i_xypast_yfuture=0.001002` and `i_ypast_yfuture=0.001309`. `offset_quantity` with `te_spec`
   reported `mi_xw_y=0.001002` and `mi_w_y=0.001309`. Both gave the raw difference -0.000307.
2. The sign of the lag matches `reference/USING.md`. On a pair in which Y follows X by 3 rows,
   `mode='lag'` peaks at lag +3.
3. The ladder with KSG gave 0.2991, 0.3313 and 0.0391 bits for a plain MI, a conditional MI and
   a transfer entropy. The exact values are 0.3176, 0.3369 and 0.0335 bits.
4. Trained estimates over six repeats on independent rows gave a mean of 0.317 bits on the
   training rows, against an exact value of 0.318 bits. The mean on the held-out rows was 0.330
   bits with a random split and 0.318 bits with a blocked split. On an autocorrelated series the
   means were 0.290 bits on the training rows and 0.270 bits on the held-out rows.

## What the flow check did not cover

The flow check used continuous data only. It did not cover spike or categorical data with known
answers, `mode='precision'`, rows that shift, decoders or a GPU. For those the evidence is the
test suite and the audits in `plan/evidence/`.
