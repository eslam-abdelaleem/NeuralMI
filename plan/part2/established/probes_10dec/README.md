# The probes of 10 Dec 2026

The owner asked on 10 Dec 2026 whether the audit of the branch is complete. Four readers on a smaller model then looked for what the audit had not checked. They were stopped before they reported, and they left the scripts of this folder. The audit ran every script again on the same day, at commit `f2a49a2`, and read each output. `6_audit_fixes.md` gives the results in its part "What the audit covers and what it does not". The scripts are as the readers left them, apart from the path of their own folder. They are probes, written fast, and no part of the library.

| Folder | What its scripts check | Outputs of 10 Dec 2026 |
|---|---|---|
| `numbers/` | Estimates against exact values for Gaussian data, with the two estimators that train no network: `mi`, `conditional_mi`, `interaction_information`, the functions over time, `custom_quantity` against the named functions, a planted lag, the pairs of channels and the permutation test without a dependence | `outputs/numbers/` |
| `rows/` | The rows during training, on data whose values are sample numbers: the split and its gap, the move of the rows at each epoch, the chunks of a ladder, the shifts of the permutation test and `equalize_rows` | `outputs/rows/` |
| `matrix/` | Eleven functions with each of their options on plain arrays, on `nmi.Continuous` with a `sample_rate` and on `nmi.Spikes` with a `bin_size`. Each cell checks that the call runs, the rows and the columns of the result, the figure, saving and loading, the seed and the units | `outputs/matrix/cells.txt` has the 499 cells |
| `map/` | Single probes of the reader who mapped the coverage: the encodings of a categorical signal, spikes beside a continuous signal, a grid, the units, `dimensionality` and `coding_precision` | `outputs/map/` |

Run one folder again from the root of the repository with `python plan/part2/established/probes_10dec/run_all.py plan/part2/established/probes_10dec numbers`. The runner writes one text file for each script into `outputs/`. `matrix/over_time.py` and `matrix/others.py` take the kind of signal and the functions as arguments, as in `python plan/part2/established/probes_10dec/matrix/over_time.py plain ais pi cpi te cte mir ie dir`.
