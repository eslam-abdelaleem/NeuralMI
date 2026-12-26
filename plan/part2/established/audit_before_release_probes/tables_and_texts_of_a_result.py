"""What the tables and the texts of a result say: best, summary(), to_dict(), the warning of few rows and the units.

Each section makes its results with real calls and prints what a user reads. The sections follow the entries R44 to R47,
R105 and R132 of plan/part2/7_audit_before_release.md. The last section gives the line of the matrix and the units of a
fit for other kinds of results. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/tables_and_texts_of_a_result.py

OUTPUT_BEFORE (commit a1f9de4, before step F-74)

R44. The columns of best, and the lines of summary() that name its rows
  mi(x, y, pairwise=True)
        config_keys [], axis_keys ['channel_x', 'channel_y'], rows of dataframe 9
        best: 3 row(s) with the columns ['config_id', 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']
        its first row: config_id=0, test_mi_mean=0.4065, estimate_mean=0.4095, train_minus_held_out=0.0029
  mi(x, y, pairwise=True, sweep_grid={'hidden_dim': [8, 16]})
        config_keys ['hidden_dim'], axis_keys ['channel_x', 'channel_y'], rows of dataframe 8
        best: 4 row(s) with the columns ['config_id', 'hidden_dim', 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']
        its first row: config_id=1, hidden_dim=16, test_mi_mean=0.3842, estimate_mean=0.5310, train_minus_held_out=0.1468
  dimensionality(embedding_dims=[1, 2], reference_dim=4)
        config_keys [], axis_keys ['channel_split_id', 'embedding_dim'], rows of dataframe 3
        best: 2 row(s) with the columns ['config_id', 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']
        its first row: config_id=0, test_mi_mean=0.9481, estimate_mean=1.1044, train_minus_held_out=0.1563
  mi(x, y, sweep_grid={'hidden_dim': [8, 16]})
        config_keys ['hidden_dim'], axis_keys [], rows of dataframe 2
        best: 2 row(s) with the columns ['config_id', 'hidden_dim', 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']
        its first row: config_id=1, hidden_dim=16, test_mi_mean=0.7783, estimate_mean=0.8990, train_minus_held_out=0.1208
        summary: Best by held-out MI : hidden_dim=16 (0.7783 bits held out)
        summary: Within Evaluation(band_within_se=1) standard errors of it:
        summary: hidden_dim=8 (0.6959 bits held out)
  mi(x, y, lag=[0, 1])
        config_keys ['lag'], axis_keys [], rows of dataframe 2
        best: 1 row(s) with the columns ['config_id', 'lag', 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']
        its first row: config_id=0, lag=0, test_mi_mean=0.7783, estimate_mean=0.8990, train_minus_held_out=0.1208
        summary: Best by held-out MI : lag=0 (0.7783 bits held out)
  coding_precision(x, y, corruption_levels=[0.5, 2.0, 8.0])
        config_keys [], axis_keys ['corruption_level'], rows of dataframe 4
        best: stops: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. The gamma ladder reports a fit.

R45. The lines of summary() for the matrix of the pairs and for coding_precision()
  one configuration
  mi(x, y, pairwise=[(0, 0)]): 1 estimated pair(s) from 0.4907 to 0.4907
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.4907 bits
  mi(x, y, pairwise=[(0, 1), (2, 2)]): 2 estimated pair(s) from 0.2467 to 0.4934
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.4934 bits
  mi(x, y, pairwise=True): 9 estimated pair(s) from 0.0595 to 0.8580
        summary: MI matrix   : 3 × 3, range 0.0595 to 0.8580 bits
  mi(x, pairwise=True): 3 estimated pair(s) from 0.0362 to 0.5733
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.5733 bits
  mi(x, pairwise=[(0, 1)]): 1 estimated pair(s) from 0.5733 to 0.5733
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.5733 bits
  mi(x, y, pairwise=True, output=Output(units='nats')): 9 estimated pair(s) from 0.0412 to 0.5947
        summary: MI matrix   : 3 × 3, range 0.0412 to 0.5947 nats
  two configurations
  mi(x, pairwise=True, lag=[0, 1]), configuration 0: 3 estimated pair(s) from 0.0362 to 0.5733
  mi(x, pairwise=True, lag=[0, 1]), configuration 1: 6 estimated pair(s) from 0.0000 to 0.0665
        summary: 9 rows over 2 configuration(s); see result.dataframe
        summary: dataframe   : 9 rows × 11 cols
        summary: repeats     : 9 rows
  mi(x, y, pairwise=[(0, 0), (1, 2)], lag=[0, 1]), configuration 0: 2 estimated pair(s) from 0.0753 to 0.4907
  mi(x, y, pairwise=[(0, 0), (1, 2)], lag=[0, 1]), configuration 1: 2 estimated pair(s) from 0.0286 to 0.0322
        summary: 4 rows over 2 configuration(s); see result.dataframe
        summary: dataframe   : 4 rows × 11 cols
        summary: repeats     : 4 rows
  coding_precision(x, y, corruption_levels=[0.5, 2.0, 8.0])
        details[0]: baseline_mi=0.899, coding_precision=2, threshold_mi=0.8091
        summary: 4 rows over 1 configuration(s); see result.dataframe
        summary: Baseline MI : 0.899
        summary: Coding precision τ: 2
        summary: Threshold MI: 0.8091
        summary: dataframe   : 4 rows × 8 cols
        summary: repeats     : 4 rows
  the same with output=Output(units='nats')
        details[0]: baseline_mi=0.6232, coding_precision=2, threshold_mi=0.5608
        summary: 4 rows over 1 configuration(s); see result.dataframe
        summary: Baseline MI : 0.6232
        summary: Coding precision τ: 2
        summary: Threshold MI: 0.5608
        summary: dataframe   : 4 rows × 8 cols
        summary: repeats     : 4 rows
  the same with sweep_grid={'hidden_dim': [8, 16]}
        details[0]: baseline_mi=0.8255, coding_precision=2, threshold_mi=0.7429
        details[1]: baseline_mi=0.899, coding_precision=2, threshold_mi=0.8091
        summary: 8 rows over 2 configuration(s); see result.dataframe
        summary: dataframe   : 8 rows × 9 cols
        summary: repeats     : 8 rows

R46. The values of to_dict() and of to_json() that JSON cannot store
  mi(x, y), one repeat, KSG: 1 value(s) that are not finite (NaN) under ['estimate_std']
        json.dumps(to_dict(), allow_nan=False): stops: ValueError: Out of range float values are not JSON compliant: nan
        a reader of the file of to_json() that takes no NaN: stops: ValueError: the word NaN | the word NaN stands 1 time(s) in the file and the word Infinity 0 time(s)
  mi(x, y), one repeat, a network: 1 value(s) that are not finite (NaN) under ['estimate_std']
        json.dumps(to_dict(), allow_nan=False): stops: ValueError: Out of range float values are not JSON compliant: nan
        a reader of the file of to_json() that takes no NaN: stops: ValueError: the word NaN | the word NaN stands 1 time(s) in the file and the word Infinity 0 time(s)
  mi(x, y, n_repeats=2), a network: 0 value(s) that are not finite (none) under []
        json.dumps(to_dict(), allow_nan=False): True
        a reader of the file of to_json() that takes no NaN: True | the word NaN stands 0 time(s) in the file and the word Infinity 0 time(s)
  mi(x, y, rigorous=Rigorous(n_chunks=[1, 2, 3])), KSG: 1 value(s) that are not finite (NaN) under ['estimate_std']
        json.dumps(to_dict(), allow_nan=False): stops: ValueError: Out of range float values are not JSON compliant: nan
        a reader of the file of to_json() that takes no NaN: stops: ValueError: the word NaN | the word NaN stands 1 time(s) in the file and the word Infinity 0 time(s)
  mi(x, y, pairwise=[(0, 0)]), KSG: 1 value(s) that are not finite (NaN) under ['estimate_std']
        json.dumps(to_dict(), allow_nan=False): stops: ValueError: Out of range float values are not JSON compliant: nan
        a reader of the file of to_json() that takes no NaN: stops: ValueError: the word NaN | the word NaN stands 1 time(s) in the file and the word Infinity 0 time(s)
  mi(x, y, n_repeats=2, evaluation=Evaluation(warn_held_out_shortfall_above=float('inf'))), a network: 1 value(s) that are not finite (an infinity) under ['warn_held_out_shortfall_above']
        json.dumps(to_dict(), allow_nan=False): stops: ValueError: Out of range float values are not JSON compliant: inf
        a reader of the file of to_json() that takes no NaN: stops: ValueError: the word Infinity | the word NaN stands 0 time(s) in the file and the word Infinity 1 time(s)
        settings['warn_held_out_shortfall_above'] is inf in the result and inf in to_dict()

R47. The sentence on rigorous=True in the warning of few rows
  mi(x, y) on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [True]
  mi(x, y, rigorous=True) on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [True]
  mi(x, y, rigorous=Rigorous(n_chunks=[1, 2])) on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [True]
  mi(x, y, rigorous=False) on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [True]
  conditional_mi(x, y, given=w) on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [True]
  transfer_entropy(source=x, target=y, history_window=1) on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [True]
  dimensionality() on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [True]
  coding_precision() on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [True]

R105. Two messages that print the word None
  compare([one configuration, a grid]): stops: ValueError: compare() overlays results that draw the same figure. These results draw None, training.
  compare([a grid, pairs]): stops: ValueError: Result 'Result 1' (index 1) is indexed by no swept key. compare() overlays results over exactly one swept key. Call result.plot() on each result.
  compare([one configuration, a rigorous result]): stops: ValueError: compare() overlays results that draw the same figure. These results draw extrapolations, training.
  compare([a grid, a rigorous result]): stops: ValueError: compare() overlays results that draw the same figure. These results draw None, extrapolations.
  dimensionality(noise) with a network that learns nothing: dimension_at_most=None
        log: --- Dimensionality: at most None embedding dimensions ---
        summary: At most None embedding dimensions carry 95% of the MI
  dimensionality(noise) on 600 rows: dimension_at_most=1
        log: --- Dimensionality: at most 1 embedding dimension ---
        summary: At most 1 embedding dimensions carry 95% of the MI
  dimensionality(noise) on 2000 rows: dimension_at_most=3
        log: --- Dimensionality: at most 3 embedding dimensions ---
        summary: At most 3 embedding dimensions carry 95% of the MI

R132. The values of a rigorous result in bits and in nats
  a nat is 1.4427 bits
  estimate               in bits  1.54070, in nats  1.06793, ratio 1.4427
  slope                  in bits -0.09313, in nats -0.06455, ratio 1.4427
  curvature_slope        in bits -0.00446, in nats -0.00446, ratio 1.0000
  curvature_coefficient  in bits -0.01202, in nats -0.01202, ratio 1.0000
  curvature_se           in bits  0.01022, in nats  0.01022, ratio 1.0000
  curvature_t            in bits  1.17543, in nats  1.17543, ratio 1.0000
  the numbers of the row of repeats:
        0 in both: ['config_id', 'repeat_id', 'n_zero_chunks', 'n_unresolved_chunks']
        in the units of the result: ['estimate', 'estimate_error', 'estimate_prediction_error', 'slope', 'estimate_raw']
        the same number in both: ['curvature_coefficient', 'curvature_se', 'curvature_t', 'curvature_slope', 'r_squared', 'max_residual', 'leverage', 'n_tasks', 'retained_window_fraction']

Other kinds of results: the line of the matrix, and the units of a fit
  transfer_entropy(s, history_window=2, pairwise=True): 3 row(s) of dataframe from 0.0000 to 0.0574
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.0574 bits
  transfer_entropy(s, history_window=2, pairwise=True, both_directions=True): 3 row(s) of dataframe from 0.0000 to 0.0574
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.0574 bits
  conditional_mi(x, y, given=w, pairwise=True): 9 row(s) of dataframe from 0.0270 to 0.5841
        summary: MI matrix   : 3 × 3, range 0.0270 to 0.5841 bits
  mi(x, pairwise=True, rigorous=Rigorous(n_chunks=[1, 2, 3])): 3 row(s) of dataframe from 0.0295 to 0.5865
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.5865 bits
  mi(x, pairwise=[(0, 0), (0, 1)], lag=[2]): 2 row(s) of dataframe from 0.0036 to 0.0145
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.0145 bits
  mi(x, pairwise=True), saved and loaded: 3 row(s) of dataframe from 0.0362 to 0.5733
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.5733 bits
  mi(x, y, pairwise=[(0, 0)]), saved and loaded: 1 row(s) of dataframe from 0.4907 to 0.4907
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.4907 bits
  conditional_mi(x, y, given=w, rigorous=...), the value in bits over the value in nats: estimate 1.4427, slope 1.4427, curvature_slope 1.0000, curvature_coefficient 1.0000, curvature_se 1.0000, curvature_t 1.0000
  transfer_entropy(source=x, target=y, history_window=1, rigorous=...), the value in bits over the value in nats: estimate 1.4427, slope 1.4427, curvature_slope 1.0000, curvature_coefficient 1.0000, curvature_se 1.0000, curvature_t 1.0000
  mi(x, y, pairwise=[(0, 0), (1, 1)], rigorous=...), its first pair, the value in bits over the value in nats: estimate 1.4427, slope 1.4427, curvature_slope 1.0000, curvature_coefficient 1.0000, curvature_se 1.0000, curvature_t 1.0000

OUTPUT_AFTER (step F-74)

R44. The columns of best, and the lines of summary() that name its rows
  mi(x, y, pairwise=True)
        config_keys [], axis_keys ['channel_x', 'channel_y'], rows of dataframe 9
        best: 3 row(s) with the columns ['config_id', 'channel_x', 'channel_y', 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']
        its first row: config_id=0, channel_x=2, channel_y=2, test_mi_mean=0.4065, estimate_mean=0.4095, train_minus_held_out=0.0029
  mi(x, y, pairwise=True, sweep_grid={'hidden_dim': [8, 16]})
        config_keys ['hidden_dim'], axis_keys ['channel_x', 'channel_y'], rows of dataframe 8
        best: 4 row(s) with the columns ['config_id', 'hidden_dim', 'channel_x', 'channel_y', 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']
        its first row: config_id=1, hidden_dim=16, channel_x=1, channel_y=1, test_mi_mean=0.3842, estimate_mean=0.5310, train_minus_held_out=0.1468
  dimensionality(embedding_dims=[1, 2], reference_dim=4)
        config_keys [], axis_keys ['channel_split_id', 'embedding_dim'], rows of dataframe 3
        best: 2 row(s) with the columns ['config_id', 'channel_split_id', 'embedding_dim', 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']
        its first row: config_id=0, channel_split_id=0, embedding_dim=4, test_mi_mean=0.9481, estimate_mean=1.1044, train_minus_held_out=0.1563
  mi(x, y, sweep_grid={'hidden_dim': [8, 16]})
        config_keys ['hidden_dim'], axis_keys [], rows of dataframe 2
        best: 2 row(s) with the columns ['config_id', 'hidden_dim', 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']
        its first row: config_id=1, hidden_dim=16, test_mi_mean=0.7783, estimate_mean=0.8990, train_minus_held_out=0.1208
        summary: Best by held-out MI : hidden_dim=16 (0.7783 bits held out)
        summary: Within Evaluation(band_within_se=1) standard errors of it:
        summary: hidden_dim=8 (0.6959 bits held out)
  mi(x, y, lag=[0, 1])
        config_keys ['lag'], axis_keys [], rows of dataframe 2
        best: 1 row(s) with the columns ['config_id', 'lag', 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']
        its first row: config_id=0, lag=0, test_mi_mean=0.7783, estimate_mean=0.8990, train_minus_held_out=0.1208
        summary: Best by held-out MI : lag=0 (0.7783 bits held out)
  coding_precision(x, y, corruption_levels=[0.5, 2.0, 8.0])
        config_keys [], axis_keys ['corruption_level'], rows of dataframe 4
        best: stops: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. The gamma ladder reports a fit.

R45. The lines of summary() for the matrix of the pairs and for coding_precision()
  one configuration
  mi(x, y, pairwise=[(0, 0)]): 1 estimated pair(s) from 0.4907 to 0.4907
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.4907 bits
  mi(x, y, pairwise=[(0, 1), (2, 2)]): 2 estimated pair(s) from 0.2467 to 0.4934
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.4934 bits
  mi(x, y, pairwise=True): 9 estimated pair(s) from 0.0595 to 0.8580
        summary: MI matrix   : 3 × 3, range 0.0595 to 0.8580 bits
  mi(x, pairwise=True): 3 estimated pair(s) from 0.0362 to 0.5733
        summary: MI matrix   : 3 × 3, range 0.0362 to 0.5733 bits
  mi(x, pairwise=[(0, 1)]): 1 estimated pair(s) from 0.5733 to 0.5733
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.5733 bits
  mi(x, y, pairwise=True, output=Output(units='nats')): 9 estimated pair(s) from 0.0412 to 0.5947
        summary: MI matrix   : 3 × 3, range 0.0412 to 0.5947 nats
  two configurations
  mi(x, pairwise=True, lag=[0, 1]), configuration 0: 3 estimated pair(s) from 0.0362 to 0.5733
  mi(x, pairwise=True, lag=[0, 1]), configuration 1: 6 estimated pair(s) from 0.0000 to 0.0665
        summary: 9 rows over 2 configuration(s); see result.dataframe
        summary: MI matrix   : 3 × 3, range 0.0362 to 0.5733 bits  (configuration 0)
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.0665 bits  (configuration 1)
        summary: dataframe   : 9 rows × 11 cols
        summary: repeats     : 9 rows
  mi(x, y, pairwise=[(0, 0), (1, 2)], lag=[0, 1]), configuration 0: 2 estimated pair(s) from 0.0753 to 0.4907
  mi(x, y, pairwise=[(0, 0), (1, 2)], lag=[0, 1]), configuration 1: 2 estimated pair(s) from 0.0286 to 0.0322
        summary: 4 rows over 2 configuration(s); see result.dataframe
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.4907 bits  (configuration 0)
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.0322 bits  (configuration 1)
        summary: dataframe   : 4 rows × 11 cols
        summary: repeats     : 4 rows
  coding_precision(x, y, corruption_levels=[0.5, 2.0, 8.0])
        details[0]: baseline_mi=0.899, coding_precision=2, threshold_mi=0.8091
        summary: 4 rows over 1 configuration(s); see result.dataframe
        summary: Baseline MI : 0.899 bits
        summary: Coding precision τ: 2
        summary: Threshold MI: 0.8091 bits
        summary: dataframe   : 4 rows × 8 cols
        summary: repeats     : 4 rows
  the same with output=Output(units='nats')
        details[0]: baseline_mi=0.6232, coding_precision=2, threshold_mi=0.5608
        summary: 4 rows over 1 configuration(s); see result.dataframe
        summary: Baseline MI : 0.6232 nats
        summary: Coding precision τ: 2
        summary: Threshold MI: 0.5608 nats
        summary: dataframe   : 4 rows × 8 cols
        summary: repeats     : 4 rows
  the same with sweep_grid={'hidden_dim': [8, 16]}
        details[0]: baseline_mi=0.8255, coding_precision=2, threshold_mi=0.7429
        details[1]: baseline_mi=0.899, coding_precision=2, threshold_mi=0.8091
        summary: 8 rows over 2 configuration(s); see result.dataframe
        summary: Baseline MI : 0.8255 bits  (configuration 0)
        summary: Coding precision τ: 2  (configuration 0)
        summary: Threshold MI: 0.7429 bits  (configuration 0)
        summary: Baseline MI : 0.899 bits  (configuration 1)
        summary: Coding precision τ: 2  (configuration 1)
        summary: Threshold MI: 0.8091 bits  (configuration 1)
        summary: dataframe   : 8 rows × 9 cols
        summary: repeats     : 8 rows

R46. The values of to_dict() and of to_json() that JSON cannot store
  mi(x, y), one repeat, KSG: 0 value(s) that are not finite (none) under []
        json.dumps(to_dict(), allow_nan=False): True
        a reader of the file of to_json() that takes no NaN: True | the word NaN stands 0 time(s) in the file and the word Infinity 0 time(s)
  mi(x, y), one repeat, a network: 0 value(s) that are not finite (none) under []
        json.dumps(to_dict(), allow_nan=False): True
        a reader of the file of to_json() that takes no NaN: True | the word NaN stands 0 time(s) in the file and the word Infinity 0 time(s)
  mi(x, y, n_repeats=2), a network: 0 value(s) that are not finite (none) under []
        json.dumps(to_dict(), allow_nan=False): True
        a reader of the file of to_json() that takes no NaN: True | the word NaN stands 0 time(s) in the file and the word Infinity 0 time(s)
  mi(x, y, rigorous=Rigorous(n_chunks=[1, 2, 3])), KSG: 0 value(s) that are not finite (none) under []
        json.dumps(to_dict(), allow_nan=False): True
        a reader of the file of to_json() that takes no NaN: True | the word NaN stands 0 time(s) in the file and the word Infinity 0 time(s)
  mi(x, y, pairwise=[(0, 0)]), KSG: 0 value(s) that are not finite (none) under []
        json.dumps(to_dict(), allow_nan=False): True
        a reader of the file of to_json() that takes no NaN: True | the word NaN stands 0 time(s) in the file and the word Infinity 0 time(s)
  mi(x, y, n_repeats=2, evaluation=Evaluation(warn_held_out_shortfall_above=float('inf'))), a network: 0 value(s) that are not finite (none) under []
        json.dumps(to_dict(), allow_nan=False): True
        a reader of the file of to_json() that takes no NaN: True | the word NaN stands 0 time(s) in the file and the word Infinity 0 time(s)
        settings['warn_held_out_shortfall_above'] is inf in the result and None in to_dict()

R47. The sentence on rigorous=True in the warning of few rows
  mi(x, y) on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [True]
  mi(x, y, rigorous=True) on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [False]
  mi(x, y, rigorous=Rigorous(n_chunks=[1, 2])) on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [False]
  mi(x, y, rigorous=False) on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [True]
  conditional_mi(x, y, given=w) on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [True]
  transfer_entropy(source=x, target=y, history_window=1) on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [True]
  dimensionality() on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [False]
  coding_precision() on 120 rows: runs, the warning of few rows 1 time(s), with the sentence on rigorous=True: [False]

R105. Two messages that print the word None
  compare([one configuration, a grid]): stops: ValueError: compare() overlays results that draw the same figure. These results draw curves, training.
  compare([a grid, pairs]): stops: ValueError: Result 'Result 1' (index 1) is indexed by no swept key. compare() overlays results over exactly one swept key. Call result.plot() on each result.
  compare([one configuration, a rigorous result]): stops: ValueError: compare() overlays results that draw the same figure. These results draw extrapolations, training.
  compare([a grid, a rigorous result]): stops: ValueError: compare() overlays results that draw the same figure. These results draw curves, extrapolations.
  dimensionality(noise) with a network that learns nothing: dimension_at_most=None
        log: --- Dimensionality: no reported dimension ---
        summary: No reported dimension
  dimensionality(noise) on 600 rows: dimension_at_most=1
        log: --- Dimensionality: at most 1 embedding dimension ---
        summary: At most 1 embedding dimension carries 95% of the MI
  dimensionality(noise) on 2000 rows: dimension_at_most=3
        log: --- Dimensionality: at most 3 embedding dimensions ---
        summary: At most 3 embedding dimensions carry 95% of the MI

R132. The values of a rigorous result in bits and in nats
  a nat is 1.4427 bits
  estimate               in bits  1.54070, in nats  1.06793, ratio 1.4427
  slope                  in bits -0.09313, in nats -0.06455, ratio 1.4427
  curvature_slope        in bits -0.00644, in nats -0.00446, ratio 1.4427
  curvature_coefficient  in bits -0.01734, in nats -0.01202, ratio 1.4427
  curvature_se           in bits  0.01475, in nats  0.01022, ratio 1.4427
  curvature_t            in bits  1.17543, in nats  1.17543, ratio 1.0000
  the numbers of the row of repeats:
        0 in both: ['config_id', 'repeat_id', 'n_zero_chunks', 'n_unresolved_chunks']
        in the units of the result: ['estimate', 'estimate_error', 'estimate_prediction_error', 'slope', 'curvature_coefficient', 'curvature_se', 'curvature_slope', 'estimate_raw']
        the same number in both: ['curvature_t', 'r_squared', 'max_residual', 'leverage', 'n_tasks', 'retained_window_fraction']

Other kinds of results: the line of the matrix, and the units of a fit
  transfer_entropy(s, history_window=2, pairwise=True): 3 row(s) of dataframe from 0.0000 to 0.0574
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.0574 bits
  transfer_entropy(s, history_window=2, pairwise=True, both_directions=True): 3 row(s) of dataframe from 0.0000 to 0.0574
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.0574 bits
  conditional_mi(x, y, given=w, pairwise=True): 9 row(s) of dataframe from 0.0270 to 0.5841
        summary: MI matrix   : 3 × 3, range 0.0270 to 0.5841 bits
  mi(x, pairwise=True, rigorous=Rigorous(n_chunks=[1, 2, 3])): 3 row(s) of dataframe from 0.0295 to 0.5865
        summary: MI matrix   : 3 × 3, range 0.0295 to 0.5865 bits
  mi(x, pairwise=[(0, 0), (0, 1)], lag=[2]): 2 row(s) of dataframe from 0.0036 to 0.0145
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.0145 bits
  mi(x, pairwise=True), saved and loaded: 3 row(s) of dataframe from 0.0362 to 0.5733
        summary: MI matrix   : 3 × 3, range 0.0362 to 0.5733 bits
  mi(x, y, pairwise=[(0, 0)]), saved and loaded: 1 row(s) of dataframe from 0.4907 to 0.4907
        summary: MI matrix   : 3 × 3, range 0.0000 to 0.4907 bits
  conditional_mi(x, y, given=w, rigorous=...), the value in bits over the value in nats: estimate 1.4427, slope 1.4427, curvature_slope 1.4427, curvature_coefficient 1.4427, curvature_se 1.4427, curvature_t 1.0000
  transfer_entropy(source=x, target=y, history_window=1, rigorous=...), the value in bits over the value in nats: estimate 1.4427, slope 1.4427, curvature_slope 1.4427, curvature_coefficient 1.4427, curvature_se 1.4427, curvature_t 1.0000
  mi(x, y, pairwise=[(0, 0), (1, 1)], rigorous=...), its first pair, the value in bits over the value in nats: estimate 1.4427, slope 1.4427, curvature_slope 1.4427, curvature_coefficient 1.4427, curvature_se 1.4427, curvature_t 1.0000
"""
import contextlib
import io
import json
import logging
import math
import os
import tempfile
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi.messages import logger

nmi.set_verbosity('critical')
rng = np.random.default_rng(0)
N = 600
x = rng.normal(size=(N, 3))
x[:, 1] += x[:, 0]
x[:, 2] += 0.5 * x[:, 0]
y = x + rng.normal(size=(N, 3))
TRAINED = dict(training=nmi.Training(max_epochs=40, batch_size=64), model=nmi.Model(hidden_dim=16, n_layers=1, embedding_dim=4),
               seed=0, n_workers=1, show_progress=False)
PRECISION = dict(corruption_levels=[0.5, 2.0, 8.0], n_noise_draws=3, **TRAINED)
KSG = dict(estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)


def quiet(call):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return call()


def said(call):
    """The result of ``call``, its warnings and the lines of its log at the level of information."""
    lines = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    handler.setLevel(logging.INFO)
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                result = call()
            except Exception as error:
                result = f"stops: {type(error).__name__}: {error}"
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return result, [str(w.message) for w in caught], lines


def summary_of(result):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result.summary()
    return [line for line in out.getvalue().split('\n') if line.strip() and not set(line.strip()) <= {'─'}]


def tried(call):
    try:
        return call()
    except Exception as error:
        return f"stops: {type(error).__name__}: {error}"


print('R44. The columns of best, and the lines of summary() that name its rows')
pairs = quiet(lambda: nmi.mi(x, y, pairwise=True, **TRAINED))
pairs_grid = quiet(lambda: nmi.mi(x[:, :2], y[:, :2], pairwise=True, sweep_grid={'hidden_dim': [8, 16]}, **TRAINED))
dims = quiet(lambda: nmi.dimensionality(np.hstack([x, y]), embedding_dims=[1, 2], reference_dim=4, n_restarts=2, n_channel_splits=1,
                                        training=nmi.Training(max_epochs=40, batch_size=64), seed=0, n_workers=1, show_progress=False))
grid = quiet(lambda: nmi.mi(x, y, sweep_grid={'hidden_dim': [8, 16]}, **TRAINED))
lags = quiet(lambda: nmi.mi(x, y, lag=[0, 1], window_size=1, **TRAINED))
precision = quiet(lambda: nmi.coding_precision(x, y, **PRECISION))
for name, result in (('mi(x, y, pairwise=True)', pairs), ("mi(x, y, pairwise=True, sweep_grid={'hidden_dim': [8, 16]})", pairs_grid),
                     ('dimensionality(embedding_dims=[1, 2], reference_dim=4)', dims), ("mi(x, y, sweep_grid={'hidden_dim': [8, 16]})", grid),
                     ('mi(x, y, lag=[0, 1])', lags), ('coding_precision(x, y, corruption_levels=[0.5, 2.0, 8.0])', precision)):
    best = tried(lambda: result.best)
    print(f"  {name}")
    print(f"        config_keys {result.settings.get('config_keys')}, axis_keys {result.settings.get('axis_keys')}, "
          f"rows of dataframe {len(result.dataframe)}")
    print(f"        best: {best if isinstance(best, str) else f'{len(best)} row(s) with the columns {list(best.columns)}'}")
    if not isinstance(best, str):
        first = {column: best[column].iloc[0] for column in best.columns}
        print(f"        its first row: " + ', '.join(f"{column}={value:.4f}" if isinstance(value, float) else f"{column}={value}"
                                                    for column, value in first.items()))
    for line in summary_of(result):
        if 'Best by' in line or 'Within Evaluation' in line or line.startswith('    '):
            print(f"        summary: {line.strip()}")

print()
print('R45. The lines of summary() for the matrix of the pairs and for coding_precision()')
print('  one configuration')
for name, call in (('mi(x, y, pairwise=[(0, 0)])', lambda: nmi.mi(x, y, pairwise=[(0, 0)], **KSG)),
                   ('mi(x, y, pairwise=[(0, 1), (2, 2)])', lambda: nmi.mi(x, y, pairwise=[(0, 1), (2, 2)], **KSG)),
                   ('mi(x, y, pairwise=True)', lambda: nmi.mi(x, y, pairwise=True, **KSG)),
                   ('mi(x, pairwise=True)', lambda: nmi.mi(x, pairwise=True, **KSG)),
                   ('mi(x, pairwise=[(0, 1)])', lambda: nmi.mi(x, pairwise=[(0, 1)], **KSG)),
                   ("mi(x, y, pairwise=True, output=Output(units='nats'))", lambda: nmi.mi(x, y, pairwise=True, output=nmi.Output(units='nats'), **KSG))):
    result = quiet(call)
    estimates = [float(value) for value in result.dataframe['estimate_mean']]
    print(f"  {name}: {len(estimates)} estimated pair(s) from {min(estimates):.4f} to {max(estimates):.4f}")
    for line in summary_of(result):
        if 'matrix' in line:
            print(f"        summary: {line.strip()}")
print('  two configurations')
for name, call in (("mi(x, pairwise=True, lag=[0, 1])", lambda: nmi.mi(x, pairwise=True, lag=[0, 1], window_size=1, **KSG)),
                   ("mi(x, y, pairwise=[(0, 0), (1, 2)], lag=[0, 1])",
                    lambda: nmi.mi(x, y, pairwise=[(0, 0), (1, 2)], lag=[0, 1], window_size=1, **KSG))):
    result = tried(lambda: quiet(call))
    if isinstance(result, str):
        print(f"  {name}: {result[:200]}")
        continue
    for cid in result.config_ids:
        estimates = [float(value) for value in result.dataframe.loc[result.dataframe['config_id'] == cid, 'estimate_mean']]
        print(f"  {name}, configuration {cid}: {len(estimates)} estimated pair(s) from {min(estimates):.4f} to {max(estimates):.4f}")
    for line in summary_of(result)[1:]:
        print(f"        summary: {line.strip()}")
for name, result in (('coding_precision(x, y, corruption_levels=[0.5, 2.0, 8.0])', precision),
                     ("the same with output=Output(units='nats')", quiet(lambda: nmi.coding_precision(x, y, output=nmi.Output(units='nats'), **PRECISION))),
                     ("the same with sweep_grid={'hidden_dim': [8, 16]}",
                      quiet(lambda: nmi.coding_precision(x, y, sweep_grid={'hidden_dim': [8, 16]},
                                                         **{**PRECISION, 'model': nmi.Model(n_layers=1, embedding_dim=4)})))):
    print(f"  {name}")
    for cid in result.config_ids:
        entry = result.details[cid]
        print(f"        details[{cid}]: " + ', '.join(f"{key}={float(entry[key]):.4g}" for key in ('baseline_mi', 'coding_precision', 'threshold_mi')
                                                       if entry.get(key) is not None))
    for line in summary_of(result)[1:]:
        print(f"        summary: {line.strip()}")

print()
print('R46. The values of to_dict() and of to_json() that JSON cannot store')


def not_finite(value, path=''):
    if isinstance(value, float) and not math.isfinite(value):
        yield path, value
    elif isinstance(value, dict):
        for key, inner in value.items():
            yield from not_finite(inner, f"{path}/{key}")
    elif isinstance(value, list):
        for i, inner in enumerate(value):
            yield from not_finite(inner, f"{path}[{i}]")


for name, call in (('mi(x, y), one repeat, KSG', lambda: nmi.mi(x, y, **KSG)),
                   ('mi(x, y), one repeat, a network', lambda: nmi.mi(x, y, **TRAINED)),
                   ('mi(x, y, n_repeats=2), a network', lambda: nmi.mi(x, y, n_repeats=2, **TRAINED)),
                   ('mi(x, y, rigorous=Rigorous(n_chunks=[1, 2, 3])), KSG', lambda: nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), **KSG)),
                   ('mi(x, y, pairwise=[(0, 0)]), KSG', lambda: nmi.mi(x, y, pairwise=[(0, 0)], **KSG)),
                   ("mi(x, y, n_repeats=2, evaluation=Evaluation(warn_held_out_shortfall_above=float('inf'))), a network",
                    lambda: nmi.mi(x, y, n_repeats=2, evaluation=nmi.Evaluation(warn_held_out_shortfall_above=float('inf')), **TRAINED))):
    result = quiet(call)
    found = list(not_finite(result.to_dict()))
    kinds = sorted({('NaN' if math.isnan(value) else 'an infinity') for _, value in found})
    names = sorted({path.rsplit('/', 1)[-1].split('[')[0] for path, _ in found})
    strict = tried(lambda: len(json.dumps(result.to_dict(), allow_nan=False)) > 0)
    with tempfile.TemporaryDirectory() as folder:
        text = open(quiet(lambda: result.to_json(os.path.join(folder, 'result.json')))).read()
    loaded = tried(lambda: json.loads(text, parse_constant=lambda word: (_ for _ in ()).throw(ValueError(f"the word {word}"))) is not None)
    print(f"  {name}: {len(found)} value(s) that are not finite ({', '.join(kinds) or 'none'}) under {names[:6]}")
    print(f"        json.dumps(to_dict(), allow_nan=False): {strict}")
    print(f"        a reader of the file of to_json() that takes no NaN: {loaded} | the word NaN stands {text.count('NaN')} time(s) in the file "
          f"and the word Infinity {text.count('Infinity')} time(s)")
    if 'warn_held_out_shortfall_above' in name:
        print(f"        settings['warn_held_out_shortfall_above'] is {result.settings['warn_held_out_shortfall_above']!r} in the result and "
              f"{result.to_dict()['settings']['warn_held_out_shortfall_above']!r} in to_dict()")

print()
print('R47. The sentence on rigorous=True in the warning of few rows')
small_x, small_y = x[:120], y[:120]
for name, call in (('mi(x, y) on 120 rows', lambda: nmi.mi(small_x, small_y, **KSG)),
                   ('mi(x, y, rigorous=True) on 120 rows', lambda: nmi.mi(small_x, small_y, rigorous=True, **KSG)),
                   ('mi(x, y, rigorous=Rigorous(n_chunks=[1, 2])) on 120 rows', lambda: nmi.mi(small_x, small_y, rigorous=nmi.Rigorous(n_chunks=[1, 2]), **KSG)),
                   ('mi(x, y, rigorous=False) on 120 rows', lambda: nmi.mi(small_x, small_y, rigorous=False, **KSG)),
                   ('conditional_mi(x, y, given=w) on 120 rows', lambda: nmi.conditional_mi(small_x, small_y, given=small_x[:, :1] + rng.normal(size=(120, 1)), **KSG)),
                   ('transfer_entropy(source=x, target=y, history_window=1) on 120 rows',
                    lambda: nmi.transfer_entropy(source=small_x, target=small_y, history_window=1, **KSG)),
                   ('dimensionality() on 120 rows',
                    lambda: nmi.dimensionality(np.hstack([small_x, small_y]), embedding_dims=[1, 2], reference_dim=4, n_restarts=1, n_channel_splits=1,
                                               training=nmi.Training(max_epochs=2, batch_size=32), seed=0, n_workers=1, show_progress=False)),
                   ('coding_precision() on 120 rows',
                    lambda: nmi.coding_precision(small_x, small_y, **{**PRECISION, 'training': nmi.Training(max_epochs=2, batch_size=32)}))):
    result, caught, _ = said(call)
    few = [message for message in caught if message.startswith('Only ')]
    sentence = [('rigorous=True tests whether the estimate still moves with the sample size.' in message) for message in few]
    print(f"  {name}: {'stops' if isinstance(result, str) else 'runs'}, the warning of few rows {len(few)} time(s), with the sentence on rigorous=True: {sentence}")
    if isinstance(result, str):
        print(f"        {result[:200]}")

print()
print('R105. Two messages that print the word None')
single = quiet(lambda: nmi.mi(x, y, **TRAINED))
print(f"  compare([one configuration, a grid]): {tried(lambda: nmi.Results.compare([single, grid], show=False))}")
print(f"  compare([a grid, pairs]): {tried(lambda: nmi.Results.compare([grid, pairs], show=False))}")
fitted = quiet(lambda: nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), **KSG))
print(f"  compare([one configuration, a rigorous result]): {tried(lambda: nmi.Results.compare([single, fitted], show=False))}")
print(f"  compare([a grid, a rigorous result]): {tried(lambda: nmi.Results.compare([grid, fitted], show=False))}")
for name, rows, training in (('dimensionality(noise) with a network that learns nothing', 2000, nmi.Training(max_epochs=4, batch_size=128, learning_rate=1e-9)),
                             ('dimensionality(noise) on 600 rows', 600, nmi.Training(max_epochs=12, batch_size=64)),
                             ('dimensionality(noise) on 2000 rows', 2000, nmi.Training(max_epochs=12, batch_size=128))):
    noise = np.random.default_rng(3).normal(size=(rows, 4))
    result, caught, lines = said(lambda: nmi.dimensionality(noise, embedding_dims=[1, 2], reference_dim=3, n_restarts=1, n_channel_splits=1,
                                                             training=training, seed=0, n_workers=1, show_progress=False))
    reading = result.details[result.config_ids[0]].get('dimension_at_most') if not isinstance(result, str) else result
    print(f"  {name}: dimension_at_most={reading!r}")
    for line in lines:
        if line.startswith('--- Dimensionality:'):
            print(f"        log: {line}")
    if not isinstance(result, str):
        for line in summary_of(result):
            if 'embedding dimension' in line or 'reported dimension' in line:
                print(f"        summary: {line.strip()}")

print()
print('R132. The values of a rigorous result in bits and in nats')
by_units = {units: quiet(lambda: nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4]), output=nmi.Output(units=units), **KSG))
            for units in ('bits', 'nats')}
print(f"  a nat is {1 / math.log(2):.4f} bits")
for key in ('estimate', 'slope', 'curvature_slope', 'curvature_coefficient', 'curvature_se', 'curvature_t'):
    bits, nats = (float(by_units[units].get(key)) for units in ('bits', 'nats'))
    print(f"  {key:22s} in bits {bits: .5f}, in nats {nats: .5f}, ratio {bits / nats:.4f}")
kinds = {}
for column in by_units['bits'].repeats.columns:
    try:
        bits, nats = (float(by_units[units].repeats[column].iloc[0]) for units in ('bits', 'nats'))
    except (TypeError, ValueError):
        continue
    if isinstance(by_units['bits'].repeats[column].iloc[0], (bool, np.bool_)) or not (math.isfinite(bits) and math.isfinite(nats)):
        continue
    kind = ('0 in both' if bits == nats == 0 else 'in the units of the result' if math.isclose(bits, nats / math.log(2), rel_tol=1e-6)
            else 'the same number in both' if math.isclose(bits, nats, rel_tol=1e-9) else 'another ratio')
    kinds.setdefault(kind, []).append(column)
print('  the numbers of the row of repeats:')
for kind, columns in kinds.items():
    print(f"        {kind}: {columns}")

print()
print('Other kinds of results: the line of the matrix, and the units of a fit')
s = np.column_stack([x[:, 0], y[:, 0], x[:, 1]])
w = x[:, :1] + rng.normal(size=(N, 1))


def saved_and_loaded(result):
    with tempfile.TemporaryDirectory() as folder:
        return nmi.Results.load(quiet(lambda: result.save(os.path.join(folder, 'result.pkl'))))


for name, call in (('transfer_entropy(s, history_window=2, pairwise=True)', lambda: nmi.transfer_entropy(s, history_window=2, pairwise=True, **KSG)),
                   ('transfer_entropy(s, history_window=2, pairwise=True, both_directions=True)',
                    lambda: nmi.transfer_entropy(s, history_window=2, pairwise=True, both_directions=True, **KSG)),
                   ('conditional_mi(x, y, given=w, pairwise=True)', lambda: nmi.conditional_mi(x, y, given=w, pairwise=True, **KSG)),
                   ('mi(x, pairwise=True, rigorous=Rigorous(n_chunks=[1, 2, 3]))',
                    lambda: nmi.mi(x, pairwise=True, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), **KSG)),
                   ('mi(x, pairwise=[(0, 0), (0, 1)], lag=[2])', lambda: nmi.mi(x, pairwise=[(0, 0), (0, 1)], lag=[2], window_size=1, **KSG)),
                   ('mi(x, pairwise=True), saved and loaded', lambda: saved_and_loaded(nmi.mi(x, pairwise=True, **KSG))),
                   ('mi(x, y, pairwise=[(0, 0)]), saved and loaded', lambda: saved_and_loaded(nmi.mi(x, y, pairwise=[(0, 0)], **KSG)))):
    result = tried(lambda: quiet(call))
    if isinstance(result, str):
        print(f"  {name}: {result[:200]}")
        continue
    estimates = [float(value) for value in result.dataframe['estimate_mean']]
    print(f"  {name}: {len(estimates)} row(s) of dataframe from {min(estimates):.4f} to {max(estimates):.4f}")
    for line in summary_of(result):
        if 'matrix' in line:
            print(f"        summary: {line.strip()}")
fit_keys = ('estimate', 'slope', 'curvature_slope', 'curvature_coefficient', 'curvature_se', 'curvature_t')
ladder = nmi.Rigorous(n_chunks=[1, 2, 3, 4])
for name, call in (('conditional_mi(x, y, given=w, rigorous=...)', lambda units: nmi.conditional_mi(x, y, given=w, rigorous=ladder, output=nmi.Output(units=units), **KSG)),
                   ('transfer_entropy(source=x, target=y, history_window=1, rigorous=...)',
                    lambda units: nmi.transfer_entropy(source=x, target=y, history_window=1, rigorous=ladder, output=nmi.Output(units=units), **KSG)),
                   ('mi(x, y, pairwise=[(0, 0), (1, 1)], rigorous=...), its first pair',
                    lambda units: nmi.mi(x, y, pairwise=[(0, 0), (1, 1)], rigorous=ladder, output=nmi.Output(units=units), **KSG))):
    rows = {units: tried(lambda: quiet(lambda: call(units)).repeats.iloc[0]) for units in ('bits', 'nats')}
    if any(isinstance(row, str) for row in rows.values()):
        print(f"  {name}: {[row[:160] for row in rows.values() if isinstance(row, str)]}")
        continue
    ratios = []
    for key in fit_keys:
        bits, nats = (float(rows[units][key]) for units in ('bits', 'nats'))
        ratios.append(f"{key} {bits / nats:.4f}" if nats else f"{key} is 0 in nats and {bits:.4f} in bits")
    print(f"  {name}, the value in bits over the value in nats: {', '.join(ratios)}")
