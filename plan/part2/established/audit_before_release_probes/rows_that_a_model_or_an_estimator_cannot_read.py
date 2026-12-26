"""What the models and the estimators do with rows and settings at the edge of what they read: a constant channel in
the Gaussian estimator and in KSG, rows without a channel that varies under KSG, rows of another form in
extract_embeddings(), four settings of a model that stopped a call in torch, a value of `clip` in a direct call of
smile_lower_bound() and an image among the three signals of a conditional quantity.

Each section runs real calls and prints what a user reads. The sections follow the entries R66 to R69, R144 and R146 of
plan/part2/7_audit_before_release.md. Four more sections show the entries R148 to R151. The step F-77 found them and
does not change them. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/rows_that_a_model_or_an_estimator_cannot_read.py

A copy of the script in a worktree of an earlier commit prints the lines of that commit. The script reads the package
from the folder in which it lies or, when that folder has none, from the installed package.

OUTPUT_BEFORE (commit b41fd5f, before step F-77)

R66. A constant channel in the Gaussian estimator and in KSG
  independent rows of float64: each signal has a channel of noise and a constant channel (0.1, 0.3, 0.7)
  gaussian_mi(x, y), float64                                                     runs, 6.5612 nats
  gaussian_mi(x, y) without the constant channels, float64                       runs, 0.0000 nats
  gaussian_mi(x, y, ridge_fraction=0), float64                                   ValueError: The covariance of the rows is singular, because some channels are linear combinations of the others. nmi.Estimator('gaussian', rid
  gaussian_cmi(x, y, z), float64                                                 runs, 0.1438 nats
  gaussian_cmi(x, y, z) without the constant channels, float64                   runs, 0.0000 nats
  ksg_mi(x, y), float64                                                          ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 1000 rows away in time (nmi.Est
  ksg_mi(x, y) without the constant channels, float64                            runs, -0.0002 nats
  ksg_cmi(x, y, z), float64                                                      ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 1000 rows away in time (nmi.Est
  ksg_cmi(x, y, z) without the constant channels, float64                        runs, -0.0065 nats
  dependent rows of float64: y is x plus noise, and each signal has a constant channel
  gaussian_mi(x, y), float64                                                     runs, 6.9013 nats
  gaussian_mi(x, y) without the constant channels, float64                       runs, 0.3401 nats
  ksg_mi(x, y), float64                                                          ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 1000 rows away in time (nmi.Est
  ksg_mi(x, y) without the constant channels, float64                            runs, 0.3399 nats
  through the functions of the library, float64
  nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))                              runs, 0.0000 bits
  nmi.conditional_mi(x, y, given=z, estimator=nmi.Estimator('gaussian'))         runs, 0.0000 bits
  nmi.mi(x, y, estimator=nmi.Estimator('ksg'))                                   runs, 0.0052 bits
  nmi.conditional_mi(x, y, given=z, estimator=nmi.Estimator('ksg'))              runs, 0.0000 bits
  independent rows of float32: each signal has a channel of noise and a constant channel (0.1, 0.3, 0.7)
  gaussian_mi(x, y), float32                                                     runs, 0.0000 nats
  gaussian_mi(x, y) without the constant channels, float32                       runs, 0.0000 nats
  gaussian_mi(x, y, ridge_fraction=0), float32                                   ValueError: The covariance of the rows is singular, because some channels are linear combinations of the others. nmi.Estimator('gaussian', rid
  gaussian_cmi(x, y, z), float32                                                 runs, 0.0000 nats
  gaussian_cmi(x, y, z) without the constant channels, float32                   runs, 0.0000 nats
  ksg_mi(x, y), float32                                                          runs, -0.0005 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Y's values in column 1 tie with another row's. That share is above
  ksg_mi(x, y) without the constant channels, float32                            runs, -0.0002 nats
  ksg_cmi(x, y, z), float32                                                      runs, -0.0188 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Y's values in column 1 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Z's values in column 1 tie with another row's. That share is above
  ksg_cmi(x, y, z) without the constant channels, float32                        runs, -0.0065 nats
  dependent rows of float32: y is x plus noise, and each signal has a constant channel
  gaussian_mi(x, y), float32                                                     runs, 0.3401 nats
  gaussian_mi(x, y) without the constant channels, float32                       runs, 0.3401 nats
  ksg_mi(x, y), float32                                                          runs, 0.3136 nats
  ksg_mi(x, y) without the constant channels, float32                            runs, 0.3399 nats
  through the functions of the library, float32
  nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))                              runs, 0.0000 bits
  nmi.conditional_mi(x, y, given=z, estimator=nmi.Estimator('gaussian'))         runs, 0.0000 bits
  nmi.mi(x, y, estimator=nmi.Estimator('ksg'))                                   runs, 0.0052 bits
  nmi.conditional_mi(x, y, given=z, estimator=nmi.Estimator('ksg'))              runs, 0.0000 bits
  signals in a small unit, 64 bits: x is noise of the scale 1e-12 in two channels, y is its first channel plus noise
  gaussian_mi(x, y)                                                              runs, 0.3509 nats
  gaussian_mi(x, y) in the unit 1                                                runs, 0.3509 nats
  ksg_mi(x, y)                                                                   runs, 0.3645 nats
  ksg_mi(x, y) in the unit 1                                                     runs, 0.3645 nats
  gaussian_mi(x with a constant channel of 0.1, y)                               runs, 0.3509 nats
  ksg_mi(x with a constant channel of 0.1, y)                                    runs, 0.3586 nats
  a channel that varies little beside one that varies much, 64 bits: x has the scales 1 and 1e-6
  gaussian_mi(x, y), y is the small channel plus noise                           runs, 0.3261 nats
  ksg_mi(x, y), y is the small channel plus noise                                runs, 0.3371 nats
R146. Rows without a channel that varies
  the direct functions on 300 rows of float32: three constant signals (0.7, 0.3, 0.1) and a signal of noise
  ksg_mi(constant, constant), float32                                            ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 150 rows away in time (nmi.Estimator('ksg', exclusion_window=150)). 300 rows leave as few as 0 such rows. Give the call more rows, or a smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...).
      warns (149 times): Mean of empty slice
      warns (149 times): invalid value encountered in scalar divide
  ksg_mi(constant, constant, exclusion_window=0), float32                        runs, -0.0357 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
  ksg_cmi(constant, constant, constant), float32                                 ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 150 rows away in time (nmi.Estimator('ksg', exclusion_window=150)). 300 rows leave as few as 0 such rows. Give the call more rows, or a smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...).
      warns (149 times): Mean of empty slice
      warns (149 times): invalid value encountered in scalar divide
  ksg_cmi(constant, constant, constant, exclusion_window=0), float32             runs, -0.0220 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimato
  ksg_mi(noise, constant), float32                                               runs, -0.0007 nats
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
  ksg_cmi(noise, noise, constant), float32                                       runs, -0.0471 nats
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimato
  gaussian_mi(constant, constant), float32                                       runs, 0.0000 nats
  gaussian_cmi(constant, constant, constant), float32                            runs, 0.0000 nats
  gaussian_mi(noise, constant), float32                                          runs, 0.0000 nats
  the direct functions on 300 rows of float64: three constant signals (0.7, 0.3, 0.1) and a signal of noise
  ksg_mi(constant, constant), float64                                            ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 150 rows away in time (nmi.Estimator('ksg', exclusion_window=150)). 300 rows leave as few as 0 such rows. Give the call more rows, or a smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...).
  ksg_mi(constant, constant, exclusion_window=0), float64                        runs, -0.0357 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
  ksg_cmi(constant, constant, constant), float64                                 ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 150 rows away in time (nmi.Estimator('ksg', exclusion_window=150)). 300 rows leave as few as 0 such rows. Give the call more rows, or a smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...).
  ksg_cmi(constant, constant, constant, exclusion_window=0), float64             runs, -0.0220 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimato
  ksg_mi(noise, constant), float64                                               ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 150 rows away in time (nmi.Estimator('ksg', exclusion_window=150)). 300 rows leave as few as 0 such rows. Give the call more rows, or a smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...).
  ksg_cmi(noise, noise, constant), float64                                       runs, -0.0322 nats
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimato
  gaussian_mi(constant, constant), float64                                       runs, 6.5612 nats
  gaussian_cmi(constant, constant, constant), float64                            runs, 0.1438 nats
  gaussian_mi(noise, constant), float64                                          runs, 0.0000 nats
  the functions of the library on 300 rows of 32 bits
  nmi.mi(constant, constant, estimator=ksg)                                                            ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 150 rows away in time (nmi.Estimator('ksg', exclusion_window=150)). 300 rows leave as few as 0 such rows. Give the call more rows, or a smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...).
      warns: 'Mean of empty slice' was raised 149 times in this call and shown once.
      warns: 'invalid value encountered in scalar divide' was raised 149 times in this call and shown once.
      warns: Mean of empty slice
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
      warns: The signal `y` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
      warns: invalid value encountered in scalar divide
  nmi.mi(constant, constant, estimator=ksg with exclusion_window=0)                                    runs, 0.0089 bits
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
      warns: The signal `y` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  nmi.mi(noise, constant, estimator=ksg)                                                               runs, 0.0576 bits
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
      warns: The signal `y` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  active_information_storage(constant, history_window=2, estimator=ksg)                                ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 149 rows away in time (nmi.Estimator('ksg', exclusion_window=149)). 298 rows leave as few as 0 such rows. Give the call more rows, or a smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...).
      warns: 'Mean of empty slice' was raised 148 times in this call and shown once.
      warns: 'invalid value encountered in scalar divide' was raised 148 times in this call and shown once.
      warns: Mean of empty slice
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
      warns: invalid value encountered in scalar divide
  active_information_storage(constant, history_window=2, estimator=ksg with exclusion_window=0)        runs, 0.0000 bits
      warns: KSG assumes continuous values, and 100% of X's values in column 0 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  active_information_storage(noise and constant, history_window=2, estimator=ksg)                      runs, 0.0000 bits
      warns: KSG assumes continuous values, and 100% of X's values in column 2 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Y's values in column 1 tie with another row's. That share is above
      warns: The signal `x` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transfo
  transfer_entropy(source=noise, target=constant, history_window=2, estimator=ksg)                     ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 149 rows away in time (nmi.Estimator('ksg', exclusion_window=149)). 298 rows leave as few as 0 such rows. Give the call more rows, or a smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...).
      warns: 'Mean of empty slice' was raised 148 times in this call and shown once.
      warns: 'invalid value encountered in scalar divide' was raised 148 times in this call and shown once.
      warns: Mean of empty slice
      warns: The signal `target` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_tr
      warns: invalid value encountered in scalar divide
  transfer_entropy(source=noise, target=constant, history_window=2, estimator=ksg with exclusion_window=0) runs, 0.0000 bits
      warns: 'KSG assumes continuous values, and 100% of X's values in column 0 tie with another row's' was raised 2 times
      warns: 'KSG assumes continuous values, and 100% of Y's values tie with another row's' was raised 3 times in this call
      warns: KSG assumes continuous values, and 100% of X's values in column 0 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Z's values in column 0 tie with another row's. That share is above
      warns: The signal `target` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_tr
  transfer_entropy(source=constant, target=noise, history_window=2, estimator=ksg)                     runs, 0.0000 bits
      warns: KSG assumes continuous values, and 100% of X's values in column 0 tie with another row's. That share is above
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_tr
  nmi.mi(constant, constant, estimator=gaussian)                                                       runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
      warns: The signal `y` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  active_information_storage(constant, history_window=2, estimator=gaussian)                           runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
R67. Rows of another form than the rows of the training in extract_embeddings()
  a network of X with 3 channels of 6 values and of Y with 2 channels of 6 values (window_size=6)
    use_input_scaling=True  mlp         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  mlp         x with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  mlp         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  mlp         x with more values (3, 9): ValueError of the library: cannot read rows of the shapes (5, 3, 9) and (5, 2, 6). It was
    use_input_scaling=True  mlp         x with fewer values (3, 4): ValueError of the library: cannot read rows of the shapes (5, 3, 4) and (5, 2, 6). It was
    use_input_scaling=True  mlp         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  mlp         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  mlp         x with a fourth axis of one entry (3, 6, 1): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=True  mlp         x with the values on a fourth axis (3, 2, 3): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=True  mlp         y with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  cnn         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  cnn         x with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  cnn         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  cnn         x with more values (3, 9): ValueError of the library: cannot read rows of the shapes (5, 3, 9) and (5, 2, 6). It was
    use_input_scaling=True  cnn         x with fewer values (3, 4): ValueError of the library: cannot read rows of the shapes (5, 3, 4) and (5, 2, 6). It was
    use_input_scaling=True  cnn         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  cnn         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  cnn         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=True  cnn         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=True  cnn         y with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  gru         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  gru         x with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  gru         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  gru         x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  gru         x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  gru         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  gru         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  gru         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=True  gru         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=True  gru         y with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  lstm        the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  lstm        x with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  lstm        x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  lstm        x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  lstm        x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  lstm        x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  lstm        x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  lstm        x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=True  lstm        x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=True  lstm        y with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  tcn         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  tcn         x with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  tcn         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  tcn         x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  tcn         x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  tcn         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  tcn         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  tcn         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=True  tcn         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=True  tcn         y with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  transformer the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  transformer x with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  transformer x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  transformer x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  transformer x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  transformer x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  transformer x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  transformer x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=True  transformer x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=True  transformer y with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  lru         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  lru         x with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  lru         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  lru         x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  lru         x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  lru         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  lru         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  lru         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=True  lru         x with the values on a fourth axis (3, 2, 3): RuntimeError: The size of tensor a (5) must match the size of tensor b (3) at non-singleton dimension 1
    use_input_scaling=True  lru         y with one channel (1, 6): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False mlp         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False mlp         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False mlp         x with the two axes exchanged (6, 3): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False mlp         x with more values (3, 9): ValueError of the library: cannot read rows of the shapes (5, 3, 9) and (5, 2, 6). It was
    use_input_scaling=False mlp         x with fewer values (3, 4): ValueError of the library: cannot read rows of the shapes (5, 3, 4) and (5, 2, 6). It was
    use_input_scaling=False mlp         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False mlp         x with flat rows (18,): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False mlp         x with a fourth axis of one entry (3, 6, 1): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False mlp         x with the values on a fourth axis (3, 2, 3): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False mlp         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False cnn         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False cnn         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False cnn         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False cnn         x with more values (3, 9): ValueError of the library: cannot read rows of the shapes (5, 3, 9) and (5, 2, 6). It was
    use_input_scaling=False cnn         x with fewer values (3, 4): ValueError of the library: cannot read rows of the shapes (5, 3, 4) and (5, 2, 6). It was
    use_input_scaling=False cnn         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False cnn         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=False cnn         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=False cnn         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=False cnn         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False gru         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False gru         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False gru         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False gru         x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False gru         x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False gru         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False gru         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=False gru         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=False gru         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=False gru         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False lstm        the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False lstm        x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False lstm        x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False lstm        x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False lstm        x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False lstm        x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False lstm        x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=False lstm        x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=False lstm        x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=False lstm        y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False tcn         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False tcn         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False tcn         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False tcn         x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False tcn         x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False tcn         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False tcn         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=False tcn         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=False tcn         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=False tcn         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False transformer the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False transformer x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False transformer x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False transformer x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False transformer x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False transformer x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False transformer x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=False transformer x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=False transformer x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=False transformer y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False lru         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False lru         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False lru         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False lru         x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False lru         x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False lru         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False lru         x with flat rows (18,): IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2)
    use_input_scaling=False lru         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=False lru         x with the values on a fourth axis (3, 2, 3): RuntimeError: The size of tensor a (5) must match the size of tensor b (3) at non-singleton dimension 1
    use_input_scaling=False lru         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
  rows of two axes and rows of one axis
    mlp         a network of 1 channel of 6 values, rows (5, 1, 6): embeddings (5, 4) and (5, 4)
    mlp           x of the shape (5, 6): embeddings (5, 4) and (5, 4), the values of the form of the training
    mlp         a network of 4 channels of 1 value, rows (5, 4, 1): embeddings (5, 4) and (5, 4)
    mlp           x and y of the shape (5, 4): embeddings (5, 4) and (5, 4), the values of the form of the training
    mlp           x of the shape (5, 1): embeddings (5, 4) and (5, 4), other values
    cnn         a network of 1 channel of 6 values, rows (5, 1, 6): embeddings (5, 4) and (5, 4)
    cnn           x of the shape (5, 6): ValueError of the library: cannot read rows of the shapes (5, 6) and (5, 1, 6). It was tr
    cnn         a network of 4 channels of 1 value, rows (5, 4, 1): embeddings (5, 4) and (5, 4)
    cnn           x and y of the shape (5, 4): ValueError of the library: cannot read rows of the shapes (5, 4) and (5, 4). It was train
    cnn           x of the shape (5, 1): ValueError of the library: cannot read rows of the shapes (5, 1) and (5, 4). It was train
    gru         a network of 1 channel of 6 values, rows (5, 1, 6): embeddings (5, 4) and (5, 4)
    gru           x of the shape (5, 6): ValueError of the library: cannot read rows of the shapes (5, 6) and (5, 1, 6). It was tr
    tcn         a network of 1 channel of 6 values, rows (5, 1, 6): embeddings (5, 4) and (5, 4)
    tcn           x of the shape (5, 6): IndexError: too many indices for tensor of dimension 2
    tcn         a network of 4 channels of 1 value, rows (5, 4, 1): embeddings (5, 4) and (5, 4)
    tcn           x and y of the shape (5, 4): ValueError of the library: cannot read rows of the shapes (5, 4) and (5, 4). It was train
    tcn           x of the shape (5, 1): ValueError of the library: cannot read rows of the shapes (5, 1) and (5, 4). It was train
    transformer a network of 1 channel of 6 values, rows (5, 1, 6): embeddings (5, 4) and (5, 4)
    transformer   x of the shape (5, 6): ValueError of the library: cannot read rows of the shapes (5, 6) and (5, 1, 6). It was tr
    transformer a network of 4 channels of 1 value, rows (5, 4, 1): embeddings (5, 4) and (5, 4)
    transformer   x and y of the shape (5, 4): ValueError of the library: cannot read rows of the shapes (5, 4) and (5, 4). It was train
    transformer   x of the shape (5, 1): ValueError of the library: cannot read rows of the shapes (5, 1) and (5, 4). It was train
    lru         a network of 1 channel of 6 values, rows (5, 1, 6): embeddings (5, 4) and (5, 4)
    lru           x of the shape (5, 6): IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2)
    lru         a network of 4 channels of 1 value, rows (5, 4, 1): embeddings (5, 4) and (5, 4)
    lru           x and y of the shape (5, 4): IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2)
    lru           x of the shape (5, 1): IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2)
    mlp         a network of 1 channel of 1 value, rows (5, 1): embeddings (5, 4) and (5, 4)
    mlp           x and y of the shape (5,): RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (1x5 and 1x8)
  a network of images: X has the shape (1, 6, 6) and Y has 2 channels
    use_input_scaling=True  cnn2d  the form of the training (1, 6, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  cnn2d  x of the form (1, 8, 8): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  cnn2d  x of the form (1, 4, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  cnn2d  x of the form (1, 36): ValueError of the library: cannot read rows of the shapes (5, 1, 36) and (5, 2). It was t
    use_input_scaling=True  cnn2d  x of the form (36,): ValueError of the library: cannot read rows of the shapes (5, 36) and (5, 2). It was trai
    use_input_scaling=True  cnn2d  x of the form (3, 6, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 6) and (5, 2). It was
    use_input_scaling=True  cnn2d  x of the form (6, 6): ValueError of the library: cannot read rows of the shapes (5, 6, 6) and (5, 2). It was tr
    use_input_scaling=True  mlp    the form of the training (1, 6, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  mlp    x of the form (1, 8, 8): ValueError of the library: cannot read rows of the shapes (5, 1, 8, 8) and (5, 2). It was
    use_input_scaling=True  mlp    x of the form (1, 4, 9): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=True  mlp    x of the form (1, 36): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=True  mlp    x of the form (36,): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=True  mlp    x of the form (3, 6, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 6) and (5, 2). It was
    use_input_scaling=True  mlp    x of the form (6, 6): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False cnn2d  the form of the training (1, 6, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False cnn2d  x of the form (1, 8, 8): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False cnn2d  x of the form (1, 4, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False cnn2d  x of the form (1, 36): ValueError of the library: cannot read rows of the shapes (5, 1, 36) and (5, 2). It was t
    use_input_scaling=False cnn2d  x of the form (36,): ValueError of the library: cannot read rows of the shapes (5, 36) and (5, 2). It was trai
    use_input_scaling=False cnn2d  x of the form (3, 6, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 6) and (5, 2). It was
    use_input_scaling=False cnn2d  x of the form (6, 6): ValueError of the library: cannot read rows of the shapes (5, 6, 6) and (5, 2). It was tr
    use_input_scaling=False mlp    the form of the training (1, 6, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False mlp    x of the form (1, 8, 8): ValueError of the library: cannot read rows of the shapes (5, 1, 8, 8) and (5, 2). It was
    use_input_scaling=False mlp    x of the form (1, 4, 9): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False mlp    x of the form (1, 36): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False mlp    x of the form (36,): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False mlp    x of the form (3, 6, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 6) and (5, 2). It was
    use_input_scaling=False mlp    x of the form (6, 6): embeddings (5, 4) and (5, 4), the values of the form of the training
  the network of the joint term of conditional_mi(x, y, given=w): X is a pair of 3 and 2 channels of 6 values
    the form of the training ((3, 6), (2, 6)): embeddings (5, 4) and (5, 4)
    the first part with one channel: embeddings (5, 4) and (5, 4), other values
    the second part with one channel: embeddings (5, 4) and (5, 4), other values
    the second part with three channels: ValueError of the library: cannot read rows of the shapes ((5, 3, 6), (5, 3, 6)) and (5,
    the two parts exchanged: ValueError of the library: cannot read rows of the shapes ((5, 2, 6), (5, 3, 6)) and (5,
  DeepSets on the padded times of spikes: X has 3 trains and Y has 2 trains (window_size=1.0)
    the rows of the call (3, 15): embeddings (5, 4) and (5, 4)
    x with three more slots of padding (3, 18): embeddings (5, 4) and (5, 4), the values of the form of the training
    x with one slot of padding fewer (3, 14): embeddings (5, 4) and (5, 4), the values of the form of the training
    x with one train (1, ...): embeddings (5, 4) and (5, 4), other values
    x with four trains (4, ...): ValueError of the library: cannot read rows of the shapes (5, 4, 15) and (5, 2, 16). It w
R68. Four settings of a model that a call accepts
  (a) Model(use_decoder=True) on images
  mi(image, rows), encoder='mlp', encoder_y='mlp', outputs 'linear'                      RuntimeError: The size of tensor a (36) must match the size of tensor b (6) at non-singleton dimension 3
      warns: Using a target size (torch.Size([64, 1, 6, 6])) that is different to the input size (torch.Size([64, 1, 36])).
  mi(image, image), encoder='mlp', encoder_y='mlp', outputs 'linear'                     RuntimeError: The size of tensor a (36) must match the size of tensor b (6) at non-singleton dimension 3
      warns: Using a target size (torch.Size([64, 1, 6, 6])) that is different to the input size (torch.Size([64, 1, 36])).
  mi(image, image), encoder='mlp', encoder_y='mlp', outputs 'softmax'                    RuntimeError: The size of tensor a (6) must match the size of tensor b (36) at non-singleton dimension 3
  mi(rows, image), encoder='mlp', encoder_y='mlp', outputs 'linear'                      RuntimeError: The size of tensor a (36) must match the size of tensor b (6) at non-singleton dimension 3
      warns: Using a target size (torch.Size([64, 1, 6, 6])) that is different to the input size (torch.Size([64, 1, 36])).
  conditional_mi(image, rows, given=image), encoder='mlp', encoder_y='mlp', outputs 'linear' RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (2x36 and 6x8)
  mi(image, rows), encoder='cnn2d', encoder_y='mlp', outputs 'linear'                    runs, 0.0000 bits, reconstruction loss 0.0021
  mi(image, image), encoder='cnn2d', encoder_y='mlp', outputs 'linear'                   RuntimeError: The size of tensor a (36) must match the size of tensor b (6) at non-singleton dimension 3
      warns: Using a target size (torch.Size([64, 1, 6, 6])) that is different to the input size (torch.Size([64, 1, 36])).
  mi(image, image), encoder='cnn2d', encoder_y='mlp', outputs 'softmax'                  RuntimeError: The size of tensor a (6) must match the size of tensor b (36) at non-singleton dimension 3
  mi(rows, image), encoder='cnn2d', encoder_y='mlp', outputs 'linear'                    ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape
  conditional_mi(image, rows, given=image), encoder='cnn2d', encoder_y='mlp', outputs 'linear' RuntimeError: The size of tensor a (2) must match the size of tensor b (6) at non-singleton dimension 3
      warns: Using a target size (torch.Size([64, 1, 6, 6])) that is different to the input size (torch.Size([64, 1, 2, 2])
  (a) images that are not square, of the shape (1, 4, 9)
  mi(image, rows), encoder='mlp', encoder_y='mlp'                                        RuntimeError: The size of tensor a (36) must match the size of tensor b (9) at non-singleton dimension 3
      warns: Using a target size (torch.Size([64, 1, 4, 9])) that is different to the input size (torch.Size([64, 1, 36])).
  mi(image, image), encoder='mlp', encoder_y='mlp'                                       RuntimeError: The size of tensor a (36) must match the size of tensor b (9) at non-singleton dimension 3
      warns: Using a target size (torch.Size([64, 1, 4, 9])) that is different to the input size (torch.Size([64, 1, 36])).
  conditional_mi(image, rows, given=image), encoder='mlp', encoder_y='mlp'               RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (2x36 and 4x8)
  conditional_mi(image, rows, given=rows), encoder='mlp', encoder_y='mlp'                RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (2x36 and 4x8)
  mi(image, rows), encoder='cnn2d', encoder_y='mlp'                                      runs, 0.0000 bits, reconstruction loss 0.0020
  mi(image, image), encoder='cnn2d', encoder_y='mlp'                                     RuntimeError: The size of tensor a (36) must match the size of tensor b (9) at non-singleton dimension 3
      warns: Using a target size (torch.Size([64, 1, 4, 9])) that is different to the input size (torch.Size([64, 1, 36])).
  conditional_mi(image, rows, given=image), encoder='cnn2d', encoder_y='mlp'             RuntimeError: The size of tensor a (2) must match the size of tensor b (9) at non-singleton dimension 3
      warns: Using a target size (torch.Size([64, 1, 4, 9])) that is different to the input size (torch.Size([64, 1, 2, 2])
  conditional_mi(image, rows, given=rows), encoder='cnn2d', encoder_y='mlp'              RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (8x1 and 8x8)
  (a) an image of one row of pixels, of the shape (1, 1, 8)
  mi(image, rows), encoder='mlp'                                                         runs, 0.000000 bits, reconstruction loss 0.002168
  mi(the same values as rows of the shape (1, 8), rows), encoder='mlp'                   runs, 0.000000 bits, reconstruction loss 0.002167
  the loss of a reconstruction that equals each of four images of the values 0, 1, 2 and 3 runs, 2.5000
  (a) images of three channels with one channel set in each pixel, outputs 'softmax'
  mi(image, image), encoder='mlp'                                                        RuntimeError: The size of tensor a (6) must match the size of tensor b (36) at non-singleton dimension 3
  mi(image, image), encoder='cnn2d'                                                      runs, 0.0000 bits, reconstruction loss 0.0022
  (a) a class of the caller that reads an image as one flat row
  mi(image, rows), custom_encoder=Flat                                                   RuntimeError: The size of tensor a (36) must match the size of tensor b (6) at non-singleton dimension 3
  (b) Model(kernel_size=1)
  mi(rows, rows), encoder='tcn', kernel_size=1, use_decoder=False                        RuntimeError: Calculated padded input size per channel: (0). Kernel size: (1). Kernel size can't be greater than actual input size
  mi(rows, rows), encoder='tcn', kernel_size=3, use_decoder=False                        runs, 0.0013 bits
  mi(rows, rows), encoder='tcn', kernel_size=1, use_decoder=True                         RuntimeError: Calculated padded input size per channel: (0). Kernel size: (1). Kernel size can't be greater than actual input size
  mi(rows, rows), encoder='tcn', kernel_size=3, use_decoder=True                         runs, 0.0014 bits, reconstruction loss 0.0029
  mi(rows, rows), encoder='cnn', kernel_size=1, use_decoder=False                        runs, 0.0008 bits
  mi(rows, rows), encoder='cnn', kernel_size=3, use_decoder=False                        runs, 0.0002 bits
  mi(rows, rows), encoder='cnn', kernel_size=1, use_decoder=True                         runs, 0.0007 bits, reconstruction loss 0.0029
  mi(rows, rows), encoder='cnn', kernel_size=3, use_decoder=True                         runs, 0.0002 bits, reconstruction loss 0.0029
  (c) Model(encoder='transformer') with an odd hidden_dim
  mi(rows, rows), hidden_dim=15, n_heads=3, use_decoder=False                            RuntimeError: The expanded size of the tensor (7) must match the existing size (8) at non-singleton dimension 1.  Target sizes: [0, 7].  Tensor sizes: [0, 8]
  mi(rows, rows), hidden_dim=15, n_heads=3, use_decoder=True                             RuntimeError: The expanded size of the tensor (7) must match the existing size (8) at non-singleton dimension 1.  Target sizes: [0, 7].  Tensor sizes: [0, 8]
  mi(rows, rows), hidden_dim=9, n_heads=3, use_decoder=False                             RuntimeError: The expanded size of the tensor (4) must match the existing size (5) at non-singleton dimension 1.  Target sizes: [0, 4].  Tensor sizes: [0, 5]
  mi(rows, rows), hidden_dim=5, n_heads=1, use_decoder=False                             RuntimeError: The expanded size of the tensor (2) must match the existing size (3) at non-singleton dimension 1.  Target sizes: [0, 2].  Tensor sizes: [0, 3]
  mi(rows, rows), hidden_dim=5, n_heads=5, use_decoder=False                             RuntimeError: The expanded size of the tensor (2) must match the existing size (3) at non-singleton dimension 1.  Target sizes: [0, 2].  Tensor sizes: [0, 3]
  mi(rows, rows), hidden_dim=1, n_heads=1, use_decoder=False                             runs, 0.0000 bits
  mi(rows, rows), hidden_dim=16, n_heads=4, use_decoder=False                            runs, 0.0317 bits
  mi(rows, rows), hidden_dim=16, n_heads=4, use_decoder=True                             runs, 0.0289 bits, reconstruction loss 0.0037
  mi(rows, rows), hidden_dim=15, n_heads=4, use_decoder=False                            ValueError: nmi.Model(hidden_dim=...) must be a multiple of nmi.Model(n_heads=4). It is 15.
  (d) Model(dropout=1.0)
  mi(rows, rows), encoder='lru', dropout=1.0                                             runs, no estimate
      warns: MI evaluation returned NaN. This may indicate numerical instability, a degenerate batch or exploding gradients
      warns: NaN MI detected at epoch 1 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This step will be skippe
      warns: Score matrix contains NaN values during evaluation. Returning NaN for this step. Check for exploding gradients
      warns: The network failed to train. Every epoch gave a held-out MI of NaN, so no epoch can be read. Check Training(le
  mi(rows, rows), encoder='lru', dropout=0.5                                             runs, 0.0006 bits
  mi(rows, rows), encoder='mlp', dropout=1.0                                             runs, 0.0000 bits
  mi(rows, rows), encoder='gru', dropout=1.0                                             runs, 0.0003 bits
  mi(rows, rows), encoder='lstm', dropout=1.0                                            runs, 0.0001 bits
  mi(rows, rows), encoder='tcn', dropout=1.0                                             runs, 0.0013 bits
  mi(rows, rows), encoder='transformer', dropout=1.0                                     runs, 0.0091 bits
R69. A value of clip in a direct call of smile_lower_bound() and through nmi.Estimator('smile', clip=...)
  smile_lower_bound(scores, clip=5.0)                  runs, -3.3213 nats
  smile_lower_bound(scores, clip=5)                    runs, -3.3213 nats
  smile_lower_bound(scores, clip=None)                 runs, -3.3213 nats
  smile_lower_bound(scores, clip='none')               runs, -5.7088 nats
  smile_lower_bound(scores, clip=float("inf"))         runs, -5.7088 nats
  smile_lower_bound(scores, clip=0.0)                  runs, -0.7164 nats
  smile_lower_bound(scores, clip=1)                    runs, -1.1358 nats
  smile_lower_bound(scores, clip=True)                 runs, -1.1358 nats
  smile_lower_bound(scores, clip=-1.0)                 runs, 0.2836 nats
  smile_lower_bound(scores, clip=float("nan"))         runs, nan nats
  smile_lower_bound(scores, clip='None')               TypeError: bad operand type for unary -: 'str'
  smile_lower_bound(scores, clip='off')                TypeError: bad operand type for unary -: 'str'
  smile_lower_bound(scores, clip=[5.0])                TypeError: bad operand type for unary -: 'list'
  smile_lower_bound(scores, clip=np.float32(5.0))      runs, -3.3213 nats
  smile_lower_bound(scores, clip=np.int64(5))          runs, -3.3213 nats
  smile_lower_bound(scores, clip=torch.tensor(5.0))    runs, -3.3213 nats
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=5.0))                 runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=5))                   runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=None))                runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip='none'))              runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=float("inf")))        runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=0.0))                 runs, 0.0028 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=1))                   runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=True))                TypeError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is True.
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=-1.0))                ValueError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is -1.0.
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=float("nan")))        ValueError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is nan.
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip='None'))              ValueError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is 'None'.
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip='off'))               ValueError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is 'off'.
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=[5.0]))               TypeError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is [5.0].
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=np.float32(5.0)))     runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=np.int64(5)))         runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=torch.tensor(5.0)))   TypeError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is tensor(5.).
R144. An image among the three signals of a conditional quantity
  mi(image, rows), encoder='mlp'                                             runs, 0.0000 bits
  conditional_mi(image, rows, given=rows), encoder='mlp'                     RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x36 and 6x8)
  conditional_mi(rows, rows, given=image), encoder='mlp'                     RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x36 and 6x8)
  conditional_mi(rows, image, given=rows), encoder='mlp'                     runs, 0.0002 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(W;Y) in 1). That is the va
  conditional_mi(image, rows, given=image), encoder='mlp'                    RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x36 and 6x8)
  interaction_information(image, rows, rows), encoder='mlp'                  RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x36 and 6x8)
  interaction_information(rows, rows, image), encoder='mlp'                  RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x36 and 6x8)
  mi(image, rows), encoder='cnn'                                             ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  mi(image, rows), encoder='cnn', encoder_y='mlp'                            ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  conditional_mi(image, rows, given=rows), encoder='cnn'                     RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  conditional_mi(image, rows, given=rows), encoder='cnn', encoder_y='mlp'    RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  conditional_mi(rows, rows, given=image), encoder='cnn'                     RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  conditional_mi(rows, rows, given=image), encoder='cnn', encoder_y='mlp'    RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  conditional_mi(rows, image, given=rows), encoder='cnn'                     ValueError: Model(encoder='cnn') reads no images. The rows of `y` have the shape (200, 1, 6, 6). Model(encoder_y='cnn2d') keeps their spatial structure. Model(encoder_y='mlp') reads their C×H×W values as one flat row.
  conditional_mi(rows, image, given=rows), encoder='cnn', encoder_y='mlp'    runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1). That is the
  conditional_mi(image, rows, given=image), encoder='cnn'                    RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  conditional_mi(image, rows, given=image), encoder='cnn', encoder_y='mlp'   RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  interaction_information(image, rows, rows), encoder='cnn'                  RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  interaction_information(image, rows, rows), encoder='cnn', encoder_y='mlp' RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  interaction_information(rows, rows, image), encoder='cnn'                  RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  interaction_information(rows, rows, image), encoder='cnn', encoder_y='mlp' RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  mi(image, rows), encoder='cnn2d'                                           ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `y` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  mi(image, rows), encoder='cnn2d', encoder_y='mlp'                          runs, 0.0000 bits
  conditional_mi(image, rows, given=rows), encoder='cnn2d'                   ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `y` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  conditional_mi(image, rows, given=rows), encoder='cnn2d', encoder_y='mlp'  RuntimeError: Given groups=1, weight of size [8, 2, 3, 3], expected input[1, 64, 2, 5] to have 2 channels, but got 64 channels instead
  conditional_mi(rows, rows, given=image), encoder='cnn2d'                   ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  conditional_mi(rows, rows, given=image), encoder='cnn2d', encoder_y='mlp'  ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  conditional_mi(rows, image, given=rows), encoder='cnn2d'                   ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  conditional_mi(rows, image, given=rows), encoder='cnn2d', encoder_y='mlp'  ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  conditional_mi(image, rows, given=image), encoder='cnn2d'                  ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `y` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  conditional_mi(image, rows, given=image), encoder='cnn2d', encoder_y='mlp' runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(W;Y) in 1). That is the va
  interaction_information(image, rows, rows), encoder='cnn2d'                ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `y` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  interaction_information(image, rows, rows), encoder='cnn2d', encoder_y='mlp' RuntimeError: Given groups=1, weight of size [8, 2, 3, 3], expected input[1, 64, 2, 5] to have 2 channels, but got 64 channels instead
  interaction_information(rows, rows, image), encoder='cnn2d'                ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  interaction_information(rows, rows, image), encoder='cnn2d', encoder_y='mlp' ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  mi(image, rows), encoder='gru'                                             ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  mi(image, rows), encoder='gru', encoder_y='mlp'                            ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  conditional_mi(image, rows, given=rows), encoder='gru'                     ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  conditional_mi(image, rows, given=rows), encoder='gru', encoder_y='mlp'    ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  conditional_mi(rows, rows, given=image), encoder='gru'                     RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  conditional_mi(rows, rows, given=image), encoder='gru', encoder_y='mlp'    RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  conditional_mi(rows, image, given=rows), encoder='gru'                     RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='gru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, image, given=rows), encoder='gru', encoder_y='mlp'    runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1). That is the
  conditional_mi(image, rows, given=image), encoder='gru'                    ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  conditional_mi(image, rows, given=image), encoder='gru', encoder_y='mlp'   ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  interaction_information(image, rows, rows), encoder='gru'                  ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  interaction_information(rows, rows, image), encoder='gru'                  RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  mi(image, rows), encoder='lstm'                                            ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  mi(image, rows), encoder='lstm', encoder_y='mlp'                           ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  conditional_mi(image, rows, given=rows), encoder='lstm'                    ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  conditional_mi(image, rows, given=rows), encoder='lstm', encoder_y='mlp'   ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  conditional_mi(rows, rows, given=image), encoder='lstm'                    RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  conditional_mi(rows, rows, given=image), encoder='lstm', encoder_y='mlp'   RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  conditional_mi(rows, image, given=rows), encoder='lstm'                    RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='lstm') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and
  conditional_mi(rows, image, given=rows), encoder='lstm', encoder_y='mlp'   runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(W;Y) in 1). That is the va
  conditional_mi(image, rows, given=image), encoder='lstm'                   ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  conditional_mi(image, rows, given=image), encoder='lstm', encoder_y='mlp'  ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  interaction_information(image, rows, rows), encoder='lstm'                 ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  interaction_information(rows, rows, image), encoder='lstm'                 RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  mi(image, rows), encoder='tcn'                                             RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  mi(image, rows), encoder='tcn', encoder_y='mlp'                            RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(image, rows, given=rows), encoder='tcn'                     RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  conditional_mi(image, rows, given=rows), encoder='tcn', encoder_y='mlp'    RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  conditional_mi(rows, rows, given=image), encoder='tcn'                     RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  conditional_mi(rows, rows, given=image), encoder='tcn', encoder_y='mlp'    RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  conditional_mi(rows, image, given=rows), encoder='tcn'                     RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, image, given=rows), encoder='tcn', encoder_y='mlp'    runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1). That is the
  conditional_mi(image, rows, given=image), encoder='tcn'                    RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  conditional_mi(image, rows, given=image), encoder='tcn', encoder_y='mlp'   RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  interaction_information(image, rows, rows), encoder='tcn'                  RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  interaction_information(rows, rows, image), encoder='tcn'                  RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
  mi(image, rows), encoder='transformer'                                     RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  mi(image, rows), encoder='transformer', encoder_y='mlp'                    RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  conditional_mi(image, rows, given=rows), encoder='transformer'             RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  conditional_mi(image, rows, given=rows), encoder='transformer', encoder_y='mlp' RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  conditional_mi(rows, rows, given=image), encoder='transformer'             RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  conditional_mi(rows, rows, given=image), encoder='transformer', encoder_y='mlp' RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  conditional_mi(rows, image, given=rows), encoder='transformer'             RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  conditional_mi(rows, image, given=rows), encoder='transformer', encoder_y='mlp' runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1, I(W;Y) in 1).
  conditional_mi(image, rows, given=image), encoder='transformer'            RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  conditional_mi(image, rows, given=image), encoder='transformer', encoder_y='mlp' RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  interaction_information(image, rows, rows), encoder='transformer'          RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  interaction_information(rows, rows, image), encoder='transformer'          RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
  mi(image, rows), encoder='lru'                                             RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  mi(image, rows), encoder='lru', encoder_y='mlp'                            RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(image, rows, given=rows), encoder='lru'                     RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
  conditional_mi(image, rows, given=rows), encoder='lru', encoder_y='mlp'    RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
  conditional_mi(rows, rows, given=image), encoder='lru'                     RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
  conditional_mi(rows, rows, given=image), encoder='lru', encoder_y='mlp'    RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
  conditional_mi(rows, image, given=rows), encoder='lru'                     RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, image, given=rows), encoder='lru', encoder_y='mlp'    runs, 0.0001 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(W;Y) in 1). That is the va
  conditional_mi(image, rows, given=image), encoder='lru'                    RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
  conditional_mi(image, rows, given=image), encoder='lru', encoder_y='mlp'   RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
  interaction_information(image, rows, rows), encoder='lru'                  RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
  interaction_information(rows, rows, image), encoder='lru'                  RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
  mi(image, rows), encoder='deepsets'                                        RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  mi(image, rows), encoder='deepsets', encoder_y='mlp'                       RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  conditional_mi(image, rows, given=rows), encoder='deepsets'                RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
  conditional_mi(image, rows, given=rows), encoder='deepsets', encoder_y='mlp' RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
  conditional_mi(rows, rows, given=image), encoder='deepsets'                RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
  conditional_mi(rows, rows, given=image), encoder='deepsets', encoder_y='mlp' RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
  conditional_mi(rows, image, given=rows), encoder='deepsets'                RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  conditional_mi(rows, image, given=rows), encoder='deepsets', encoder_y='mlp' runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1, I(W;Y) in 1).
  conditional_mi(image, rows, given=image), encoder='deepsets'               RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
  conditional_mi(image, rows, given=image), encoder='deepsets', encoder_y='mlp' RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
  interaction_information(image, rows, rows), encoder='deepsets'             RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
  interaction_information(rows, rows, image), encoder='deepsets'             RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
  rows of two axes as the third signal of an encoder that needs a time axis
  conditional_mi(rows, rows, given=rows of two axes), encoder='gru', encoder_y='mlp'           runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1, I(W;Y) in 1).
  conditional_mi(rows of two axes, rows, given=rows), encoder='gru', encoder_y='mlp'           ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  conditional_mi(rows, rows, given=rows of two axes), encoder='lstm', encoder_y='mlp'          runs, 0.0000 bits
  conditional_mi(rows of two axes, rows, given=rows), encoder='lstm', encoder_y='mlp'          ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  an encoder of torchvision, a network that reads images only
  conditional_mi(image, rows, given=rows), encoder='resnet18', encoder_y='mlp'                 RuntimeError: Given groups=1, weight of size [3, 2, 1, 1], expected input[1, 16, 2, 5] to have 2 channels, but got 16 channels instead
      warns: The images are 32x32. The encoder resizes them to 224x224 with a bilinear upsampling before the network 'resne
  conditional_mi(image, rows, given=image), encoder='resnet18', encoder_y='mlp'                runs, 0.0001 bits
R148. The tie-breaking noise of KSG and data that a caller drew with the seed 0
  x is the first draw of np.random.default_rng(0), independent of the other signal
  ksg_mi(x, constant, exclusion_window=0)                                                  runs, -0.0357 nats
  ksg_mi(x, constant, exclusion_window=0, seed=1)                                          runs, 0.0117 nats
  ksg_mi(x, labels of three values, exclusion_window=0)                                    runs, 0.0333 nats
  ksg_mi(x, labels of three values, exclusion_window=0, seed=1)                            runs, 0.0236 nats
  nmi.mi(x, labels of three values, estimator=nmi.Estimator('ksg', exclusion_window=0))    runs, 0.0025 bits
  x is the second draw of np.random.default_rng(0), independent of the other signal
  ksg_mi(x, constant, exclusion_window=0)                                                  runs, 4.4460 nats
  ksg_mi(x, constant, exclusion_window=0, seed=1)                                          runs, -0.0342 nats
  ksg_mi(x, labels of three values, exclusion_window=0)                                    runs, 2.1212 nats
  ksg_mi(x, labels of three values, exclusion_window=0, seed=1)                            runs, 0.0161 nats
  nmi.mi(x, labels of three values, estimator=nmi.Estimator('ksg', exclusion_window=0))    runs, 0.0000 bits
  x is a draw of np.random.default_rng(148), independent of the other signal
  ksg_mi(x, constant, exclusion_window=0)                                                  runs, -0.0373 nats
  ksg_mi(x, constant, exclusion_window=0, seed=1)                                          runs, -0.0106 nats
  ksg_mi(x, labels of three values, exclusion_window=0)                                    runs, 0.0060 nats
  ksg_mi(x, labels of three values, exclusion_window=0, seed=1)                            runs, -0.0315 nats
  nmi.mi(x, labels of three values, estimator=nmi.Estimator('ksg', exclusion_window=0))    runs, 0.0055 bits
R149. A signal whose channels are all constant
  one channel of the value 0.1 in float64: its standard deviation is 1.39e-17, constant_channels() says False, Standardize gives -1
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float64                    runs, 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are on
  one channel of the value 0.3 in float64: its standard deviation is 1.11e-16, constant_channels() says False, Standardize gives 1
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float64                    runs, 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are on
  one channel of the value 0.7 in float64: its standard deviation is 1.11e-16, constant_channels() says False, Standardize gives 1
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float64                    runs, 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are on
  one channel of the value 5.0 in float64: its standard deviation is 0, constant_channels() says True, Standardize gives 0
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float64                    runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  one channel of the value 0.1 in float32: its standard deviation is 1.49e-08, constant_channels() says False, Standardize gives -1
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float32                    runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  one channel of the value 0.3 in float32: its standard deviation is 0, constant_channels() says True, Standardize gives 0
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float32                    runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  one channel of the value 0.7 in float32: its standard deviation is 1.19e-07, constant_channels() says False, Standardize gives 1
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float32                    runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  one channel of the value 5.0 in float32: its standard deviation is 0, constant_channels() says True, Standardize gives 0
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float32                    runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
R150. A channel that the check of the signals calls constant and that varies
  gaussian_mi(the small channel alone, y)                                                  runs, 0.3595 nats
  x has a channel of the scale 1 and a channel of the scale 1e-06, and y is the small channel plus noise
  gaussian_mi(x, y)                                                                        runs, 0.3596 nats
  ksg_mi(x, y)                                                                             runs, 0.3670 nats
  nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))                                        runs, 0.5187 bits
      warns: The standard deviations of the channels of the signal `x` span a factor of 9.9e+05, more than Preprocessing(wa
  nmi.mi(x, y, estimator=nmi.Estimator('ksg'))                                             runs, 0.5294 bits
      warns: The standard deviations of the channels of the signal `x` span a factor of 9.9e+05, more than Preprocessing(wa
  x has a channel of the scale 1 and a channel of the scale 1e-08, and y is the small channel plus noise
  gaussian_mi(x, y)                                                                        runs, 0.3596 nats
  ksg_mi(x, y)                                                                             runs, 0.3670 nats
  nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))                                        runs, 0.5187 bits
      warns: The standard deviations of the channels of the signal `x` span a factor of 9.9e+07, more than Preprocessing(wa
  nmi.mi(x, y, estimator=nmi.Estimator('ksg'))                                             runs, 0.5294 bits
      warns: The standard deviations of the channels of the signal `x` span a factor of 9.9e+07, more than Preprocessing(wa
  x has a channel of the scale 1 and a channel of the scale 1e-09, and y is the small channel plus noise
  gaussian_mi(x, y)                                                                        runs, 0.3596 nats
  ksg_mi(x, y)                                                                             runs, 0.0233 nats
  nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))                                        runs, 0.5187 bits
      warns: The signal `x` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transfo
  nmi.mi(x, y, estimator=nmi.Estimator('ksg'))                                             runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transfo
R151. Rows of five axes
  mi(x of the shape (200, 1, 2, 3, 4), y), encoder='mlp', encoder_y='mlp'                  RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x24 and 2x8)
  mi(x of the shape (200, 1, 2, 3, 4), y), encoder='cnn2d', encoder_y='mlp'                ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 1, 2, 3, 4). Pass the im
  mi(x of the shape (200, 1, 2, 3, 4), y), encoder='gru', encoder_y='mlp'                  ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window

OUTPUT_AFTER (step F-77)

R66. A constant channel in the Gaussian estimator and in KSG
  independent rows of float64: each signal has a channel of noise and a constant channel (0.1, 0.3, 0.7)
  gaussian_mi(x, y), float64                                                     runs, 0.0000 nats
  gaussian_mi(x, y) without the constant channels, float64                       runs, 0.0000 nats
  gaussian_mi(x, y, ridge_fraction=0), float64                                   ValueError: The covariance of the rows is singular, because some channels are linear combinations of the others. nmi.Estimator('gaussian', rid
  gaussian_cmi(x, y, z), float64                                                 runs, 0.0000 nats
  gaussian_cmi(x, y, z) without the constant channels, float64                   runs, 0.0000 nats
  ksg_mi(x, y), float64                                                          runs, -0.0005 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Y's values in column 1 tie with another row's. That share is above
  ksg_mi(x, y) without the constant channels, float64                            runs, -0.0002 nats
  ksg_cmi(x, y, z), float64                                                      runs, -0.0188 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Y's values in column 1 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Z's values in column 1 tie with another row's. That share is above
  ksg_cmi(x, y, z) without the constant channels, float64                        runs, -0.0065 nats
  dependent rows of float64: y is x plus noise, and each signal has a constant channel
  gaussian_mi(x, y), float64                                                     runs, 0.3401 nats
  gaussian_mi(x, y) without the constant channels, float64                       runs, 0.3401 nats
  ksg_mi(x, y), float64                                                          runs, 0.3136 nats
  ksg_mi(x, y) without the constant channels, float64                            runs, 0.3399 nats
  through the functions of the library, float64
  nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))                              runs, 0.0000 bits
  nmi.conditional_mi(x, y, given=z, estimator=nmi.Estimator('gaussian'))         runs, 0.0000 bits
  nmi.mi(x, y, estimator=nmi.Estimator('ksg'))                                   runs, 0.0052 bits
  nmi.conditional_mi(x, y, given=z, estimator=nmi.Estimator('ksg'))              runs, 0.0000 bits
  independent rows of float32: each signal has a channel of noise and a constant channel (0.1, 0.3, 0.7)
  gaussian_mi(x, y), float32                                                     runs, 0.0000 nats
  gaussian_mi(x, y) without the constant channels, float32                       runs, 0.0000 nats
  gaussian_mi(x, y, ridge_fraction=0), float32                                   ValueError: The covariance of the rows is singular, because some channels are linear combinations of the others. nmi.Estimator('gaussian', rid
  gaussian_cmi(x, y, z), float32                                                 runs, 0.0000 nats
  gaussian_cmi(x, y, z) without the constant channels, float32                   runs, 0.0000 nats
  ksg_mi(x, y), float32                                                          runs, -0.0005 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Y's values in column 1 tie with another row's. That share is above
  ksg_mi(x, y) without the constant channels, float32                            runs, -0.0002 nats
  ksg_cmi(x, y, z), float32                                                      runs, -0.0188 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Y's values in column 1 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Z's values in column 1 tie with another row's. That share is above
  ksg_cmi(x, y, z) without the constant channels, float32                        runs, -0.0065 nats
  dependent rows of float32: y is x plus noise, and each signal has a constant channel
  gaussian_mi(x, y), float32                                                     runs, 0.3401 nats
  gaussian_mi(x, y) without the constant channels, float32                       runs, 0.3401 nats
  ksg_mi(x, y), float32                                                          runs, 0.3136 nats
  ksg_mi(x, y) without the constant channels, float32                            runs, 0.3399 nats
  through the functions of the library, float32
  nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))                              runs, 0.0000 bits
  nmi.conditional_mi(x, y, given=z, estimator=nmi.Estimator('gaussian'))         runs, 0.0000 bits
  nmi.mi(x, y, estimator=nmi.Estimator('ksg'))                                   runs, 0.0052 bits
  nmi.conditional_mi(x, y, given=z, estimator=nmi.Estimator('ksg'))              runs, 0.0000 bits
  signals in a small unit, 64 bits: x is noise of the scale 1e-12 in two channels, y is its first channel plus noise
  gaussian_mi(x, y)                                                              runs, 0.3509 nats
  gaussian_mi(x, y) in the unit 1                                                runs, 0.3509 nats
  ksg_mi(x, y)                                                                   runs, 0.3645 nats
  ksg_mi(x, y) in the unit 1                                                     runs, 0.3645 nats
  gaussian_mi(x with a constant channel of 0.1, y)                               runs, 0.3509 nats
  ksg_mi(x with a constant channel of 0.1, y)                                    runs, 0.3586 nats
  a channel that varies little beside one that varies much, 64 bits: x has the scales 1 and 1e-6
  gaussian_mi(x, y), y is the small channel plus noise                           runs, 0.3261 nats
  ksg_mi(x, y), y is the small channel plus noise                                runs, 0.3371 nats
R146. Rows without a channel that varies
  the direct functions on 300 rows of float32: three constant signals (0.7, 0.3, 0.1) and a signal of noise
  ksg_mi(constant, constant), float32                                            ValueError: KSG takes its exclusion window from the autocorrelation time of the rows (nmi.Estimator('ksg', exclusion_window='auto'), the default). No column of these rows varies, so the rows have no autocorrelation time. Rows that do not vary carry no information. Give the call rows that vary, or a number as exclusion_window in nmi.Estimator('ksg', ...).
  ksg_mi(constant, constant, exclusion_window=0), float32                        runs, -0.0357 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
  ksg_cmi(constant, constant, constant), float32                                 ValueError: KSG takes its exclusion window from the autocorrelation time of the rows (nmi.Estimator('ksg', exclusion_window='auto'), the default). No column of these rows varies, so the rows have no autocorrelation time. Rows that do not vary carry no information. Give the call rows that vary, or a number as exclusion_window in nmi.Estimator('ksg', ...).
  ksg_cmi(constant, constant, constant, exclusion_window=0), float32             runs, -0.0220 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimato
  ksg_mi(noise, constant), float32                                               runs, -0.0007 nats
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
  ksg_cmi(noise, noise, constant), float32                                       runs, -0.0471 nats
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimato
  gaussian_mi(constant, constant), float32                                       runs, 0.0000 nats
  gaussian_cmi(constant, constant, constant), float32                            runs, 0.0000 nats
  gaussian_mi(noise, constant), float32                                          runs, 0.0000 nats
  the direct functions on 300 rows of float64: three constant signals (0.7, 0.3, 0.1) and a signal of noise
  ksg_mi(constant, constant), float64                                            ValueError: KSG takes its exclusion window from the autocorrelation time of the rows (nmi.Estimator('ksg', exclusion_window='auto'), the default). No column of these rows varies, so the rows have no autocorrelation time. Rows that do not vary carry no information. Give the call rows that vary, or a number as exclusion_window in nmi.Estimator('ksg', ...).
  ksg_mi(constant, constant, exclusion_window=0), float64                        runs, -0.0357 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
  ksg_cmi(constant, constant, constant), float64                                 ValueError: KSG takes its exclusion window from the autocorrelation time of the rows (nmi.Estimator('ksg', exclusion_window='auto'), the default). No column of these rows varies, so the rows have no autocorrelation time. Rows that do not vary carry no information. Give the call rows that vary, or a number as exclusion_window in nmi.Estimator('ksg', ...).
  ksg_cmi(constant, constant, constant, exclusion_window=0), float64             runs, -0.0220 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimato
  ksg_mi(noise, constant), float64                                               runs, -0.0100 nats
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
  ksg_cmi(noise, noise, constant), float64                                       runs, -0.0322 nats
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimato
  gaussian_mi(constant, constant), float64                                       runs, 0.0000 nats
  gaussian_cmi(constant, constant, constant), float64                            runs, 0.0000 nats
  gaussian_mi(noise, constant), float64                                          runs, 0.0000 nats
  the functions of the library on 300 rows of 32 bits
  nmi.mi(constant, constant, estimator=ksg)                                                            ValueError: KSG takes its exclusion window from the autocorrelation time of the rows (nmi.Estimator('ksg', exclusion_window='auto'), the default). No column of these rows varies, so the rows have no autocorrelation time. Rows that do not vary carry no information. Give the call rows that vary, or a number as exclusion_window in nmi.Estimator('ksg', ...).
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
      warns: The signal `y` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  nmi.mi(constant, constant, estimator=ksg with exclusion_window=0)                                    runs, 0.0089 bits
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
      warns: The signal `y` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  nmi.mi(noise, constant, estimator=ksg)                                                               runs, 0.0576 bits
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
      warns: The signal `y` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  active_information_storage(constant, history_window=2, estimator=ksg)                                ValueError: KSG takes its exclusion window from the autocorrelation time of the rows (nmi.Estimator('ksg', exclusion_window='auto'), the default). No column of these rows varies, so the rows have no autocorrelation time. Rows that do not vary carry no information. Give the call rows that vary, or a number as exclusion_window in nmi.Estimator('ksg', ...).
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  active_information_storage(constant, history_window=2, estimator=ksg with exclusion_window=0)        runs, 0.0000 bits
      warns: KSG assumes continuous values, and 100% of X's values in column 0 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  active_information_storage(noise and constant, history_window=2, estimator=ksg)                      runs, 0.0000 bits
      warns: KSG assumes continuous values, and 100% of X's values in column 2 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Y's values in column 1 tie with another row's. That share is above
      warns: The signal `x` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transfo
  transfer_entropy(source=noise, target=constant, history_window=2, estimator=ksg)                     ValueError: KSG takes its exclusion window from the autocorrelation time of the rows (nmi.Estimator('ksg', exclusion_window='auto'), the default). No column of these rows varies, so the rows have no autocorrelation time. Rows that do not vary carry no information. Give the call rows that vary, or a number as exclusion_window in nmi.Estimator('ksg', ...).
      warns: The signal `target` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_tr
  transfer_entropy(source=noise, target=constant, history_window=2, estimator=ksg with exclusion_window=0) runs, 0.0000 bits
      warns: 'KSG assumes continuous values, and 100% of X's values in column 0 tie with another row's' was raised 2 times
      warns: 'KSG assumes continuous values, and 100% of Y's values tie with another row's' was raised 3 times in this call
      warns: KSG assumes continuous values, and 100% of X's values in column 0 tie with another row's. That share is above
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimato
      warns: KSG assumes continuous values, and 100% of Z's values in column 0 tie with another row's. That share is above
      warns: The signal `target` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_tr
  transfer_entropy(source=constant, target=noise, history_window=2, estimator=ksg)                     runs, 0.0000 bits
      warns: KSG assumes continuous values, and 100% of X's values in column 0 tie with another row's. That share is above
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_tr
  nmi.mi(constant, constant, estimator=gaussian)                                                       runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
      warns: The signal `y` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  active_information_storage(constant, history_window=2, estimator=gaussian)                           runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
R67. Rows of another form than the rows of the training in extract_embeddings()
  a network of X with 3 channels of 6 values and of Y with 2 channels of 6 values (window_size=6)
    use_input_scaling=True  mlp         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  mlp         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=True  mlp         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  mlp         x with more values (3, 9): ValueError of the library: cannot read rows of the shapes (5, 3, 9) and (5, 2, 6). It was
    use_input_scaling=True  mlp         x with fewer values (3, 4): ValueError of the library: cannot read rows of the shapes (5, 3, 4) and (5, 2, 6). It was
    use_input_scaling=True  mlp         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  mlp         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  mlp         x with a fourth axis of one entry (3, 6, 1): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=True  mlp         x with the values on a fourth axis (3, 2, 3): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=True  mlp         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=True  cnn         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  cnn         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=True  cnn         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  cnn         x with more values (3, 9): ValueError of the library: cannot read rows of the shapes (5, 3, 9) and (5, 2, 6). It was
    use_input_scaling=True  cnn         x with fewer values (3, 4): ValueError of the library: cannot read rows of the shapes (5, 3, 4) and (5, 2, 6). It was
    use_input_scaling=True  cnn         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  cnn         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  cnn         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=True  cnn         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=True  cnn         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=True  gru         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  gru         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=True  gru         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  gru         x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  gru         x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  gru         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  gru         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  gru         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=True  gru         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=True  gru         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=True  lstm        the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  lstm        x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=True  lstm        x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  lstm        x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  lstm        x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  lstm        x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  lstm        x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  lstm        x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=True  lstm        x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=True  lstm        y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=True  tcn         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  tcn         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=True  tcn         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  tcn         x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  tcn         x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  tcn         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  tcn         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  tcn         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=True  tcn         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=True  tcn         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=True  transformer the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  transformer x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=True  transformer x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  transformer x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  transformer x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  transformer x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  transformer x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  transformer x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=True  transformer x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=True  transformer y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=True  lru         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  lru         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=True  lru         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=True  lru         x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  lru         x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  lru         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=True  lru         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=True  lru         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=True  lru         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=True  lru         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False mlp         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False mlp         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False mlp         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False mlp         x with more values (3, 9): ValueError of the library: cannot read rows of the shapes (5, 3, 9) and (5, 2, 6). It was
    use_input_scaling=False mlp         x with fewer values (3, 4): ValueError of the library: cannot read rows of the shapes (5, 3, 4) and (5, 2, 6). It was
    use_input_scaling=False mlp         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False mlp         x with flat rows (18,): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False mlp         x with a fourth axis of one entry (3, 6, 1): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False mlp         x with the values on a fourth axis (3, 2, 3): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False mlp         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False cnn         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False cnn         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False cnn         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False cnn         x with more values (3, 9): ValueError of the library: cannot read rows of the shapes (5, 3, 9) and (5, 2, 6). It was
    use_input_scaling=False cnn         x with fewer values (3, 4): ValueError of the library: cannot read rows of the shapes (5, 3, 4) and (5, 2, 6). It was
    use_input_scaling=False cnn         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False cnn         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=False cnn         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=False cnn         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=False cnn         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False gru         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False gru         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False gru         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False gru         x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False gru         x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False gru         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False gru         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=False gru         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=False gru         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=False gru         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False lstm        the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False lstm        x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False lstm        x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False lstm        x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False lstm        x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False lstm        x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False lstm        x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=False lstm        x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=False lstm        x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=False lstm        y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False tcn         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False tcn         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False tcn         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False tcn         x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False tcn         x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False tcn         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False tcn         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=False tcn         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=False tcn         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=False tcn         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False transformer the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False transformer x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False transformer x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False transformer x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False transformer x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False transformer x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False transformer x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=False transformer x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=False transformer x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=False transformer y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
    use_input_scaling=False lru         the form of the training (3, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False lru         x with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 1, 6) and (5, 2, 6). It was
    use_input_scaling=False lru         x with the two axes exchanged (6, 3): ValueError of the library: cannot read rows of the shapes (5, 6, 3) and (5, 2, 6). It was
    use_input_scaling=False lru         x with more values (3, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False lru         x with fewer values (3, 4): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False lru         x with more channels (4, 6): ValueError of the library: cannot read rows of the shapes (5, 4, 6) and (5, 2, 6). It was
    use_input_scaling=False lru         x with flat rows (18,): ValueError of the library: cannot read rows of the shapes (5, 18) and (5, 2, 6). It was t
    use_input_scaling=False lru         x with a fourth axis of one entry (3, 6, 1): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 1) and (5, 2, 6). It
    use_input_scaling=False lru         x with the values on a fourth axis (3, 2, 3): ValueError of the library: cannot read rows of the shapes (5, 3, 2, 3) and (5, 2, 6). It
    use_input_scaling=False lru         y with one channel (1, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6) and (5, 1, 6). It was
  rows of two axes and rows of one axis
    mlp         a network of 1 channel of 6 values, rows (5, 1, 6): embeddings (5, 4) and (5, 4)
    mlp           x of the shape (5, 6): embeddings (5, 4) and (5, 4), the values of the form of the training
    mlp         a network of 4 channels of 1 value, rows (5, 4, 1): embeddings (5, 4) and (5, 4)
    mlp           x and y of the shape (5, 4): embeddings (5, 4) and (5, 4), the values of the form of the training
    mlp           x of the shape (5, 1): ValueError of the library: cannot read rows of the shapes (5, 1) and (5, 4). It was train
    cnn         a network of 1 channel of 6 values, rows (5, 1, 6): embeddings (5, 4) and (5, 4)
    cnn           x of the shape (5, 6): ValueError of the library: cannot read rows of the shapes (5, 6) and (5, 1, 6). It was tr
    cnn         a network of 4 channels of 1 value, rows (5, 4, 1): embeddings (5, 4) and (5, 4)
    cnn           x and y of the shape (5, 4): ValueError of the library: cannot read rows of the shapes (5, 4) and (5, 4). It was train
    cnn           x of the shape (5, 1): ValueError of the library: cannot read rows of the shapes (5, 1) and (5, 4). It was train
    gru         a network of 1 channel of 6 values, rows (5, 1, 6): embeddings (5, 4) and (5, 4)
    gru           x of the shape (5, 6): ValueError of the library: cannot read rows of the shapes (5, 6) and (5, 1, 6). It was tr
    tcn         a network of 1 channel of 6 values, rows (5, 1, 6): embeddings (5, 4) and (5, 4)
    tcn           x of the shape (5, 6): ValueError of the library: cannot read rows of the shapes (5, 6) and (5, 1, 6). It was tr
    tcn         a network of 4 channels of 1 value, rows (5, 4, 1): embeddings (5, 4) and (5, 4)
    tcn           x and y of the shape (5, 4): ValueError of the library: cannot read rows of the shapes (5, 4) and (5, 4). It was train
    tcn           x of the shape (5, 1): ValueError of the library: cannot read rows of the shapes (5, 1) and (5, 4). It was train
    transformer a network of 1 channel of 6 values, rows (5, 1, 6): embeddings (5, 4) and (5, 4)
    transformer   x of the shape (5, 6): ValueError of the library: cannot read rows of the shapes (5, 6) and (5, 1, 6). It was tr
    transformer a network of 4 channels of 1 value, rows (5, 4, 1): embeddings (5, 4) and (5, 4)
    transformer   x and y of the shape (5, 4): ValueError of the library: cannot read rows of the shapes (5, 4) and (5, 4). It was train
    transformer   x of the shape (5, 1): ValueError of the library: cannot read rows of the shapes (5, 1) and (5, 4). It was train
    lru         a network of 1 channel of 6 values, rows (5, 1, 6): embeddings (5, 4) and (5, 4)
    lru           x of the shape (5, 6): ValueError of the library: cannot read rows of the shapes (5, 6) and (5, 1, 6). It was tr
    lru         a network of 4 channels of 1 value, rows (5, 4, 1): embeddings (5, 4) and (5, 4)
    lru           x and y of the shape (5, 4): ValueError of the library: cannot read rows of the shapes (5, 4) and (5, 4). It was train
    lru           x of the shape (5, 1): ValueError of the library: cannot read rows of the shapes (5, 1) and (5, 4). It was train
    mlp         a network of 1 channel of 1 value, rows (5, 1): embeddings (5, 4) and (5, 4)
    mlp           x and y of the shape (5,): ValueError of the library: cannot read rows of the shapes (5,) and (5,). It was trained o
  a network of images: X has the shape (1, 6, 6) and Y has 2 channels
    use_input_scaling=True  cnn2d  the form of the training (1, 6, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  cnn2d  x of the form (1, 8, 8): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  cnn2d  x of the form (1, 4, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=True  cnn2d  x of the form (1, 36): ValueError of the library: cannot read rows of the shapes (5, 1, 36) and (5, 2). It was t
    use_input_scaling=True  cnn2d  x of the form (36,): ValueError of the library: cannot read rows of the shapes (5, 36) and (5, 2). It was trai
    use_input_scaling=True  cnn2d  x of the form (3, 6, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 6) and (5, 2). It was
    use_input_scaling=True  cnn2d  x of the form (6, 6): ValueError of the library: cannot read rows of the shapes (5, 6, 6) and (5, 2). It was tr
    use_input_scaling=True  mlp    the form of the training (1, 6, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=True  mlp    x of the form (1, 8, 8): ValueError of the library: cannot read rows of the shapes (5, 1, 8, 8) and (5, 2). It was
    use_input_scaling=True  mlp    x of the form (1, 4, 9): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=True  mlp    x of the form (1, 36): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=True  mlp    x of the form (36,): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=True  mlp    x of the form (3, 6, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 6) and (5, 2). It was
    use_input_scaling=True  mlp    x of the form (6, 6): ValueError of the library: cannot read rows of the shapes (5, 6, 6) and (5, 2). It was tr
    use_input_scaling=False cnn2d  the form of the training (1, 6, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False cnn2d  x of the form (1, 8, 8): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False cnn2d  x of the form (1, 4, 9): embeddings (5, 4) and (5, 4), other values
    use_input_scaling=False cnn2d  x of the form (1, 36): ValueError of the library: cannot read rows of the shapes (5, 1, 36) and (5, 2). It was t
    use_input_scaling=False cnn2d  x of the form (36,): ValueError of the library: cannot read rows of the shapes (5, 36) and (5, 2). It was trai
    use_input_scaling=False cnn2d  x of the form (3, 6, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 6) and (5, 2). It was
    use_input_scaling=False cnn2d  x of the form (6, 6): ValueError of the library: cannot read rows of the shapes (5, 6, 6) and (5, 2). It was tr
    use_input_scaling=False mlp    the form of the training (1, 6, 6): embeddings (5, 4) and (5, 4)
    use_input_scaling=False mlp    x of the form (1, 8, 8): ValueError of the library: cannot read rows of the shapes (5, 1, 8, 8) and (5, 2). It was
    use_input_scaling=False mlp    x of the form (1, 4, 9): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False mlp    x of the form (1, 36): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False mlp    x of the form (36,): embeddings (5, 4) and (5, 4), the values of the form of the training
    use_input_scaling=False mlp    x of the form (3, 6, 6): ValueError of the library: cannot read rows of the shapes (5, 3, 6, 6) and (5, 2). It was
    use_input_scaling=False mlp    x of the form (6, 6): ValueError of the library: cannot read rows of the shapes (5, 6, 6) and (5, 2). It was tr
  the network of the joint term of conditional_mi(x, y, given=w): X is a pair of 3 and 2 channels of 6 values
    the form of the training ((3, 6), (2, 6)): embeddings (5, 4) and (5, 4)
    the first part with one channel: ValueError of the library: cannot read rows of the shapes ((5, 1, 6), (5, 2, 6)) and (5,
    the second part with one channel: ValueError of the library: cannot read rows of the shapes ((5, 3, 6), (5, 1, 6)) and (5,
    the second part with three channels: ValueError of the library: cannot read rows of the shapes ((5, 3, 6), (5, 3, 6)) and (5,
    the two parts exchanged: ValueError of the library: cannot read rows of the shapes ((5, 2, 6), (5, 3, 6)) and (5,
  DeepSets on the padded times of spikes: X has 3 trains and Y has 2 trains (window_size=1.0)
    the rows of the call (3, 15): embeddings (5, 4) and (5, 4)
    x with three more slots of padding (3, 18): embeddings (5, 4) and (5, 4), the values of the form of the training
    x with one slot of padding fewer (3, 14): embeddings (5, 4) and (5, 4), the values of the form of the training
    x with one train (1, ...): ValueError of the library: cannot read rows of the shapes (5, 1, 15) and (5, 2, 16). It w
    x with four trains (4, ...): ValueError of the library: cannot read rows of the shapes (5, 4, 15) and (5, 2, 16). It w
R68. Four settings of a model that a call accepts
  (a) Model(use_decoder=True) on images
  mi(image, rows), encoder='mlp', encoder_y='mlp', outputs 'linear'                      runs, 0.0005 bits, reconstruction loss 0.0020
  mi(image, image), encoder='mlp', encoder_y='mlp', outputs 'linear'                     runs, 0.0011 bits, reconstruction loss 0.0031
  mi(image, image), encoder='mlp', encoder_y='mlp', outputs 'softmax'                    runs, 0.0012 bits, reconstruction loss 0.0000
  mi(rows, image), encoder='mlp', encoder_y='mlp', outputs 'linear'                      runs, 0.0009 bits, reconstruction loss 0.0021
  conditional_mi(image, rows, given=image), encoder='mlp', encoder_y='mlp', outputs 'linear' runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1). That is the
  mi(image, rows), encoder='cnn2d', encoder_y='mlp', outputs 'linear'                    runs, 0.0000 bits, reconstruction loss 0.0021
  mi(image, image), encoder='cnn2d', encoder_y='mlp', outputs 'linear'                   runs, 0.0001 bits, reconstruction loss 0.0030
  mi(image, image), encoder='cnn2d', encoder_y='mlp', outputs 'softmax'                  runs, 0.0001 bits, reconstruction loss 0.0000
  mi(rows, image), encoder='cnn2d', encoder_y='mlp', outputs 'linear'                    ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape
  conditional_mi(image, rows, given=image), encoder='cnn2d', encoder_y='mlp', outputs 'linear' runs, 0.0000 bits
      warns: Conditional MI has an error-amplification factor of 31.0x, which reaches Evaluation(warn_error_amplification_a
  (a) images that are not square, of the shape (1, 4, 9)
  mi(image, rows), encoder='mlp', encoder_y='mlp'                                        runs, 0.0000 bits, reconstruction loss 0.0020
  mi(image, image), encoder='mlp', encoder_y='mlp'                                       runs, 0.0015 bits, reconstruction loss 0.0031
  conditional_mi(image, rows, given=image), encoder='mlp', encoder_y='mlp'               runs, 0.0001 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(W;Y) in 1). That is the va
  conditional_mi(image, rows, given=rows), encoder='mlp', encoder_y='mlp'                runs, 0.0000 bits
  mi(image, rows), encoder='cnn2d', encoder_y='mlp'                                      runs, 0.0000 bits, reconstruction loss 0.0020
  mi(image, image), encoder='cnn2d', encoder_y='mlp'                                     runs, 0.0001 bits, reconstruction loss 0.0030
  conditional_mi(image, rows, given=image), encoder='cnn2d', encoder_y='mlp'             runs, 0.0000 bits
  conditional_mi(image, rows, given=rows), encoder='cnn2d', encoder_y='mlp'              ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `given` are of the shape (200, 2, 6). Pass the imag
  (a) an image of one row of pixels, of the shape (1, 1, 8)
  mi(image, rows), encoder='mlp'                                                         runs, 0.000000 bits, reconstruction loss 0.002167
  mi(the same values as rows of the shape (1, 8), rows), encoder='mlp'                   runs, 0.000000 bits, reconstruction loss 0.002167
  the loss of a reconstruction that equals each of four images of the values 0, 1, 2 and 3 runs, 0.0000
  (a) images of three channels with one channel set in each pixel, outputs 'softmax'
  mi(image, image), encoder='mlp'                                                        runs, 0.0021 bits, reconstruction loss 0.0022
  mi(image, image), encoder='cnn2d'                                                      runs, 0.0000 bits, reconstruction loss 0.0022
  (a) a class of the caller that reads an image as one flat row
  mi(image, rows), custom_encoder=Flat                                                   runs, 0.0000 bits, reconstruction loss 0.0021
  (b) Model(kernel_size=1)
  mi(rows, rows), encoder='tcn', kernel_size=1, use_decoder=False                        runs, 0.0015 bits
  mi(rows, rows), encoder='tcn', kernel_size=3, use_decoder=False                        runs, 0.0013 bits
  mi(rows, rows), encoder='tcn', kernel_size=1, use_decoder=True                         runs, 0.0015 bits, reconstruction loss 0.0029
  mi(rows, rows), encoder='tcn', kernel_size=3, use_decoder=True                         runs, 0.0014 bits, reconstruction loss 0.0029
  mi(rows, rows), encoder='cnn', kernel_size=1, use_decoder=False                        runs, 0.0008 bits
  mi(rows, rows), encoder='cnn', kernel_size=3, use_decoder=False                        runs, 0.0002 bits
  mi(rows, rows), encoder='cnn', kernel_size=1, use_decoder=True                         runs, 0.0007 bits, reconstruction loss 0.0029
  mi(rows, rows), encoder='cnn', kernel_size=3, use_decoder=True                         runs, 0.0002 bits, reconstruction loss 0.0029
  (c) Model(encoder='transformer') with an odd hidden_dim
  mi(rows, rows), hidden_dim=15, n_heads=3, use_decoder=False                            runs, 0.0263 bits
  mi(rows, rows), hidden_dim=15, n_heads=3, use_decoder=True                             runs, 0.0227 bits, reconstruction loss 0.0042
  mi(rows, rows), hidden_dim=9, n_heads=3, use_decoder=False                             runs, 0.0122 bits
  mi(rows, rows), hidden_dim=5, n_heads=1, use_decoder=False                             runs, 0.0079 bits
  mi(rows, rows), hidden_dim=5, n_heads=5, use_decoder=False                             runs, 0.0059 bits
  mi(rows, rows), hidden_dim=1, n_heads=1, use_decoder=False                             runs, 0.0000 bits
  mi(rows, rows), hidden_dim=16, n_heads=4, use_decoder=False                            runs, 0.0317 bits
  mi(rows, rows), hidden_dim=16, n_heads=4, use_decoder=True                             runs, 0.0289 bits, reconstruction loss 0.0037
  mi(rows, rows), hidden_dim=15, n_heads=4, use_decoder=False                            ValueError: nmi.Model(hidden_dim=...) must be a multiple of nmi.Model(n_heads=4). It is 15.
  (d) Model(dropout=1.0)
  mi(rows, rows), encoder='lru', dropout=1.0                                             runs, 0.0007 bits
  mi(rows, rows), encoder='lru', dropout=0.5                                             runs, 0.0006 bits
  mi(rows, rows), encoder='mlp', dropout=1.0                                             runs, 0.0000 bits
  mi(rows, rows), encoder='gru', dropout=1.0                                             runs, 0.0003 bits
  mi(rows, rows), encoder='lstm', dropout=1.0                                            runs, 0.0001 bits
  mi(rows, rows), encoder='tcn', dropout=1.0                                             runs, 0.0013 bits
  mi(rows, rows), encoder='transformer', dropout=1.0                                     runs, 0.0091 bits
R69. A value of clip in a direct call of smile_lower_bound() and through nmi.Estimator('smile', clip=...)
  smile_lower_bound(scores, clip=5.0)                  runs, -3.3213 nats
  smile_lower_bound(scores, clip=5)                    runs, -3.3213 nats
  smile_lower_bound(scores, clip=None)                 runs, -3.3213 nats
  smile_lower_bound(scores, clip='none')               runs, -5.7088 nats
  smile_lower_bound(scores, clip=float("inf"))         runs, -5.7088 nats
  smile_lower_bound(scores, clip=0.0)                  runs, -0.7164 nats
  smile_lower_bound(scores, clip=1)                    runs, -1.1358 nats
  smile_lower_bound(scores, clip=True)                 TypeError: smile_lower_bound(clip=...) must be a number of at least 0.0 or 'none'. It is True.
  smile_lower_bound(scores, clip=-1.0)                 ValueError: smile_lower_bound(clip=...) must be a number of at least 0.0 or 'none'. It is -1.0.
  smile_lower_bound(scores, clip=float("nan"))         ValueError: smile_lower_bound(clip=...) must be a number of at least 0.0 or 'none'. It is nan.
  smile_lower_bound(scores, clip='None')               ValueError: smile_lower_bound(clip=...) must be a number of at least 0.0 or 'none'. It is 'None'.
  smile_lower_bound(scores, clip='off')                ValueError: smile_lower_bound(clip=...) must be a number of at least 0.0 or 'none'. It is 'off'.
  smile_lower_bound(scores, clip=[5.0])                TypeError: smile_lower_bound(clip=...) must be a number of at least 0.0 or 'none'. It is [5.0].
  smile_lower_bound(scores, clip=np.float32(5.0))      runs, -3.3213 nats
  smile_lower_bound(scores, clip=np.int64(5))          runs, -3.3213 nats
  smile_lower_bound(scores, clip=torch.tensor(5.0))    TypeError: smile_lower_bound(clip=...) must be a number of at least 0.0 or 'none'. It is tensor(5.).
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=5.0))                 runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=5))                   runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=None))                runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip='none'))              runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=float("inf")))        runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=0.0))                 runs, 0.0028 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=1))                   runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=True))                TypeError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is True.
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=-1.0))                ValueError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is -1.0.
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=float("nan")))        ValueError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is nan.
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip='None'))              ValueError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is 'None'.
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip='off'))               ValueError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is 'off'.
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=[5.0]))               TypeError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is [5.0].
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=np.float32(5.0)))     runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=np.int64(5)))         runs, 0.0026 bits
  nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=torch.tensor(5.0)))   TypeError: nmi.Estimator('smile', clip=...) must be a number of at least 0.0 or 'none'. It is tensor(5.).
R144. An image among the three signals of a conditional quantity
  mi(image, rows), encoder='mlp'                                             runs, 0.0000 bits
  conditional_mi(image, rows, given=rows), encoder='mlp'                     runs, 0.0000 bits
      warns: Conditional MI has an error-amplification factor of 255.0x, which reaches Evaluation(warn_error_amplification_
  conditional_mi(rows, rows, given=image), encoder='mlp'                     runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1, I(W;Y) in 1).
  conditional_mi(rows, image, given=rows), encoder='mlp'                     runs, 0.0002 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(W;Y) in 1). That is the va
  conditional_mi(image, rows, given=image), encoder='mlp'                    runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1, I(W;Y) in 1).
  interaction_information(image, rows, rows), encoder='mlp'                  runs, -0.0007 bits
      warns: Interaction information: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1). Tha
      warns: The terms of Interaction information (... bits) are in an impossible order. The joint term I(X,W;Y)=0.0000 cam
  interaction_information(rows, rows, image), encoder='mlp'                  runs, 0.0001 bits
      warns: Interaction information has an error-amplification factor of 10.3x, which reaches Evaluation(warn_error_amplif
      warns: Interaction information: a term learned nothing distinguishable from zero and enters as 0 (I(W;Y) in 1). That
  mi(image, rows), encoder='cnn'                                             ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  mi(image, rows), encoder='cnn', encoder_y='mlp'                            ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  conditional_mi(image, rows, given=rows), encoder='cnn'                     ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  conditional_mi(image, rows, given=rows), encoder='cnn', encoder_y='mlp'    ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  conditional_mi(rows, rows, given=image), encoder='cnn'                     ValueError: Model(encoder='cnn') reads no images. The rows of `given` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  conditional_mi(rows, rows, given=image), encoder='cnn', encoder_y='mlp'    ValueError: Model(encoder='cnn') reads no images. The rows of `given` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  conditional_mi(rows, image, given=rows), encoder='cnn'                     ValueError: Model(encoder='cnn') reads no images. The rows of `y` have the shape (200, 1, 6, 6). Model(encoder_y='cnn2d') keeps their spatial structure. Model(encoder_y='mlp') reads their C×H×W values as one flat row.
  conditional_mi(rows, image, given=rows), encoder='cnn', encoder_y='mlp'    runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1). That is the
  conditional_mi(image, rows, given=image), encoder='cnn'                    ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  conditional_mi(image, rows, given=image), encoder='cnn', encoder_y='mlp'   ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  interaction_information(image, rows, rows), encoder='cnn'                  ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  interaction_information(image, rows, rows), encoder='cnn', encoder_y='mlp' ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  interaction_information(rows, rows, image), encoder='cnn'                  ValueError: Model(encoder='cnn') reads no images. The rows of `w` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  interaction_information(rows, rows, image), encoder='cnn', encoder_y='mlp' ValueError: Model(encoder='cnn') reads no images. The rows of `w` have the shape (200, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  mi(image, rows), encoder='cnn2d'                                           ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `y` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  mi(image, rows), encoder='cnn2d', encoder_y='mlp'                          runs, 0.0000 bits
  conditional_mi(image, rows, given=rows), encoder='cnn2d'                   ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `y` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  conditional_mi(image, rows, given=rows), encoder='cnn2d', encoder_y='mlp'  ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `given` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows o
  conditional_mi(rows, rows, given=image), encoder='cnn2d'                   ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  conditional_mi(rows, rows, given=image), encoder='cnn2d', encoder_y='mlp'  ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  conditional_mi(rows, image, given=rows), encoder='cnn2d'                   ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  conditional_mi(rows, image, given=rows), encoder='cnn2d', encoder_y='mlp'  ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  conditional_mi(image, rows, given=image), encoder='cnn2d'                  ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `y` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  conditional_mi(image, rows, given=image), encoder='cnn2d', encoder_y='mlp' runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(W;Y) in 1). That is the va
  interaction_information(image, rows, rows), encoder='cnn2d'                ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `y` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  interaction_information(image, rows, rows), encoder='cnn2d', encoder_y='mlp' ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `w` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  interaction_information(rows, rows, image), encoder='cnn2d'                ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  interaction_information(rows, rows, image), encoder='cnn2d', encoder_y='mlp' ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows of th
  mi(image, rows), encoder='gru'                                             ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  mi(image, rows), encoder='gru', encoder_y='mlp'                            ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  conditional_mi(image, rows, given=rows), encoder='gru'                     ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  conditional_mi(image, rows, given=rows), encoder='gru', encoder_y='mlp'    ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  conditional_mi(rows, rows, given=image), encoder='gru'                     RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='gru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, rows, given=image), encoder='gru', encoder_y='mlp'    RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='gru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, image, given=rows), encoder='gru'                     RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='gru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, image, given=rows), encoder='gru', encoder_y='mlp'    runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1). That is the
  conditional_mi(image, rows, given=image), encoder='gru'                    ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  conditional_mi(image, rows, given=image), encoder='gru', encoder_y='mlp'   ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  interaction_information(image, rows, rows), encoder='gru'                  ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  interaction_information(rows, rows, image), encoder='gru'                  RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='gru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  mi(image, rows), encoder='lstm'                                            ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  mi(image, rows), encoder='lstm', encoder_y='mlp'                           ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  conditional_mi(image, rows, given=rows), encoder='lstm'                    ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  conditional_mi(image, rows, given=rows), encoder='lstm', encoder_y='mlp'   ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  conditional_mi(rows, rows, given=image), encoder='lstm'                    RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='lstm') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and
  conditional_mi(rows, rows, given=image), encoder='lstm', encoder_y='mlp'   RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='lstm') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and
  conditional_mi(rows, image, given=rows), encoder='lstm'                    RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='lstm') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and
  conditional_mi(rows, image, given=rows), encoder='lstm', encoder_y='mlp'   runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(W;Y) in 1). That is the va
  conditional_mi(image, rows, given=image), encoder='lstm'                   ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  conditional_mi(image, rows, given=image), encoder='lstm', encoder_y='mlp'  ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  interaction_information(image, rows, rows), encoder='lstm'                 ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  interaction_information(rows, rows, image), encoder='lstm'                 RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='lstm') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and
  mi(image, rows), encoder='tcn'                                             RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  mi(image, rows), encoder='tcn', encoder_y='mlp'                            RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(image, rows, given=rows), encoder='tcn'                     RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(image, rows, given=rows), encoder='tcn', encoder_y='mlp'    RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, rows, given=image), encoder='tcn'                     RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, rows, given=image), encoder='tcn', encoder_y='mlp'    RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, image, given=rows), encoder='tcn'                     RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, image, given=rows), encoder='tcn', encoder_y='mlp'    runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1). That is the
  conditional_mi(image, rows, given=image), encoder='tcn'                    RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: 'Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6)' was raised 2 times in this call and shown on
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(image, rows, given=image), encoder='tcn', encoder_y='mlp'   RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: 'Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6)' was raised 2 times in this call and shown on
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  interaction_information(image, rows, rows), encoder='tcn'                  RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  interaction_information(rows, rows, image), encoder='tcn'                  RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  mi(image, rows), encoder='transformer'                                     RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  mi(image, rows), encoder='transformer', encoder_y='mlp'                    RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  conditional_mi(image, rows, given=rows), encoder='transformer'             RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  conditional_mi(image, rows, given=rows), encoder='transformer', encoder_y='mlp' RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  conditional_mi(rows, rows, given=image), encoder='transformer'             RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  conditional_mi(rows, rows, given=image), encoder='transformer', encoder_y='mlp' RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  conditional_mi(rows, image, given=rows), encoder='transformer'             RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  conditional_mi(rows, image, given=rows), encoder='transformer', encoder_y='mlp' runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1, I(W;Y) in 1).
  conditional_mi(image, rows, given=image), encoder='transformer'            RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: 'Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6)' was raised 2 times in this call and
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  conditional_mi(image, rows, given=image), encoder='transformer', encoder_y='mlp' RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: 'Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6)' was raised 2 times in this call and
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  interaction_information(image, rows, rows), encoder='transformer'          RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  interaction_information(rows, rows, image), encoder='transformer'          RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 4 is not equal to len(dims) = 3
      warns: Model(encoder='transformer') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes
  mi(image, rows), encoder='lru'                                             RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  mi(image, rows), encoder='lru', encoder_y='mlp'                            RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(image, rows, given=rows), encoder='lru'                     RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(image, rows, given=rows), encoder='lru', encoder_y='mlp'    RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, rows, given=image), encoder='lru'                     RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, rows, given=image), encoder='lru', encoder_y='mlp'    RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, image, given=rows), encoder='lru'                     RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(rows, image, given=rows), encoder='lru', encoder_y='mlp'    runs, 0.0001 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(W;Y) in 1). That is the va
  conditional_mi(image, rows, given=image), encoder='lru'                    RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: 'Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6)' was raised 2 times in this call and shown on
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  conditional_mi(image, rows, given=image), encoder='lru', encoder_y='mlp'   RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: 'Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6)' was raised 2 times in this call and shown on
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  interaction_information(image, rows, rows), encoder='lru'                  RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  interaction_information(rows, rows, image), encoder='lru'                  RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x6 and 1x8)
      warns: Model(encoder='lru') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H and W
  mi(image, rows), encoder='deepsets'                                        RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  mi(image, rows), encoder='deepsets', encoder_y='mlp'                       RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  conditional_mi(image, rows, given=rows), encoder='deepsets'                RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  conditional_mi(image, rows, given=rows), encoder='deepsets', encoder_y='mlp' RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  conditional_mi(rows, rows, given=image), encoder='deepsets'                RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  conditional_mi(rows, rows, given=image), encoder='deepsets', encoder_y='mlp' RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  conditional_mi(rows, image, given=rows), encoder='deepsets'                RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  conditional_mi(rows, image, given=rows), encoder='deepsets', encoder_y='mlp' runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1, I(W;Y) in 1).
  conditional_mi(image, rows, given=image), encoder='deepsets'               RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: 'Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6)' was raised 2 times in this call and sho
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  conditional_mi(image, rows, given=image), encoder='deepsets', encoder_y='mlp' RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: 'Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6)' was raised 2 times in this call and sho
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  interaction_information(image, rows, rows), encoder='deepsets'             RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  interaction_information(rows, rows, image), encoder='deepsets'             RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x48 and 8x8)
      warns: Model(encoder='deepsets') received 4-D input of shape (200, 1, 6, 6). The encoder flattens the spatial axes H
  rows of two axes as the third signal of an encoder that needs a time axis
  conditional_mi(rows, rows, given=rows of two axes), encoder='gru', encoder_y='mlp'           runs, 0.0000 bits
      warns: Conditional MI: a term learned nothing distinguishable from zero and enters as 0 (I(X,W;Y) in 1, I(W;Y) in 1).
  conditional_mi(rows of two axes, rows, given=rows), encoder='gru', encoder_y='mlp'           ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encode
  conditional_mi(rows, rows, given=rows of two axes), encoder='lstm', encoder_y='mlp'          runs, 0.0000 bits
  conditional_mi(rows of two axes, rows, given=rows), encoder='lstm', encoder_y='mlp'          ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encod
  an encoder of torchvision, a network that reads images only
  conditional_mi(image, rows, given=rows), encoder='resnet18', encoder_y='mlp'                 ValueError: Model(encoder='resnet18') reads images, rows of shape (samples, channels, height, width). The rows of `given` are of the shape (40, 2, 5). Pass the images as they are, without a window, or choose an encoder for rows
  conditional_mi(image, rows, given=image), encoder='resnet18', encoder_y='mlp'                runs, 0.0001 bits
R148. The tie-breaking noise of KSG and data that a caller drew with the seed 0
  x is the first draw of np.random.default_rng(0), independent of the other signal
  ksg_mi(x, constant, exclusion_window=0)                                                  runs, -0.0357 nats
  ksg_mi(x, constant, exclusion_window=0, seed=1)                                          runs, 0.0117 nats
  ksg_mi(x, labels of three values, exclusion_window=0)                                    runs, 0.0333 nats
  ksg_mi(x, labels of three values, exclusion_window=0, seed=1)                            runs, 0.0236 nats
  nmi.mi(x, labels of three values, estimator=nmi.Estimator('ksg', exclusion_window=0))    runs, 0.0025 bits
  x is the second draw of np.random.default_rng(0), independent of the other signal
  ksg_mi(x, constant, exclusion_window=0)                                                  runs, 4.4460 nats
  ksg_mi(x, constant, exclusion_window=0, seed=1)                                          runs, -0.0342 nats
  ksg_mi(x, labels of three values, exclusion_window=0)                                    runs, 2.1212 nats
  ksg_mi(x, labels of three values, exclusion_window=0, seed=1)                            runs, 0.0161 nats
  nmi.mi(x, labels of three values, estimator=nmi.Estimator('ksg', exclusion_window=0))    runs, 0.0000 bits
  x is a draw of np.random.default_rng(148), independent of the other signal
  ksg_mi(x, constant, exclusion_window=0)                                                  runs, -0.0373 nats
  ksg_mi(x, constant, exclusion_window=0, seed=1)                                          runs, -0.0106 nats
  ksg_mi(x, labels of three values, exclusion_window=0)                                    runs, 0.0060 nats
  ksg_mi(x, labels of three values, exclusion_window=0, seed=1)                            runs, -0.0315 nats
  nmi.mi(x, labels of three values, estimator=nmi.Estimator('ksg', exclusion_window=0))    runs, 0.0055 bits
R149. A signal whose channels are all constant
  one channel of the value 0.1 in float64: its standard deviation is 1.39e-17, constant_channels() says False, Standardize gives -1
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float64                    runs, 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are on
  one channel of the value 0.3 in float64: its standard deviation is 1.11e-16, constant_channels() says False, Standardize gives 1
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float64                    runs, 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are on
  one channel of the value 0.7 in float64: its standard deviation is 1.11e-16, constant_channels() says False, Standardize gives 1
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float64                    runs, 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are on
  one channel of the value 5.0 in float64: its standard deviation is 0, constant_channels() says True, Standardize gives 0
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float64                    runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  one channel of the value 0.1 in float32: its standard deviation is 1.49e-08, constant_channels() says False, Standardize gives -1
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float32                    runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  one channel of the value 0.3 in float32: its standard deviation is 0, constant_channels() says True, Standardize gives 0
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float32                    runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  one channel of the value 0.7 in float32: its standard deviation is 1.19e-07, constant_channels() says False, Standardize gives 1
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float32                    runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
  one channel of the value 5.0 in float32: its standard deviation is 0, constant_channels() says True, Standardize gives 0
  nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), float32                    runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transfo
R150. A channel that the check of the signals calls constant and that varies
  gaussian_mi(the small channel alone, y)                                                  runs, 0.3595 nats
  x has a channel of the scale 1 and a channel of the scale 1e-06, and y is the small channel plus noise
  gaussian_mi(x, y)                                                                        runs, 0.3596 nats
  ksg_mi(x, y)                                                                             runs, 0.3670 nats
  nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))                                        runs, 0.5187 bits
      warns: The standard deviations of the channels of the signal `x` span a factor of 9.9e+05, more than Preprocessing(wa
  nmi.mi(x, y, estimator=nmi.Estimator('ksg'))                                             runs, 0.5294 bits
      warns: The standard deviations of the channels of the signal `x` span a factor of 9.9e+05, more than Preprocessing(wa
  x has a channel of the scale 1 and a channel of the scale 1e-08, and y is the small channel plus noise
  gaussian_mi(x, y)                                                                        runs, 0.3596 nats
  ksg_mi(x, y)                                                                             runs, 0.3670 nats
  nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))                                        runs, 0.5187 bits
      warns: The standard deviations of the channels of the signal `x` span a factor of 9.9e+07, more than Preprocessing(wa
  nmi.mi(x, y, estimator=nmi.Estimator('ksg'))                                             runs, 0.5294 bits
      warns: The standard deviations of the channels of the signal `x` span a factor of 9.9e+07, more than Preprocessing(wa
  x has a channel of the scale 1 and a channel of the scale 1e-09, and y is the small channel plus noise
  gaussian_mi(x, y)                                                                        runs, 0.3596 nats
  ksg_mi(x, y)                                                                             runs, 0.0233 nats
  nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))                                        runs, 0.5187 bits
      warns: The signal `x` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transfo
  nmi.mi(x, y, estimator=nmi.Estimator('ksg'))                                             runs, 0.0000 bits
      warns: The signal `x` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transfo
R151. Rows of five axes
  mi(x of the shape (200, 1, 2, 3, 4), y), encoder='mlp', encoder_y='mlp'                  RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x24 and 2x8)
  mi(x of the shape (200, 1, 2, 3, 4), y), encoder='cnn2d', encoder_y='mlp'                ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 1, 2, 3, 4). Pass the im
  mi(x of the shape (200, 1, 2, 3, 4), y), encoder='gru', encoder_y='mlp'                  ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window
"""
import builtins
import logging
import os
import re
import tempfile
import warnings

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.estimators import gaussian_cmi, gaussian_mi, ksg_cmi, ksg_mi, smile_lower_bound

logging.getLogger('neural_mi').setLevel(logging.ERROR)
TMP = tempfile.mkdtemp()
TRAIN = nmi.Training(max_epochs=1, batch_size=64)
SMALL = dict(hidden_dim=8, embedding_dim=4, n_layers=1)
QUIET = dict(seed=0, verbose=False, show_progress=False)
# The warnings that every short run of one epoch gives. They say nothing about the entries of this script.
EVERY_RUN = ('does not rise', 'best epoch', 'windows reach', 'rows reach', 'may let a training row', 'Every held-out MI',
             'is negative', 'exceeds the', 'No held-out MI')


def print(line: str) -> None:  # noqa: A001
    """Print a line without the spaces that a cut text leaves at its end."""
    builtins.print(line.rstrip())


def text_of(error: BaseException, most: int = 250) -> str:
    """The class and the text of an error, with the folder of this run left out."""
    return f"{type(error).__name__}: {str(error).replace(TMP + os.sep, '')[:most]}"


def bits(result) -> str:
    """The estimate of a result. A call whose network failed to train returns a result without one."""
    return "no estimate" if result.estimate is None else f"{result.estimate:.4f} bits"


def run(label: str, call, value=bits, width: int = 78, show_warnings: bool = True, most: int = 250) -> None:
    """Print what ``call`` returns or the error that stops it, and the warnings that it gives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            outcome = "runs, " + value(call())
        except Exception as error:  # the probe prints every outcome
            outcome = text_of(error, most)
    print(f"  {label:{width}s} {outcome}")
    if show_warnings:
        counts = {}
        for w in caught:
            text = re.sub(r"\(-?\d+\.\d+ bits\)", "(... bits)", str(w.message))[:110]
            if not any(part in text for part in EVERY_RUN):
                counts[text] = counts.get(text, 0) + 1
        for text, count in sorted(counts.items()):
            print(f"      warns{'' if count == 1 else f' ({count} times)'}: {text}")


nats = lambda v: f"{v:.4f} nats"  # noqa: E731


def r66() -> None:
    print("R66. A constant channel in the Gaussian estimator and in KSG")
    for dtype in (np.float64, np.float32):
        rng = np.random.default_rng(66)
        n = 2000
        noise = [rng.standard_normal(n) for _ in range(3)]
        x = np.column_stack([noise[0], np.full(n, 0.1)]).astype(dtype)
        y = np.column_stack([noise[1], np.full(n, 0.3)]).astype(dtype)
        z = np.column_stack([noise[2], np.full(n, 0.7)]).astype(dtype)
        width_of_numbers = dtype.__name__
        print(f"  independent rows of {width_of_numbers}: each signal has a channel of noise and a constant channel (0.1, 0.3, 0.7)")
        for label, call in (
            ("gaussian_mi(x, y)", lambda: gaussian_mi(x, y)),
            ("gaussian_mi(x, y) without the constant channels", lambda: gaussian_mi(x[:, :1], y[:, :1])),
            ("gaussian_mi(x, y, ridge_fraction=0)", lambda: gaussian_mi(x, y, ridge_fraction=0.0)),
            ("gaussian_cmi(x, y, z)", lambda: gaussian_cmi(x, y, z)),
            ("gaussian_cmi(x, y, z) without the constant channels", lambda: gaussian_cmi(x[:, :1], y[:, :1], z[:, :1])),
            ("ksg_mi(x, y)", lambda: ksg_mi(x, y)),
            ("ksg_mi(x, y) without the constant channels", lambda: ksg_mi(x[:, :1], y[:, :1])),
            ("ksg_cmi(x, y, z)", lambda: ksg_cmi(x, y, z)),
            ("ksg_cmi(x, y, z) without the constant channels", lambda: ksg_cmi(x[:, :1], y[:, :1], z[:, :1])),
        ):
            run(f"{label}, {width_of_numbers}", call, nats, most=130)
        print(f"  dependent rows of {width_of_numbers}: y is x plus noise, and each signal has a constant channel")
        yd = np.column_stack([noise[0] + noise[1], np.full(n, 0.3)]).astype(dtype)
        for label, call in (
            ("gaussian_mi(x, y)", lambda: gaussian_mi(x, yd)),
            ("gaussian_mi(x, y) without the constant channels", lambda: gaussian_mi(x[:, :1], yd[:, :1])),
            ("ksg_mi(x, y)", lambda: ksg_mi(x, yd)),
            ("ksg_mi(x, y) without the constant channels", lambda: ksg_mi(x[:, :1], yd[:, :1])),
        ):
            run(f"{label}, {width_of_numbers}", call, nats, show_warnings=False, most=130)
        print(f"  through the functions of the library, {width_of_numbers}")
        for name in ('gaussian', 'ksg'):
            run(f"nmi.mi(x, y, estimator=nmi.Estimator('{name}'))",
                lambda: nmi.mi(x, y, estimator=nmi.Estimator(name), seed=0, verbose=False), show_warnings=False, most=130)
            run(f"nmi.conditional_mi(x, y, given=z, estimator=nmi.Estimator('{name}'))",
                lambda: nmi.conditional_mi(x, y, given=z, estimator=nmi.Estimator(name), seed=0, verbose=False),
                show_warnings=False, most=130)
    print("  signals in a small unit, 64 bits: x is noise of the scale 1e-12 in two channels, y is its first channel plus noise")
    rng = np.random.default_rng(67)
    xs = 1e-12 * rng.standard_normal((2000, 2))
    ys = xs[:, :1] + 1e-12 * rng.standard_normal((2000, 1))
    run("gaussian_mi(x, y)", lambda: gaussian_mi(xs, ys), nats)
    run("gaussian_mi(x, y) in the unit 1", lambda: gaussian_mi(1e12 * xs, 1e12 * ys), nats)
    run("ksg_mi(x, y)", lambda: ksg_mi(xs, ys), nats)
    run("ksg_mi(x, y) in the unit 1", lambda: ksg_mi(1e12 * xs, 1e12 * ys), nats)
    xc = np.column_stack([xs, np.full(2000, 0.1)])
    run("gaussian_mi(x with a constant channel of 0.1, y)", lambda: gaussian_mi(xc, ys), nats)
    run("ksg_mi(x with a constant channel of 0.1, y)", lambda: ksg_mi(xc, ys), nats, show_warnings=False, most=130)
    print("  a channel that varies little beside one that varies much, 64 bits: x has the scales 1 and 1e-6")
    xl = np.column_stack([rng.standard_normal(2000), 1e-6 * rng.standard_normal(2000)])
    yl = (xl[:, 1:] + 1e-6 * rng.standard_normal((2000, 1)))
    run("gaussian_mi(x, y), y is the small channel plus noise", lambda: gaussian_mi(xl, yl), nats)
    run("ksg_mi(x, y), y is the small channel plus noise", lambda: ksg_mi(xl, yl), nats)


def r150() -> None:
    print("R150. A channel that the check of the signals calls constant and that varies")
    rng = np.random.default_rng(150)
    n = 4000
    large, small, noise = (rng.standard_normal((n, 1)) for _ in range(3))
    y = small + noise
    run("gaussian_mi(the small channel alone, y)", lambda: gaussian_mi(small, y), nats, width=88)
    for share in (1e-6, 1e-8, 1e-9):
        x = np.hstack([large, share * small])
        print(f"  x has a channel of the scale 1 and a channel of the scale {share:g}, and y is the small channel plus noise")
        run("gaussian_mi(x, y)", lambda: gaussian_mi(x, y), nats, width=88)
        run("ksg_mi(x, y)", lambda: ksg_mi(x, y), nats, width=88, show_warnings=False)
        for name in ('gaussian', 'ksg'):
            run(f"nmi.mi(x, y, estimator=nmi.Estimator('{name}'))",
                lambda: nmi.mi(x, y, estimator=nmi.Estimator(name), seed=0, verbose=False), width=88, most=130)


def r149() -> None:
    from neural_mi.transforms import Standardize, constant_channels
    print("R149. A signal whose channels are all constant")
    n = 2000
    noise = np.random.default_rng(149).standard_normal((n, 1))
    for dtype in (np.float64, np.float32):
        for value in (0.1, 0.3, 0.7, 5.0):
            constant = np.full((n, 1), value, dtype=dtype)
            std = constant.std(axis=0)
            prepared = Standardize().fit(constant).transform(constant)
            print(f"  one channel of the value {value} in {dtype.__name__}: its standard deviation is {std[0]:.3g}, "
                  f"constant_channels() says {bool(constant_channels(std)[0])}, Standardize gives {prepared[0, 0]:.3g}")
            run(f"nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian')), {dtype.__name__}",
                lambda: nmi.mi(constant, noise.astype(dtype), estimator=nmi.Estimator('gaussian'), seed=0, verbose=False),
                width=88, most=130)


def r151() -> None:
    print("R151. Rows of five axes")
    rng = np.random.default_rng(151)
    x = rng.standard_normal((200, 1, 2, 3, 4)).astype(np.float32)
    y = rng.standard_normal((200, 2)).astype(np.float32)
    for encoder in ('mlp', 'cnn2d', 'gru'):
        run(f"mi(x of the shape (200, 1, 2, 3, 4), y), encoder='{encoder}', encoder_y='mlp'",
            lambda: nmi.mi(x, y, model=nmi.Model(encoder=encoder, encoder_y='mlp', **SMALL), training=TRAIN, **QUIET),
            width=88, most=150)


def r146() -> None:
    print("R146. Rows without a channel that varies")
    rng = np.random.default_rng(146)
    n = 300
    for dtype in (np.float32, np.float64):
        width_of_numbers = dtype.__name__
        c1, c2, c3 = (np.full((n, 1), value, dtype=dtype) for value in (0.7, 0.3, 0.1))
        a = rng.standard_normal((n, 1)).astype(dtype)
        print(f"  the direct functions on {n} rows of {width_of_numbers}: three constant signals (0.7, 0.3, 0.1) and a signal of noise")
        for label, call in (
            ("ksg_mi(constant, constant)", lambda: ksg_mi(c1, c2)),
            ("ksg_mi(constant, constant, exclusion_window=0)", lambda: ksg_mi(c1, c2, exclusion_window=0)),
            ("ksg_cmi(constant, constant, constant)", lambda: ksg_cmi(c1, c2, c3)),
            ("ksg_cmi(constant, constant, constant, exclusion_window=0)", lambda: ksg_cmi(c1, c2, c3, exclusion_window=0)),
            ("ksg_mi(noise, constant)", lambda: ksg_mi(a, c1)),
            ("ksg_cmi(noise, noise, constant)", lambda: ksg_cmi(a, a[::-1].copy(), c1)),
            ("gaussian_mi(constant, constant)", lambda: gaussian_mi(c1, c2)),
            ("gaussian_cmi(constant, constant, constant)", lambda: gaussian_cmi(c1, c2, c3)),
            ("gaussian_mi(noise, constant)", lambda: gaussian_mi(a, c1)),
        ):
            run(f"{label}, {width_of_numbers}", call, nats, most=420)
    print("  the functions of the library on 300 rows of 32 bits")
    const = np.full((n, 1), 0.7, dtype=np.float32)
    a = rng.standard_normal((n, 1)).astype(np.float32)
    two = np.column_stack([a[:, 0], const[:, 0]]).astype(np.float32)
    ksg, ksg0, gauss = nmi.Estimator('ksg'), nmi.Estimator('ksg', exclusion_window=0), nmi.Estimator('gaussian')
    for label, call in (
        ("nmi.mi(constant, constant, estimator=ksg)", lambda: nmi.mi(const, const + 1, estimator=ksg, seed=0, verbose=False)),
        ("nmi.mi(constant, constant, estimator=ksg with exclusion_window=0)",
         lambda: nmi.mi(const, const + 1, estimator=ksg0, seed=0, verbose=False)),
        ("nmi.mi(noise, constant, estimator=ksg)", lambda: nmi.mi(a, const, estimator=ksg, seed=0, verbose=False)),
        ("active_information_storage(constant, history_window=2, estimator=ksg)",
         lambda: nmi.active_information_storage(const, history_window=2, estimator=ksg, seed=0, verbose=False)),
        ("active_information_storage(constant, history_window=2, estimator=ksg with exclusion_window=0)",
         lambda: nmi.active_information_storage(const, history_window=2, estimator=ksg0, seed=0, verbose=False)),
        ("active_information_storage(noise and constant, history_window=2, estimator=ksg)",
         lambda: nmi.active_information_storage(two, history_window=2, estimator=ksg, seed=0, verbose=False)),
        ("transfer_entropy(source=noise, target=constant, history_window=2, estimator=ksg)",
         lambda: nmi.transfer_entropy(source=a, target=const, history_window=2, estimator=ksg, seed=0, verbose=False,
                                      show_progress=False)),
        ("transfer_entropy(source=noise, target=constant, history_window=2, estimator=ksg with exclusion_window=0)",
         lambda: nmi.transfer_entropy(source=a, target=const, history_window=2, estimator=ksg0, seed=0, verbose=False,
                                      show_progress=False)),
        ("transfer_entropy(source=constant, target=noise, history_window=2, estimator=ksg)",
         lambda: nmi.transfer_entropy(source=const, target=a, history_window=2, estimator=ksg, seed=0, verbose=False,
                                      show_progress=False)),
        ("nmi.mi(constant, constant, estimator=gaussian)", lambda: nmi.mi(const, const + 1, estimator=gauss, seed=0, verbose=False)),
        ("active_information_storage(constant, history_window=2, estimator=gaussian)",
         lambda: nmi.active_information_storage(const, history_window=2, estimator=gauss, seed=0, verbose=False)),
    ):
        run(label, call, width=100, most=420)


def saved(name: str, x, y, window_size=None, given=None, **model) -> str:
    """Train one network for one epoch and return the file of its best epoch."""
    path = os.path.join(TMP, name + '.pt')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        kwargs = {} if window_size is None else {'window_size': window_size}
        settings = dict(training=TRAIN, model=nmi.Model(**{**SMALL, **model}),
                        output=nmi.Output(save_best_model_path=path), **QUIET, **kwargs)
        if given is None:
            nmi.mi(x, y, **settings)
        else:
            nmi.conditional_mi(x, y, given=given, **settings)
    return path


def embedded(path: str, rows_x, rows_y):
    """The embeddings of X and of Y, or None, and one line on the outcome of extract_embeddings()."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            zx, zy = nmi.extract_embeddings(path, rows_x, rows_y)
            return (zx, zy), f"embeddings {zx.shape} and {zy.shape}"
        except Exception as error:  # the probe prints every outcome
            text = str(error)
            cut = text.find('cannot read rows')
            return None, (f"{type(error).__name__} of the library: {text[cut:cut + 62]}" if cut >= 0
                          else text_of(error, 110))


def compared(z, reference) -> str:
    """Whether the embeddings of both sides are the ones that the rows of the form of the training give."""
    if z is None or reference is None or any(a.shape != b.shape for a, b in zip(z, reference)):
        return ''
    same = all(np.allclose(a, b, atol=1e-6) for a, b in zip(z, reference))
    return ', the values of the form of the training' if same else ', other values'


def r67() -> None:
    print("R67. Rows of another form than the rows of the training in extract_embeddings()")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 3)).astype(np.float32)
    y = (x[:, :2] + rng.standard_normal((300, 2))).astype(np.float32)
    forms = [('one channel', (1, 6)), ('the two axes exchanged', (6, 3)), ('more values', (3, 9)),
             ('fewer values', (3, 4)), ('more channels', (4, 6)), ('flat rows', (18,)),
             ('a fourth axis of one entry', (3, 6, 1)), ('the values on a fourth axis', (3, 2, 3))]
    print("  a network of X with 3 channels of 6 values and of Y with 2 channels of 6 values (window_size=6)")
    for scaling in (True, False):
        for encoder in ('mlp', 'cnn', 'gru', 'lstm', 'tcn', 'transformer', 'lru'):
            path = saved(f'{encoder}_{scaling}', x, y, window_size=6, encoder=encoder, use_input_scaling=scaling)
            gen = np.random.default_rng(1)
            base = gen.standard_normal((5, 3, 6)).astype(np.float32)
            rows_y = gen.standard_normal((5, 2, 6)).astype(np.float32)
            reference, text = embedded(path, base, rows_y)
            print(f"    use_input_scaling={scaling!s:5} {encoder:11s} the form of the training (3, 6): {text}")
            for label, form in forms:
                if form == (18,):
                    rows = base.reshape(5, 18)
                elif form == (3, 6, 1):
                    rows = base[..., None]
                elif form == (3, 2, 3):
                    rows = base.reshape(5, 3, 2, 3)
                elif form == (1, 6):
                    rows = base[:, :1]
                elif form == (6, 3):
                    rows = base.transpose(0, 2, 1).copy()
                elif form == (3, 4):
                    rows = base[:, :, :4].copy()
                else:
                    rows = np.random.default_rng(2).standard_normal((5,) + form).astype(np.float32)
                z, text = embedded(path, rows, rows_y)
                print(f"    use_input_scaling={scaling!s:5} {encoder:11s} x with {label} {form}: {text}{compared(z, reference)}")
            z, text = embedded(path, base, rows_y[:, :1])
            print(f"    use_input_scaling={scaling!s:5} {encoder:11s} y with one channel (1, 6): {text}{compared(z, reference)}")
    print("  rows of two axes and rows of one axis")
    one = rng.standard_normal((300, 1)).astype(np.float32)
    four = rng.standard_normal((300, 4)).astype(np.float32)
    for encoder in ('mlp', 'cnn', 'gru', 'tcn', 'transformer', 'lru'):
        path = saved(f'{encoder}_one', one, one + rng.standard_normal((300, 1)).astype(np.float32), window_size=6,
                     encoder=encoder)
        gen = np.random.default_rng(1)
        base, rows_y = (gen.standard_normal((5, 1, 6)).astype(np.float32) for _ in range(2))
        reference, text = embedded(path, base, rows_y)
        print(f"    {encoder:11s} a network of 1 channel of 6 values, rows (5, 1, 6): {text}")
        z, text = embedded(path, base.reshape(5, 6), rows_y)
        print(f"    {encoder:11s}   x of the shape (5, 6): {text}{compared(z, reference)}")
        if encoder == 'gru':
            continue
        path = saved(f'{encoder}_four', four, four + rng.standard_normal((300, 4)).astype(np.float32), encoder=encoder)
        base, rows_y = (gen.standard_normal((5, 4, 1)).astype(np.float32) for _ in range(2))
        reference, text = embedded(path, base, rows_y)
        print(f"    {encoder:11s} a network of 4 channels of 1 value, rows (5, 4, 1): {text}")
        z, text = embedded(path, base.reshape(5, 4), rows_y.reshape(5, 4))
        print(f"    {encoder:11s}   x and y of the shape (5, 4): {text}{compared(z, reference)}")
        z, text = embedded(path, base.reshape(5, 4)[:, :1], rows_y.reshape(5, 4))
        print(f"    {encoder:11s}   x of the shape (5, 1): {text}{compared(z, reference)}")
    path = saved('mlp_scalar', one, one + rng.standard_normal((300, 1)).astype(np.float32), encoder='mlp')
    gen = np.random.default_rng(1)
    base, rows_y = (gen.standard_normal((5, 1)).astype(np.float32) for _ in range(2))
    reference, text = embedded(path, base, rows_y)
    print(f"    mlp         a network of 1 channel of 1 value, rows (5, 1): {text}")
    z, text = embedded(path, base[:, 0], rows_y[:, 0])
    print(f"    mlp           x and y of the shape (5,): {text}{compared(z, reference)}")
    print("  a network of images: X has the shape (1, 6, 6) and Y has 2 channels")
    image = rng.standard_normal((300, 1, 6, 6)).astype(np.float32)
    for scaling in (True, False):
        for encoder in ('cnn2d', 'mlp'):
            path = saved(f'image_{encoder}_{scaling}', image, y, encoder=encoder, encoder_y='mlp', use_input_scaling=scaling)
            gen = np.random.default_rng(1)
            base = gen.standard_normal((5, 1, 6, 6)).astype(np.float32)
            rows_y = gen.standard_normal((5, 2)).astype(np.float32)
            reference, text = embedded(path, base, rows_y)
            print(f"    use_input_scaling={scaling!s:5} {encoder:6s} the form of the training (1, 6, 6): {text}")
            for form in ((1, 8, 8), (1, 4, 9), (1, 36), (36,), (3, 6, 6), (6, 6)):
                rows = (base.reshape((5,) + form) if int(np.prod(form)) == 36
                        else np.random.default_rng(2).standard_normal((5,) + form).astype(np.float32))
                z, text = embedded(path, rows, rows_y)
                print(f"    use_input_scaling={scaling!s:5} {encoder:6s} x of the form {form}: {text}{compared(z, reference)}")
    print("  the network of the joint term of conditional_mi(x, y, given=w): X is a pair of 3 and 2 channels of 6 values")
    w = rng.standard_normal((300, 2)).astype(np.float32)
    saved('pair', x, y, window_size=6, given=w, encoder='mlp')
    joint = sorted(name for name in os.listdir(TMP) if name.startswith('pair') and 'xw' in name)
    if not joint:
        print("    no file of the joint term was written:", sorted(n for n in os.listdir(TMP) if n.startswith('pair')))
    else:
        path = os.path.join(TMP, joint[0])
        gen = np.random.default_rng(1)
        part_x, part_w = gen.standard_normal((5, 3, 6)).astype(np.float32), gen.standard_normal((5, 2, 6)).astype(np.float32)
        rows_y = gen.standard_normal((5, 2, 6)).astype(np.float32)
        reference, text = embedded(path, (part_x, part_w), rows_y)
        print(f"    the form of the training ((3, 6), (2, 6)): {text}")
        for label, pair in (("the first part with one channel", (part_x[:, :1], part_w)),
                            ("the second part with one channel", (part_x, part_w[:, :1])),
                            ("the second part with three channels", (part_x, part_x)),
                            ("the two parts exchanged", (part_w, part_x))):
            z, text = embedded(path, pair, rows_y)
            print(f"    {label}: {text}{compared(z, reference)}")
    print("  DeepSets on the padded times of spikes: X has 3 trains and Y has 2 trains (window_size=1.0)")
    trains = [np.sort(rng.uniform(0, 60, 400)) for _ in range(5)]
    sx, sy = nmi.Spikes(trains[:3]), nmi.Spikes(trains[3:])
    path = saved('deepsets', sx, sy, window_size=1.0, encoder='deepsets')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        dataset = nmi.data.create_dataset(sx, sy, window_size=1.0)
    rows_x, rows_y = dataset.x_data[:5], dataset.y_data[:5]
    slots = rows_x.shape[2]
    reference, text = embedded(path, rows_x, rows_y)
    print(f"    the rows of the call {tuple(rows_x.shape[1:])}: {text}")
    for label, rows in ((f"three more slots of padding (3, {slots + 3})", torch.cat([rows_x, torch.zeros(5, 3, 3)], dim=2)),
                        (f"one slot of padding fewer (3, {slots - 1})", rows_x[:, :, :slots - 1]),
                        ("one train (1, ...)", rows_x[:, :1]),
                        ("four trains (4, ...)", torch.cat([rows_x, rows_x[:, :1]], dim=1))):
        z, text = embedded(path, rows, rows_y)
        print(f"    x with {label}: {text}{compared(z, reference)}")


class Flat(torch.nn.Module):
    """A class of the caller that reads rows of any shape as one flat row."""

    def __init__(self, input_dim, embedding_dim, **settings):
        super().__init__()
        self.net = torch.nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        return self.net(x.flatten(1))


def r68() -> None:
    print("R68. Four settings of a model that a call accepts")
    rng = np.random.default_rng(0)
    n = 200
    image = rng.standard_normal((n, 1, 6, 6)).astype(np.float32)
    image2 = (image + rng.standard_normal((n, 1, 6, 6))).astype(np.float32)
    rows = rng.standard_normal((n, 2, 6)).astype(np.float32)
    rows2 = (rows + rng.standard_normal((n, 2, 6))).astype(np.float32)
    fit = dict(training=TRAIN, **QUIET)

    def recon(result) -> str:
        loss = result.repeats['decoder_recon_loss'].iloc[0] if 'decoder_recon_loss' in result.repeats else None
        return bits(result) + ('' if loss is None else f", reconstruction loss {loss:.4f}")

    print("  (a) Model(use_decoder=True) on images")
    for encoder in ('mlp', 'cnn2d'):
        for label, call in (
            ("mi(image, rows)", lambda m: nmi.mi(image, rows, model=m, **fit)),
            ("mi(image, image)", lambda m: nmi.mi(image, image2, model=m, **fit)),
            ("mi(rows, image)", lambda m: nmi.mi(rows, image, model=m, **fit)),
            ("conditional_mi(image, rows, given=image)", lambda m: nmi.conditional_mi(image, rows, given=image2, model=m, **fit)),
        ):
            for activation in ('linear', 'softmax'):
                if activation == 'softmax' and label != "mi(image, image)":
                    continue
                model = nmi.Model(encoder=encoder, encoder_y='mlp', use_decoder=True,
                                  decoder_output_activation_x=activation, decoder_output_activation_y=activation, **SMALL)
                run(f"{label}, encoder='{encoder}', encoder_y='mlp', outputs '{activation}'", lambda: call(model), recon,
                    width=86, most=120)
    print("  (a) images that are not square, of the shape (1, 4, 9)")
    wide = rng.standard_normal((n, 1, 4, 9)).astype(np.float32)
    wide2 = (wide + rng.standard_normal((n, 1, 4, 9))).astype(np.float32)
    for encoder in ('mlp', 'cnn2d'):
        model = nmi.Model(encoder=encoder, encoder_y='mlp', use_decoder=True, **SMALL)
        for label, call in (
            ("mi(image, rows)", lambda: nmi.mi(wide, rows, model=model, **fit)),
            ("mi(image, image)", lambda: nmi.mi(wide, wide2, model=model, **fit)),
            ("conditional_mi(image, rows, given=image)", lambda: nmi.conditional_mi(wide, rows, given=wide2, model=model, **fit)),
            ("conditional_mi(image, rows, given=rows)", lambda: nmi.conditional_mi(wide, rows, given=rows2, model=model, **fit)),
        ):
            run(f"{label}, encoder='{encoder}', encoder_y='mlp'", call, recon, width=86, most=150)
    print("  (a) an image of one row of pixels, of the shape (1, 1, 8)")
    line = rng.standard_normal((n, 1, 1, 8)).astype(np.float32)
    model = nmi.Model(encoder='mlp', use_decoder=True, **SMALL)

    def recon6(result) -> str:
        return f"{result.estimate:.6f} bits, reconstruction loss {result.repeats['decoder_recon_loss'].iloc[0]:.6f}"

    run("mi(image, rows), encoder='mlp'", lambda: nmi.mi(line, rows, model=model, **fit), recon6, width=86,
        show_warnings=False, most=150)
    run("mi(the same values as rows of the shape (1, 8), rows), encoder='mlp'",
        lambda: nmi.mi(line.reshape(n, 1, 8), rows, model=model, **fit), recon6, width=86, show_warnings=False, most=150)
    from neural_mi.training.trainer import Trainer
    exact = torch.arange(4.0).reshape(4, 1, 1, 1).expand(4, 1, 1, 8)
    run("the loss of a reconstruction that equals each of four images of the values 0, 1, 2 and 3",
        lambda: Trainer._decoder_loss(exact.flatten(2), exact, 'linear'), lambda v: f"{float(v):.4f}", width=86,
        show_warnings=False, most=150)
    print("  (a) images of three channels with one channel set in each pixel, outputs 'softmax'")
    set_channel = rng.integers(0, 3, size=(n, 6, 6))
    one_hot = np.stack([(set_channel == c) for c in range(3)], axis=1).astype(np.float32)
    for encoder in ('mlp', 'cnn2d'):
        model = nmi.Model(encoder=encoder, use_decoder=True, decoder_output_activation_x='softmax',
                          decoder_output_activation_y='softmax', **SMALL)
        run(f"mi(image, image), encoder='{encoder}'", lambda: nmi.mi(one_hot, one_hot, model=model, **fit), recon,
            width=86, most=150)
    print("  (a) a class of the caller that reads an image as one flat row")
    model = nmi.Model(custom_encoder=Flat, use_decoder=True, **SMALL)
    run("mi(image, rows), custom_encoder=Flat", lambda: nmi.mi(image, rows, model=model, **fit), recon, width=86,
        show_warnings=False, most=150)
    print("  (b) Model(kernel_size=1)")
    for encoder in ('tcn', 'cnn'):
        for decoder in (False, True):
            for kernel in (1, 3):
                model = nmi.Model(encoder=encoder, kernel_size=kernel, use_decoder=decoder, **SMALL)
                run(f"mi(rows, rows), encoder='{encoder}', kernel_size={kernel}, use_decoder={decoder}",
                    lambda: nmi.mi(rows, rows2, model=model, **fit), recon, width=86, most=150)
    print("  (c) Model(encoder='transformer') with an odd hidden_dim")
    for hidden, heads in ((15, 3), (9, 3), (5, 1), (5, 5), (1, 1), (16, 4), (15, 4)):
        for decoder in (False, True):
            if decoder and (hidden, heads) not in ((15, 3), (16, 4)):
                continue
            model = nmi.Model(encoder='transformer', hidden_dim=hidden, n_heads=heads, embedding_dim=4, n_layers=1,
                              use_decoder=decoder)
            run(f"mi(rows, rows), hidden_dim={hidden}, n_heads={heads}, use_decoder={decoder}",
                lambda: nmi.mi(rows, rows2, model=model, **fit), recon, width=86, most=150)
    print("  (d) Model(dropout=1.0)")
    for encoder in ('lru', 'mlp', 'gru', 'lstm', 'tcn', 'transformer'):
        for dropout in (1.0, 0.5):
            if dropout == 0.5 and encoder != 'lru':
                continue
            model = nmi.Model(encoder=encoder, dropout=dropout, **SMALL)
            run(f"mi(rows, rows), encoder='{encoder}', dropout={dropout}", lambda: nmi.mi(rows, rows2, model=model, **fit),
                width=86, show_warnings=encoder == 'lru', most=150)


def r69() -> None:
    print("R69. A value of clip in a direct call of smile_lower_bound() and through nmi.Estimator('smile', clip=...)")
    scores = torch.randn(16, 16, generator=torch.Generator().manual_seed(0)) * 3
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 2)).astype(np.float32)
    y = (x + rng.standard_normal((200, 2))).astype(np.float32)
    values = (('5.0', 5.0), ('5', 5), ('None', None), ("'none'", 'none'), ('float("inf")', float('inf')), ('0.0', 0.0),
              ('1', 1), ('True', True), ('-1.0', -1.0), ('float("nan")', float('nan')), ("'None'", 'None'),
              ("'off'", 'off'), ('[5.0]', [5.0]), ('np.float32(5.0)', np.float32(5.0)), ('np.int64(5)', np.int64(5)),
              ('torch.tensor(5.0)', torch.tensor(5.0)))
    for label, value in values:
        run(f"smile_lower_bound(scores, clip={label})", lambda: smile_lower_bound(scores, clip=value),
            lambda v: f"{float(v):.4f} nats", width=52, most=140)
    for label, value in values:
        run(f"nmi.mi(x, y, estimator=nmi.Estimator('smile', clip={label}))",
            lambda: nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=value), training=TRAIN,
                           model=nmi.Model(**SMALL), **QUIET), width=72, show_warnings=False, most=140)


def r144() -> None:
    print("R144. An image among the three signals of a conditional quantity")
    rng = np.random.default_rng(0)
    n = 200
    image = rng.standard_normal((n, 1, 6, 6)).astype(np.float32)
    image2 = (image + rng.standard_normal((n, 1, 6, 6))).astype(np.float32)
    rows = rng.standard_normal((n, 2, 5)).astype(np.float32)
    rows2 = (rows + rng.standard_normal((n, 2, 5))).astype(np.float32)
    flat = rng.standard_normal((n, 2)).astype(np.float32)
    fit = dict(training=TRAIN, **QUIET)
    calls = (
        ("mi(image, rows)", lambda m: nmi.mi(image, rows, model=m, **fit)),
        ("conditional_mi(image, rows, given=rows)", lambda m: nmi.conditional_mi(image, rows, given=rows2, model=m, **fit)),
        ("conditional_mi(rows, rows, given=image)", lambda m: nmi.conditional_mi(rows, rows2, given=image, model=m, **fit)),
        ("conditional_mi(rows, image, given=rows)", lambda m: nmi.conditional_mi(rows, image, given=rows2, model=m, **fit)),
        ("conditional_mi(image, rows, given=image)", lambda m: nmi.conditional_mi(image, rows, given=image2, model=m, **fit)),
        ("interaction_information(image, rows, rows)", lambda m: nmi.interaction_information(image, rows, rows2, model=m, **fit)),
        ("interaction_information(rows, rows, image)", lambda m: nmi.interaction_information(rows, rows2, image, model=m, **fit)),
    )
    for encoder in ('mlp', 'cnn', 'cnn2d', 'gru', 'lstm', 'tcn', 'transformer', 'lru', 'deepsets'):
        for label, call in calls:
            for own_y in (False, True):
                if own_y and encoder == 'mlp':
                    continue
                if own_y and label.startswith('interaction') and encoder not in ('cnn', 'cnn2d'):
                    continue
                model = nmi.Model(encoder=encoder, **({'encoder_y': 'mlp'} if own_y else {}), **SMALL)
                run(f"{label}, encoder='{encoder}'" + (", encoder_y='mlp'" if own_y else ''), lambda: call(model),
                    width=74, most=215)
    print("  rows of two axes as the third signal of an encoder that needs a time axis")
    for encoder in ('gru', 'lstm'):
        model = nmi.Model(encoder=encoder, encoder_y='mlp', **SMALL)
        run(f"conditional_mi(rows, rows, given=rows of two axes), encoder='{encoder}', encoder_y='mlp'",
            lambda: nmi.conditional_mi(rows, rows2, given=flat, model=model, **fit), width=92, most=215)
        run(f"conditional_mi(rows of two axes, rows, given=rows), encoder='{encoder}', encoder_y='mlp'",
            lambda: nmi.conditional_mi(flat, rows, given=rows2, model=model, **fit), width=92, most=215)


def r144_torchvision() -> None:
    print("  an encoder of torchvision, a network that reads images only")
    try:
        import torchvision  # noqa: F401
    except ImportError:
        print("    torchvision is not installed")
        return
    rng = np.random.default_rng(1)
    photo = rng.standard_normal((40, 3, 32, 32)).astype(np.float32)
    rows = rng.standard_normal((40, 2, 5)).astype(np.float32)
    rows2 = (rows + rng.standard_normal((40, 2, 5))).astype(np.float32)
    model = nmi.Model(encoder='resnet18', encoder_y='mlp', **SMALL)
    fit = dict(training=nmi.Training(max_epochs=1, batch_size=16), **QUIET)
    run("conditional_mi(image, rows, given=rows), encoder='resnet18', encoder_y='mlp'",
        lambda: nmi.conditional_mi(photo, rows, given=rows2, model=model, **fit), width=92, most=215)
    run("conditional_mi(image, rows, given=image), encoder='resnet18', encoder_y='mlp'",
        lambda: nmi.conditional_mi(photo, rows, given=photo, model=model, **fit), width=92, show_warnings=False, most=215)


def r148() -> None:
    print("R148. The tie-breaking noise of KSG and data that a caller drew with the seed 0")
    n = 300
    rng = np.random.default_rng(0)
    draws = {'first': rng.standard_normal((n, 1)), 'second': rng.standard_normal((n, 1))}
    constant = np.full((n, 1), 0.7)
    labels = np.random.default_rng(5).integers(0, 3, size=(n, 1)).astype(float)
    other = np.random.default_rng(148).standard_normal((n, 1))
    for name, x in (*((f"the {which} draw of np.random.default_rng(0)", draw) for which, draw in draws.items()),
                    ("a draw of np.random.default_rng(148)", other)):
        print(f"  x is {name}, independent of the other signal")
        for label, call in (
            ("ksg_mi(x, constant, exclusion_window=0)", lambda: ksg_mi(x, constant, exclusion_window=0)),
            ("ksg_mi(x, constant, exclusion_window=0, seed=1)", lambda: ksg_mi(x, constant, exclusion_window=0, seed=1)),
            ("ksg_mi(x, labels of three values, exclusion_window=0)", lambda: ksg_mi(x, labels, exclusion_window=0)),
            ("ksg_mi(x, labels of three values, exclusion_window=0, seed=1)",
             lambda: ksg_mi(x, labels, exclusion_window=0, seed=1)),
            ("nmi.mi(x, labels of three values, estimator=nmi.Estimator('ksg', exclusion_window=0))",
             lambda: nmi.mi(x, labels, estimator=nmi.Estimator('ksg', exclusion_window=0), verbose=False)),
        ):
            run(label, call, bits if label.startswith('nmi') else nats, width=88, show_warnings=False)


if __name__ == '__main__':
    r66()
    r146()
    r67()
    r68()
    r69()
    r144()
    r144_torchvision()
    r148()
    r149()
    r150()
    r151()
