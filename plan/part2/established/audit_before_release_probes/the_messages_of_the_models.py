"""The messages of the models: what does a call say about its encoders and its critic?

The script follows the entries R70 to R74, R124, R145 and R186 to R188 of plan/part2/7_audit_before_release.md.

- Part 1 runs the refusals: the advice for rows without a time axis (R70), the setting that a refusal names for the
  encoder of Y (R71) and the choices that a refusal lists (R72). The MLP that the advice of R70 names runs too.
- Part 2 runs the calls that name a setting that they may not read: max_rows_at_once under the concat critic (R74)
  and encoder beside custom_encoder (R145), also as keys of a grid.
- Part 3 runs the note on the first layer for each encoder, with a threshold of 1 (R73).
- Part 4 runs the checks of the rows: a call without a signal Y (R186), the split of an image into two triangles (R187)
  and a grid over custom_encoder (R188).
- Part 5 runs calls whose estimates stay as they are.

A line shows the estimates or the refusal of a call. A line that starts with > is a warning of the call or a line of
its log about the models. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/the_messages_of_the_models.py

OUTPUT_BEFORE (commit d488d9e, before step F-89)
1. Refusals
gru on rows without a time axis
  ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encoder='linear').
encoder_y=gru on rows without a time axis
  ValueError: Model(encoder_y='gru') needs rows with a time axis. The call takes the rows of `y` as given, so they have none. Pass window_size=... so that the window of the call cuts `y`, or set Model(encoder_y='mlp') or Model(encoder_y='linear').
the advised MLP with n_layers=0
  estimate 0.03606544982
the advised MLP of Y with n_layers_y=0
  estimate 0.02466850351
unknown encoder
  ValueError: nmi.Model(encoder=...) must be an encoder of the library ('mlp', 'cnn', 'cnn2d', 'gru', 'lstm', 'tcn', 'transformer', 'lru' or 'deepsets') or a network of torchvision. It is 'foo'. Every classification network of torchvision is accepted as well. torchvision.models.list_models(module=torchvision.models) lists their names. A class of your own goes in nmi.Model(custom_encoder=...).
unknown encoder_y
  ValueError: nmi.Model(encoder_y=...) must be an encoder of the library ('mlp', 'cnn', 'cnn2d', 'gru', 'lstm', 'tcn', 'transformer', 'lru' or 'deepsets') or a network of torchvision. It is 'foo'. Every classification network of torchvision is accepted as well. torchvision.models.list_models(module=torchvision.models) lists their names. A class of your own goes in nmi.Model(custom_encoder=...).
deepsets with a list
  ValueError: Model(encoder='deepsets') takes one hidden width. Model(hidden_dim=...) is the list [32, 16]. Pass an int.
deepsets as Y with a list for Y
  ValueError: Model(encoder='deepsets') takes one hidden width. Model(hidden_dim=...) is the list [32, 16]. Pass an int.
deepsets as Y with the list of X
  ValueError: Model(encoder='deepsets') takes one hidden width. Model(hidden_dim=...) is the list [32, 16]. Pass an int.
a class that extends DeepSets with a list
  ValueError: Model(encoder='deepsets') takes one hidden width. Model(hidden_dim=...) is the list [32, 16]. Pass an int.
transformer with a width that the heads do not divide
  ValueError: nmi.Model(hidden_dim=...) must be a multiple of nmi.Model(n_heads=4). It is 6.
transformer as Y with such a width of Y
  ValueError: nmi.Model(hidden_dim=...) must be a multiple of nmi.Model(n_heads=4). It is 6.
grid of activation with None
  TypeError: nmi.Model(activation=...) in sweep_grid must be one of None, 'relu', 'gelu', 'tanh', 'elu', 'leaky_relu', 'sigmoid' or 'silu'. It is None.
grid of activation with 'foo'
  ValueError: nmi.Model(activation=...) in sweep_grid must be one of None, 'relu', 'gelu', 'tanh', 'elu', 'leaky_relu', 'sigmoid' or 'silu'. It is 'foo'.
grid of pooling_method with None
  TypeError: nmi.Model(pooling_method=...) in sweep_grid must be one of 'flatten' or 'mean'. It is None.
grid of norm_layer with 'foo'
  ValueError: nmi.Model(norm_layer=...) in sweep_grid must be one of None, 'auto', 'none', 'batch' or 'layer'. It is 'foo'.
grid of decoder_output_activation_x with None
  TypeError: nmi.Model(decoder_output_activation_x=...) in sweep_grid must be one of 'linear', 'sigmoid' or 'softmax'. It is None.
grid of norm_layer with None
  ValueError: nmi.Model(norm_layer=...) in sweep_grid must be one of None, 'auto', 'none', 'batch' or 'layer'. It is 'foo'.
activation=None in the group
  estimate 0.0126242145
2. Settings that a call may not read
concat, max_rows_at_once
  estimate 0.004882243493
concat without a hidden layer, max_rows_at_once
  estimate 0
variational concat, max_rows_at_once
  estimate 0.001082114839
separable, max_rows_at_once
  estimate 0.0126242145
hybrid, max_rows_at_once
  estimate 0.0003336463427
custom_encoder and encoder
  estimate 0
custom_encoder alone
  estimate 0
custom_encoder_y and encoder_y
  estimate 0
custom_encoder_y and encoder
  estimate 0
custom_encoder and encoder_y
  estimate 0.2310181035
concat, custom_encoder and encoder
  estimate 0.004882243493
  > These settings have no effect in this call and are ignored: Model(encoder=...) and Model(custom_encoder=...) (Model(critic='concat') scores the raw pair with one MLP and builds no encoder).
grid of max_rows_at_once under concat
  estimate 0.004882243493, 0.004882243493
grid of encoder beside custom_encoder
  estimate 0, 0
grid of custom_encoder with None beside encoder
  estimate 0.0126242145, 0
3. The note on the first layer
MLP with a hidden layer
  estimate 0.0126242145
  > The first layer of the encoder of X has 3 inputs x hidden_dim=8 = 24 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
MLP without a hidden layer
  estimate 0.01826111787
  > The first layer of the encoder of X has 3 inputs x hidden_dim=1000 = 3,000 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
MLP on windows
  estimate 0.007709638273
  > The first layer of the encoder of X has 24 inputs x hidden_dim=8 = 192 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
two MLPs of two widths
  estimate 0.01276180062
  > The first layer of the encoder of X has 3 inputs x hidden_dim=8 = 24 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
shared encoder
  estimate 0.06423827182
  > The first layer of the encoder of X has 3 inputs x hidden_dim=8 = 24 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
cnn
  estimate 0.002834962017
  > The first layer of the encoder of X has 3 inputs x hidden_dim=8 = 24 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
tcn
  estimate 0.01004309888
  > The first layer of the encoder of X has 3 inputs x hidden_dim=8 = 24 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
gru
  estimate 0.002412572626
  > The first layer of the encoder of X has 3 inputs x hidden_dim=8 = 24 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
lstm
  estimate 0.0007243909254
  > The first layer of the encoder of X has 3 inputs x hidden_dim=8 = 24 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
lru
  estimate 0.005186308819
  > The first layer of the encoder of X has 3 inputs x hidden_dim=8 = 24 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
transformer
  estimate 0.246160832
  > The first layer of the encoder of X has 3 inputs x hidden_dim=8 = 24 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
deepsets
  estimate 0.004086307785
  > The first layer of the encoder of X has 3 inputs x hidden_dim=8 = 24 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
cnn2d
  estimate 0.0002050033198
  > The first layer of the encoder of X has 1 inputs x hidden_dim=8 = 8 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
custom encoder
  estimate 0
  > The first layer of the encoder of X has 3 inputs x hidden_dim=8 = 24 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
frozen MLP
  estimate 0.02632160075
  > The first layer of the encoder of X has 3 inputs x hidden_dim=8 = 24 parameters, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
4. The checks of the rows for the encoder of each side
dimensionality(x) of windows, encoder_y=gru
  ValueError: Model(encoder_y='gru') needs rows with a time axis. The call takes the rows of `y` as given, so they have none. Pass window_size=... so that the window of the call cuts `y`, or set Model(encoder_y='mlp') or Model(encoder_y='linear').
dimensionality(x) of rows without a time axis, encoder_y=gru
  ValueError: Model(encoder_y='gru') needs rows with a time axis. The call takes the rows of `y` as given, so they have none. Pass window_size=... so that the window of the call cuts `y`, or set Model(encoder_y='mlp') or Model(encoder_y='linear').
dimensionality(x) of rows without a time axis, encoder_y=cnn2d
  RuntimeError: Given groups=1, weight of size [8, 2, 3, 3], expected input[1, 32, 2, 1] to have 2 channels, but got 32 channels instead
pairs of the channels of X on windows, encoder_y=gru
  ValueError: Model(encoder_y='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder_y='mlp') or Model(encoder_y='linear').
the triangles of an image, encoder=cnn2d
  ValueError: dimensionality(channel_split_method='diagonal') splits each image into two triangles of pixels. A triangle has no rectangular shape (N, C, H, W), but Model(encoder='cnn2d') needs one. Model(encoder='mlp') reads the triangles.
the triangles of an image, encoder_y=cnn2d
  RuntimeError: Given groups=1, weight of size [8, 1, 3, 3], expected input[1, 32, 1, 28] to have 1 channels, but got 32 channels instead
the triangles of an image, encoder_y=cnn
  estimate 0.0005510324134, 0.0005176677791, 0.0007429650517
the triangles of an image, encoder=resnet18
  RuntimeError: Given groups=1, weight of size [3, 1, 1, 1], expected input[1, 32, 1, 36] to have 1 channels, but got 32 channels instead
the triangles of an image, custom_encoder and encoder=cnn2d
  ValueError: dimensionality(channel_split_method='diagonal') splits each image into two triangles of pixels. A triangle has no rectangular shape (N, C, H, W), but Model(encoder='cnn2d') needs one. Model(encoder='mlp') reads the triangles.
grid of two classes beside encoder=gru
  ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encoder='linear').
grid of a class and None beside encoder=gru
  ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encoder='linear').
grid of None and a class beside that class and encoder=gru
  estimate 0.001363478456, 0
  > These settings have no effect in this call and are ignored: Model(custom_encoder=<class '__main__.Flat'>) (sweep_grid sets custom_encoder in every configuration).
5. Estimates that must not change
default
  estimate 0.0126242145
concat
  estimate 0.004882243493
hybrid with decoders
  estimate 0.0003391497875
custom X and gru Y
  estimate 0
frozen cnn with a variational layer
  estimate 0
infonce
  estimate 0.0126242145
nwj
  estimate 0
smile
  estimate 0.01275062175
tuba
  estimate 0.01275500731

OUTPUT_AFTER (step F-89)
1. Refusals
gru on rows without a time axis
  ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp'). An MLP with Model(n_layers=0) is a linear map.
encoder_y=gru on rows without a time axis
  ValueError: Model(encoder_y='gru') needs rows with a time axis. The call takes the rows of `y` as given, so they have none. Pass window_size=... so that the window of the call cuts `y`, or set Model(encoder_y='mlp'). An MLP with Model(n_layers_y=0) is a linear map.
the advised MLP with n_layers=0
  estimate 0.03606544982
the advised MLP of Y with n_layers_y=0
  estimate 0.02466850351
unknown encoder
  ValueError: nmi.Model(encoder=...) must be an encoder of the library ('mlp', 'cnn', 'cnn2d', 'gru', 'lstm', 'tcn', 'transformer', 'lru' or 'deepsets') or a network of torchvision. It is 'foo'. Every classification network of torchvision is accepted as well. torchvision.models.list_models(module=torchvision.models) lists their names. A class of your own goes in nmi.Model(custom_encoder=...).
unknown encoder_y
  ValueError: nmi.Model(encoder_y=...) must be an encoder of the library ('mlp', 'cnn', 'cnn2d', 'gru', 'lstm', 'tcn', 'transformer', 'lru' or 'deepsets') or a network of torchvision. It is 'foo'. Every classification network of torchvision is accepted as well. torchvision.models.list_models(module=torchvision.models) lists their names. A class of your own goes in nmi.Model(custom_encoder_y=...).
deepsets with a list
  ValueError: Model(encoder='deepsets') takes one hidden width. Model(hidden_dim=...) is the list [32, 16]. Pass an int. Only 'mlp', 'cnn', 'cnn2d' and 'tcn' take a list.
deepsets as Y with a list for Y
  ValueError: Model(encoder_y='deepsets') takes one hidden width. Model(hidden_dim_y=...) is the list [32, 16]. Pass an int. Only 'mlp', 'cnn', 'cnn2d' and 'tcn' take a list.
deepsets as Y with the list of X
  ValueError: Model(encoder_y='deepsets') takes one hidden width. Model(hidden_dim=...) is the list [32, 16]. Pass an int. Only 'mlp', 'cnn', 'cnn2d' and 'tcn' take a list.
a class that extends DeepSets with a list
  ValueError: Set takes one hidden width. `hidden_dim` is the list [32, 16]. Pass an int.
transformer with a width that the heads do not divide
  ValueError: nmi.Model(hidden_dim=...) must be a multiple of nmi.Model(n_heads=4). It is 6.
transformer as Y with such a width of Y
  ValueError: nmi.Model(hidden_dim_y=...) must be a multiple of nmi.Model(n_heads=4). It is 6.
grid of activation with None
  TypeError: nmi.Model(activation=...) in sweep_grid must be one of 'relu', 'gelu', 'tanh', 'elu', 'leaky_relu', 'sigmoid' or 'silu'. It is None.
grid of activation with 'foo'
  ValueError: nmi.Model(activation=...) in sweep_grid must be one of 'relu', 'gelu', 'tanh', 'elu', 'leaky_relu', 'sigmoid' or 'silu'. It is 'foo'.
grid of pooling_method with None
  TypeError: nmi.Model(pooling_method=...) in sweep_grid must be one of 'flatten' or 'mean'. It is None.
grid of norm_layer with 'foo'
  ValueError: nmi.Model(norm_layer=...) in sweep_grid must be one of None, 'auto', 'none', 'batch' or 'layer'. It is 'foo'.
grid of decoder_output_activation_x with None
  TypeError: nmi.Model(decoder_output_activation_x=...) in sweep_grid must be one of 'linear', 'sigmoid' or 'softmax'. It is None.
grid of norm_layer with None
  ValueError: nmi.Model(norm_layer=...) in sweep_grid must be one of None, 'auto', 'none', 'batch' or 'layer'. It is 'foo'.
activation=None in the group
  estimate 0.0126242145
2. Settings that a call may not read
concat, max_rows_at_once
  estimate 0.004882243493
  > These settings have no effect in this call and are ignored: Model(max_rows_at_once=...) (Model(critic='concat') reads it only for a variational network and for a network without a hidden layer).
concat without a hidden layer, max_rows_at_once
  estimate 0
variational concat, max_rows_at_once
  estimate 0.001082114839
separable, max_rows_at_once
  estimate 0.0126242145
hybrid, max_rows_at_once
  estimate 0.0003336463427
custom_encoder and encoder
  estimate 0
  > These settings have no effect in this call and are ignored: Model(encoder=...) (Model(custom_encoder=...) takes its place).
custom_encoder alone
  estimate 0
custom_encoder_y and encoder_y
  estimate 0
  > These settings have no effect in this call and are ignored: Model(encoder_y=...) (Model(custom_encoder_y=...) takes its place).
custom_encoder_y and encoder
  estimate 0
custom_encoder and encoder_y
  estimate 0.2310181035
concat, custom_encoder and encoder
  estimate 0.004882243493
  > These settings have no effect in this call and are ignored: Model(encoder=...) and Model(custom_encoder=...) (Model(critic='concat') scores the raw pair with one MLP and builds no encoder).
grid of max_rows_at_once under concat
  ValueError: sweep_grid varies 'max_rows_at_once', but nothing in this call reads Model(max_rows_at_once=...) (Model(critic='concat') reads it only for a variational network and for a network without a hidden layer). Every configuration would give the same result. Remove 'max_rows_at_once' from the grid.
grid of encoder beside custom_encoder
  ValueError: sweep_grid varies 'encoder', but nothing in this call reads Model(encoder=...) (Model(custom_encoder=...) takes its place). Every configuration would give the same result. Remove 'encoder' from the grid.
grid of custom_encoder with None beside encoder
  estimate 0.0126242145, 0
3. The note on the first layer
MLP with a hidden layer
  estimate 0.0126242145
  > The first layer of the encoder of X has 24 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
  > The first layer of the encoder of Y has 24 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
MLP without a hidden layer
  estimate 0.01826111787
  > The first layer of the encoder of X has 6 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(embedding_dim=...) or another encoder avoids that.
  > The first layer of the encoder of Y has 6 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(embedding_dim=...) or another encoder avoids that.
MLP on windows
  estimate 0.007709638273
  > The first layer of the encoder of X has 192 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
  > The first layer of the encoder of Y has 192 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A shorter window_size, a smaller Model(hidden_dim=...) or another encoder avoids that.
two MLPs of two widths
  estimate 0.01276180062
  > The first layer of the encoder of X has 24 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
  > The first layer of the encoder of Y has 48 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim_y=...) or another encoder avoids that.
shared encoder
  estimate 0.06423827182
  > The first layer of the encoder of X has 24 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
cnn
  estimate 0.002834962017
  > The first layer of the encoder of X has 72 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...), a smaller Model(kernel_size=...) or another encoder avoids that.
  > The first layer of the encoder of Y has 72 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...), a smaller Model(kernel_size=...) or another encoder avoids that.
tcn
  estimate 0.01004309888
  > The first layer of the encoder of X has 72 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...), a smaller Model(kernel_size=...) or another encoder avoids that.
  > The first layer of the encoder of Y has 72 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...), a smaller Model(kernel_size=...) or another encoder avoids that.
gru
  estimate 0.002412572626
  > The first layer of the encoder of X has 264 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
  > The first layer of the encoder of Y has 264 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
lstm
  estimate 0.0007243909254
  > The first layer of the encoder of X has 352 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
  > The first layer of the encoder of Y has 352 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
lru
  estimate 0.005186308819
  > The first layer of the encoder of X has 24 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
  > The first layer of the encoder of Y has 24 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
transformer
  estimate 0.246160832
  > The first layer of the encoder of X has 24 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
  > The first layer of the encoder of Y has 24 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
deepsets
  estimate 0.004086307785
  > The first layer of the encoder of X has 8 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
  > The first layer of the encoder of Y has 8 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...) or another encoder avoids that.
cnn2d
  estimate 0.0002050033198
  > The first layer of the encoder of X has 72 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...), a smaller Model(kernel_size=...) or another encoder avoids that.
  > The first layer of the encoder of Y has 72 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. A smaller Model(hidden_dim=...), a smaller Model(kernel_size=...) or another encoder avoids that.
custom encoder
  estimate 0
  > The first layer of the encoder of X has 12 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. The class of Model(custom_encoder=...) sets the size of that layer.
  > The first layer of the encoder of Y has 12 weights, more than Model(warn_first_layer_parameters_above=1). It may overfit a small dataset. The class of Model(custom_encoder=...) sets the size of that layer.
frozen MLP
  estimate 0.02632160075
4. The checks of the rows for the encoder of each side
dimensionality(x) of windows, encoder_y=gru
  estimate 9.87180416e-05, 9.814476609e-05, 0.0002166981401, 0.0002400877806, 0.0005142281261, 0.0002390558847, 0.0003453411629, 0.0001011257987, 7.727753779e-05
dimensionality(x) of rows without a time axis, encoder_y=gru
  ValueError: Model(encoder_y='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder_y='mlp'). An MLP with Model(n_layers_y=0) is a linear map.
dimensionality(x) of rows without a time axis, encoder_y=cnn2d
  ValueError: Model(encoder_y='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (120, 3). Pass the images as they are, without a window, or choose an encoder for rows of their shape, such as Model(encoder_y='mlp').
pairs of the channels of X on windows, encoder_y=gru
  estimate 0, 0, 0.0002579739763
the triangles of an image, encoder=cnn2d
  ValueError: dimensionality(channel_split_method='diagonal') splits each image into two triangles of pixels. A triangle has no rectangular shape (N, C, H, W), but Model(encoder='cnn2d') needs one. Model(encoder='mlp') reads the triangles.
the triangles of an image, encoder_y=cnn2d
  ValueError: dimensionality(channel_split_method='diagonal') splits each image into two triangles of pixels. A triangle has no rectangular shape (N, C, H, W), but Model(encoder_y='cnn2d') needs one. Model(encoder_y='mlp') reads the triangles.
the triangles of an image, encoder_y=cnn
  ValueError: dimensionality(channel_split_method='diagonal') splits each image into two triangles of pixels. A triangle has no rectangular shape (N, C, H, W), but Model(encoder_y='cnn') needs one. Model(encoder_y='mlp') reads the triangles.
the triangles of an image, encoder=resnet18
  ValueError: dimensionality(channel_split_method='diagonal') splits each image into two triangles of pixels. A triangle has no rectangular shape (N, C, H, W), but Model(encoder='resnet18') needs one. Model(encoder='mlp') reads the triangles.
the triangles of an image, custom_encoder and encoder=cnn2d
  estimate 0.0002531584621, 0.0008765955714, 0.001612509334
  > These settings have no effect in this call and are ignored: Model(encoder=...) (Model(custom_encoder=...) takes its place).
grid of two classes beside encoder=gru
  estimate 0, 0
  > These settings have no effect in this call and are ignored: Model(encoder=...) (Model(custom_encoder=...) takes its place).
grid of a class and None beside encoder=gru
  ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp'). An MLP with Model(n_layers=0) is a linear map.
grid of None and a class beside that class and encoder=gru
  ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp'). An MLP with Model(n_layers=0) is a linear map.
  > These settings have no effect in this call and are ignored: Model(custom_encoder=<class '__main__.Flat'>) (sweep_grid sets custom_encoder in every configuration).
5. Estimates that must not change
default
  estimate 0.0126242145
concat
  estimate 0.004882243493
hybrid with decoders
  estimate 0.0003391497875
custom X and gru Y
  estimate 0
frozen cnn with a variational layer
  estimate 0
infonce
  estimate 0.0126242145
nwj
  estimate 0
smile
  estimate 0.01275062175
tuba
  estimate 0.01275500731
"""
import logging
import warnings

import numpy as np
import torch
import torch.nn as nn

import neural_mi as nmi
from neural_mi.models.embeddings import DeepSets

torch.set_num_threads(2)

RNG = np.random.default_rng(0)
ROWS = RNG.normal(size=(120, 3)).astype(np.float32)
OTHER = (ROWS + 0.3 * RNG.normal(size=(120, 3))).astype(np.float32)
SERIES = RNG.normal(size=(1200, 3)).astype(np.float32)
PAIRED = (SERIES + 0.3 * RNG.normal(size=(1200, 3))).astype(np.float32)
IMAGES = RNG.normal(size=(120, 1, 8, 8)).astype(np.float32)
TOPICS = ('first layer', 'no effect', 'resizes them', 'has no decoder', 'use_bias', '4-D input')


class Flat(nn.Module):
    def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers):
        super().__init__()
        self.linear = nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        return self.linear(x.flatten(1))


class Flatter(Flat):
    pass


class Set(DeepSets):
    pass


class Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def halves(x, y, **call):
    return nmi.dimensionality(x, embedding_dims=[1, 2], **call)


def pairs(x, y, **call):
    return nmi.mi(x, pairwise=True, **call)


def run(label, model, x=ROWS, y=OTHER, function=nmi.mi, **call):
    if x is SERIES:
        y = PAIRED
    handler = Lines()
    logger = logging.getLogger('neural_mi')
    logger.addHandler(handler)
    call.setdefault('split', nmi.Split(split_method='random'))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            result = function(x, y, model=nmi.Model(**model), seed=0, show_progress=False,
                              training=nmi.Training(max_epochs=3, batch_size=32), verbose=True, **call)
            out = 'estimate ' + ', '.join(f'{float(v):.10g}' for v in result.dataframe.estimate_mean)
        except Exception as error:
            out = f'{type(error).__name__}: {error}'
    logger.removeHandler(handler)
    print(f'{label}\n  {out}')
    # A call can build its critic more than once, so a line of the log can repeat. Each line is shown once.
    for line in dict.fromkeys([str(w.message) for w in caught] + handler.lines):
        if any(topic in line for topic in TOPICS):
            print(f'  > {line}')


SMALL = dict(hidden_dim=8, embedding_dim=4, n_layers=1)
print('1. Refusals')
run('gru on rows without a time axis', dict(SMALL, encoder='gru'))
run('encoder_y=gru on rows without a time axis', dict(SMALL, encoder_y='gru'))
run('the advised MLP with n_layers=0', dict(SMALL, encoder='mlp', n_layers=0))
run('the advised MLP of Y with n_layers_y=0', dict(SMALL, encoder_y='mlp', n_layers_y=0))
run('unknown encoder', dict(SMALL, encoder='foo'))
run('unknown encoder_y', dict(SMALL, encoder_y='foo'))
run('deepsets with a list', dict(SMALL, encoder='deepsets', hidden_dim=[32, 16]))
run('deepsets as Y with a list for Y', dict(SMALL, encoder_y='deepsets', hidden_dim_y=[32, 16]))
run('deepsets as Y with the list of X', dict(SMALL, encoder_y='deepsets', hidden_dim=[32, 16]))
run('a class that extends DeepSets with a list', dict(SMALL, custom_encoder=Set, hidden_dim=[32, 16]))
run('transformer with a width that the heads do not divide', dict(SMALL, encoder='transformer', hidden_dim=6),
    SERIES, SERIES, window_size=8)
run('transformer as Y with such a width of Y', dict(SMALL, encoder_y='transformer', hidden_dim_y=6),
    SERIES, SERIES, window_size=8)
for key, value in (('activation', None), ('activation', 'foo'), ('pooling_method', None), ('norm_layer', 'foo'),
                   ('decoder_output_activation_x', None), ('norm_layer', None)):
    run(f'grid of {key} with {value!r}', SMALL, sweep_grid={key: [value, 'foo']})
run('activation=None in the group', dict(SMALL, activation=None))

print('2. Settings that a call may not read')
CONCAT = dict(hidden_dim=8, n_layers=1, critic='concat')
for label, model in (
        ('concat, max_rows_at_once', dict(CONCAT, max_rows_at_once=7)),
        ('concat without a hidden layer, max_rows_at_once', dict(CONCAT, n_layers=0, max_rows_at_once=7)),
        ('variational concat, max_rows_at_once', dict(CONCAT, use_variational=True, max_rows_at_once=7)),
        ('separable, max_rows_at_once', dict(SMALL, max_rows_at_once=7)),
        ('hybrid, max_rows_at_once', dict(SMALL, critic='hybrid', max_rows_at_once=7)),
        ('custom_encoder and encoder', dict(SMALL, custom_encoder=Flat, encoder='mlp')),
        ('custom_encoder alone', dict(SMALL, custom_encoder=Flat)),
        ('custom_encoder_y and encoder_y', dict(SMALL, custom_encoder_y=Flat, encoder_y='mlp')),
        ('custom_encoder_y and encoder', dict(SMALL, custom_encoder_y=Flat, encoder='mlp')),
        ('custom_encoder and encoder_y', dict(SMALL, custom_encoder=Flat, encoder_y='mlp')),
        ('concat, custom_encoder and encoder', dict(CONCAT, custom_encoder=Flat, encoder='mlp'))):
    run(label, model)
run('grid of max_rows_at_once under concat', CONCAT, sweep_grid={'max_rows_at_once': [7, 9]})
run('grid of encoder beside custom_encoder', dict(SMALL, custom_encoder=Flat),
    sweep_grid={'encoder': ['mlp', 'mlp']})
run('grid of custom_encoder with None beside encoder', dict(SMALL, encoder='mlp'),
    sweep_grid={'custom_encoder': [None, Flat]})

print('3. The note on the first layer')
NOTE = dict(warn_first_layer_parameters_above=1, embedding_dim=4)
run('MLP with a hidden layer', dict(NOTE, hidden_dim=8, n_layers=1))
run('MLP without a hidden layer', dict(NOTE, hidden_dim=1000, embedding_dim=2, n_layers=0))
run('MLP on windows', dict(NOTE, hidden_dim=8, n_layers=1), SERIES, SERIES, window_size=8)
run('two MLPs of two widths', dict(NOTE, hidden_dim=8, hidden_dim_y=16, n_layers=1))
run('shared encoder', dict(NOTE, hidden_dim=8, use_shared_encoder=True))
for encoder in ('cnn', 'tcn', 'gru', 'lstm', 'lru', 'transformer', 'deepsets'):
    run(encoder, dict(NOTE, hidden_dim=8, n_layers=1, encoder=encoder), SERIES, SERIES, window_size=8)
run('cnn2d', dict(NOTE, hidden_dim=8, n_layers=1, encoder='cnn2d'), IMAGES, IMAGES)
run('custom encoder', dict(NOTE, hidden_dim=8, custom_encoder=Flat))
run('frozen MLP', dict(NOTE, hidden_dim=8, n_layers=1, freeze_encoder=True))

print('4. The checks of the rows for the encoder of each side')
HALF = dict(hidden_dim=8, n_layers=1)
run('dimensionality(x) of windows, encoder_y=gru', dict(HALF, encoder_y='gru'), SERIES, function=halves, window_size=8)
run('dimensionality(x) of rows without a time axis, encoder_y=gru', dict(HALF, encoder_y='gru'), function=halves)
run('dimensionality(x) of rows without a time axis, encoder_y=cnn2d', dict(HALF, encoder_y='cnn2d'), function=halves)
run('pairs of the channels of X on windows, encoder_y=gru', dict(SMALL, encoder_y='gru'), SERIES, function=pairs,
    window_size=8)
for label, model in (('encoder=cnn2d', dict(encoder='cnn2d')), ('encoder_y=cnn2d', dict(encoder_y='cnn2d')),
                     ('encoder_y=cnn', dict(encoder_y='cnn')), ('encoder=resnet18', dict(encoder='resnet18')),
                     ('custom_encoder and encoder=cnn2d', dict(custom_encoder=Flat, encoder='cnn2d'))):
    run(f'the triangles of an image, {label}', dict(HALF, **model), IMAGES, function=halves,
        channel_split_method='diagonal')
run('grid of two classes beside encoder=gru', dict(SMALL, encoder='gru'),
    sweep_grid={'custom_encoder': [Flat, Flatter]})
run('grid of a class and None beside encoder=gru', dict(SMALL, encoder='gru'),
    sweep_grid={'custom_encoder': [Flat, None]})
run('grid of None and a class beside that class and encoder=gru', dict(SMALL, custom_encoder=Flat, encoder='gru'),
    sweep_grid={'custom_encoder': [None, Flat]})

print('5. Estimates that must not change')
run('default', SMALL)
run('concat', CONCAT)
run('hybrid with decoders', dict(SMALL, critic='hybrid', use_decoder=True))
run('custom X and gru Y', dict(SMALL, custom_encoder=Flat, encoder_y='gru'), SERIES, SERIES, window_size=8)
run('frozen cnn with a variational layer', dict(SMALL, encoder='cnn', freeze_encoder=True, use_variational=True),
    SERIES, SERIES, window_size=8)
for name in ('infonce', 'nwj', 'smile', 'tuba'):
    run(name, SMALL, estimator=nmi.Estimator(name))
