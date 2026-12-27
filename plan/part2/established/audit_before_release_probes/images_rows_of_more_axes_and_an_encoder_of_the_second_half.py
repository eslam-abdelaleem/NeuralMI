"""What the step F-103 changes: an image under an encoder of windows, rows of more than four axes and a setting of the
second half in ``dimensionality(x)``.

The numbers of the parts are the numbers of the items of the step. Part 1 gives a call an image of the shape
(400, 2, 3, 4) and the windows (400, 2, 12) with the same values. Part 2 gives it rows of the shape (400, 2, 3, 2, 2) and
the same windows. An estimate that reads the same rows returns the same number. The networks train for a few epochs, so
the numbers are no estimates of the information.

The output before the step F-103 (commit 165ee99, 27 Dec 2026):

1. An image under each encoder
   mlp          windows 1.5761 bits
                image   1.5761 bits
   deepsets     windows 0.1792 bits
                image   RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x128 and 32x16), 1 warning about the axes H and W
   lru          windows 0.4028 bits
                image   RuntimeError: mm: mat1 and mat2 shapes cannot be multiplied (384x4 and 2x16), 1 warning about the axes H and W
   tcn          windows 0.0146 bits
                image   RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 2, 3, 4], 1 warning about the axes H and W
   transformer  windows 1.1214 bits
                image   RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering , 1 warning about the axes H and W
   gru          windows 0.0219 bits
                image   ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pa
   tcn, windows as the third signal 0.0694 bits
   tcn, an image as the third signal RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 2, 3, 4], 1 warning about the axes H and W
2. Rows of five axes
   ksg          windows 0.5887 bits
                five axes 0.5887 bits
   gaussian     windows 5.5411 bits
                five axes 5.5411 bits
   concat       windows 0.3941 bits
                five axes RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (128x27 and 9x16)
   mlp          windows 1.5761 bits
   mlp          five axes RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x24 and 6x16)
   deepsets     five axes RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x128 and 32x16)
   lru          five axes RuntimeError: The size of tensor a (64) must match the size of tensor b (2) at non-singleton dimension 2
   tcn          five axes RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 2, 3, 2, 2]
   transformer  five axes RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering 
   gru          five axes ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pa
   cnn          five axes RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 2, 3, 2, 2]
   cnn2d        five axes ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of th
3. A setting of the second half in dimensionality(x)
   4 channels, no setting of the second half: runs, settings['use_shared_encoder'] is True, warnings about the two halves: 0
   4 channels, {'hidden_dim_y': 8}: ValueError: The estimate of channel_split_id=0, embedding_dim=2, repeat_id=0 cannot be made. Model(hidden_dim_y=...) was set with Mo, warnings about the two halves: 1
   4 channels, {'hidden_dim_y': 8, 'use_shared_encoder': True}: ValueError: The estimate of channel_split_id=0, embedding_dim=2, repeat_id=0 cannot be made. Model(hidden_dim_y=...) was set with Mo, warnings about the two halves: 1
   4 channels, no setting of the second half, a grid over hidden_dim_y: ValueError: The estimate of channel_split_id=0, embedding_dim=2, repeat_id=0 cannot be made. Model(hidden_dim_y=...) was set with Mo, warnings about the two halves: 0
   3 channels, no setting of the second half: runs, settings['use_shared_encoder'] is True, warnings about the two halves: 0
   3 channels, {'hidden_dim_y': 8}: runs, settings['use_shared_encoder'] is True, warnings about the two halves: 1
   3 channels, {'hidden_dim_y': 8, 'use_shared_encoder': True}: runs, settings['use_shared_encoder'] is True, warnings about the two halves: 1
   3 channels, no setting of the second half, a grid over hidden_dim_y: runs, settings['use_shared_encoder'] is True, warnings about the two halves: 0

The output after the step F-103:

1. An image under each encoder
   mlp          windows 1.5761 bits
                image   1.5761 bits
   deepsets     windows 0.1792 bits
                image   0.1792 bits, 1 warning about the axes H and W
   lru          windows 0.4028 bits
                image   0.4028 bits, 1 warning about the axes H and W
   tcn          windows 0.0146 bits
                image   0.0146 bits, 1 warning about the axes H and W
   transformer  windows 1.1214 bits
                image   1.1214 bits, 1 warning about the axes H and W
   gru          windows 0.0219 bits
                image   ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pa
   tcn, windows as the third signal 0.0694 bits
   tcn, an image as the third signal 0.0694 bits, 1 warning about the axes H and W
2. Rows of five axes
   ksg          windows 0.5887 bits
                five axes 0.5887 bits
   gaussian     windows 5.5411 bits
                five axes 5.5411 bits
   concat       windows 0.3941 bits
                five axes 0.3941 bits
   mlp          windows 1.5761 bits
   mlp          five axes 1.5761 bits
   deepsets     five axes ValueError: Model(encoder='deepsets') reads windows of shape (samples, channels, window) and images of shape (samples, chann
   lru          five axes ValueError: Model(encoder='lru') reads windows of shape (samples, channels, window) and images of shape (samples, channels, 
   tcn          five axes ValueError: Model(encoder='tcn') reads windows of shape (samples, channels, window) and images of shape (samples, channels, 
   transformer  five axes ValueError: Model(encoder='transformer') reads windows of shape (samples, channels, window) and images of shape (samples, ch
   gru          five axes ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pa
   cnn          five axes ValueError: Model(encoder='cnn') reads windows of shape (samples, channels, window). The rows of `x` have the shape (400, 2,
   cnn2d        five axes ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of th
3. A setting of the second half in dimensionality(x)
   4 channels, no setting of the second half: runs, settings['use_shared_encoder'] is True, warnings about the two halves: 0
   4 channels, {'hidden_dim_y': 8}: runs, settings['use_shared_encoder'] is False, warnings about the two halves: 1
   4 channels, {'hidden_dim_y': 8, 'use_shared_encoder': True}: ValueError: The estimate of channel_split_id=0, embedding_dim=2, repeat_id=0 cannot be made. Model(hidden_dim_y=...) was set with Mo, warnings about the two halves: 1
   4 channels, no setting of the second half, a grid over hidden_dim_y: runs, settings['use_shared_encoder'] is [True, False], warnings about the two halves: 1
   3 channels, no setting of the second half: runs, settings['use_shared_encoder'] is True, warnings about the two halves: 0
   3 channels, {'hidden_dim_y': 8}: runs, settings['use_shared_encoder'] is False, warnings about the two halves: 1
   3 channels, {'hidden_dim_y': 8, 'use_shared_encoder': True}: runs, settings['use_shared_encoder'] is True, warnings about the two halves: 1
   3 channels, no setting of the second half, a grid over hidden_dim_y: runs, settings['use_shared_encoder'] is [True, False], warnings about the two halves: 1
"""
import warnings

import numpy as np

import neural_mi as nmi

ENCODERS = ('mlp', 'deepsets', 'lru', 'tcn', 'transformer', 'gru', 'cnn', 'cnn2d')


def of(call):
    """The estimate of a call, or its refusal, with the first words of each of its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            text = f"{call().estimate:.4f} bits"
        except Exception as error:
            text = f"{type(error).__name__}: {str(error)[:112]}"
    flat = sum('flattens the spatial axes' in str(warning.message) for warning in caught)
    return text + (f", {flat} warning about the axes H and W" if flat else "")


def main():
    nmi.logger.setLevel('ERROR')
    rng = np.random.default_rng(0)
    z = rng.normal(size=(400, 24)).astype(np.float32)
    y = z[:, :3] + 0.3 * rng.normal(size=(400, 3)).astype(np.float32)
    windows, image, five = (z.reshape(400, 2, 12), z.reshape(400, 2, 3, 4), z.reshape(400, 2, 3, 2, 2))
    training = nmi.Training(max_epochs=15, batch_size=64, learning_rate=3e-3)
    settings = dict(training=training, device='cpu', seed=0, show_progress=False)
    small = dict(hidden_dim=16, n_layers=1, embedding_dim=4)

    print("1. An image under each encoder")
    for encoder in ENCODERS[:6]:
        model = nmi.Model(encoder=encoder, encoder_y='mlp', **small)
        print(f"   {encoder:12s} windows {of(lambda: nmi.mi(windows, y, model=model, **settings))}")
        print(f"   {'':12s} image   {of(lambda: nmi.mi(image, y, model=model, **settings))}")
    model = nmi.Model(encoder='tcn', encoder_y='mlp', **small)
    x = z[:, 12:].reshape(400, 2, 6)
    print(f"   tcn, windows as the third signal {of(lambda: nmi.conditional_mi(x, y, given=windows, model=model, **settings))}")
    print(f"   tcn, an image as the third signal {of(lambda: nmi.conditional_mi(x, y, given=image, model=model, **settings))}")

    print("2. Rows of five axes")
    for name in ('ksg', 'gaussian'):
        estimator = dict(estimator=nmi.Estimator(name), seed=0, show_progress=False)
        print(f"   {name:12s} windows {of(lambda: nmi.mi(windows, y, **estimator))}")
        print(f"   {'':12s} five axes {of(lambda: nmi.mi(five, y, **estimator))}")
    print(f"   {'concat':12s} windows {of(lambda: nmi.mi(windows, y, model=nmi.Model(critic='concat', **small), **settings))}")
    print(f"   {'':12s} five axes {of(lambda: nmi.mi(five, y, model=nmi.Model(critic='concat', **small), **settings))}")
    for encoder in ENCODERS:
        model = nmi.Model(encoder=encoder, encoder_y='mlp', **small)
        if encoder == 'mlp':
            print(f"   {encoder:12s} windows {of(lambda: nmi.mi(windows, y, model=model, **settings))}")
        print(f"   {encoder:12s} five axes {of(lambda: nmi.mi(five, y, model=model, **settings))}")

    print("3. A setting of the second half in dimensionality(x)")
    grid = dict(embedding_dims=[1], reference_dim=2, n_restarts=1, n_channel_splits=1, **settings)
    for n_channels in (4, 3):
        signal = z[:, :n_channels]
        for model, more in ((nmi.Model(hidden_dim=16, n_layers=1), {}),
                            (nmi.Model(hidden_dim=16, n_layers=1, hidden_dim_y=8), {}),
                            (nmi.Model(hidden_dim=16, n_layers=1, hidden_dim_y=8, use_shared_encoder=True), {}),
                            (nmi.Model(hidden_dim=16, n_layers=1), {'sweep_grid': {'hidden_dim_y': [None, 8]}})):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    result = nmi.dimensionality(signal, model=model, **grid, **more)
                    text = f"runs, settings['use_shared_encoder'] is {result.settings['use_shared_encoder']}"
                except Exception as error:
                    text = f"{type(error).__name__}: {str(error)[:120]}"
            halves = sum('two halves of the same recording' in str(warning.message) for warning in caught)
            shared = {key: value for key, value in (('hidden_dim_y', getattr(model, 'hidden_dim_y', None)),
                                                    ('use_shared_encoder', getattr(model, 'use_shared_encoder', None)))
                      if value is not None}
            print(f"   {n_channels} channels, {shared or 'no setting of the second half'}"
                  f"{', a grid over hidden_dim_y' if more else ''}: {text}, warnings about the two halves: {halves}")


if __name__ == '__main__':
    main()
