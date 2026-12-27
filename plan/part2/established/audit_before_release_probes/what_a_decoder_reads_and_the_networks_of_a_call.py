"""What a decoder reads, which rows an encoder of images reads and how many networks a call trains.

The script has seven parts. The first part sets one setting of a decoder after another beside a critic of the caller. It
prints the loss of the reconstruction and the settings that the warning calls ignored. The second part gives other rows
than images to a decoder of images. The third part names an encoder of images in each function over time. The fourth
part compares the announced number of networks of a transfer entropy with the number that it trains. The fifth part
trains a conditional MI whose networks all fail. The sixth part gives the second side of dimensionality() a network of
its own. The seventh part prints the largest score of each critic before the training. The script runs for about 17
seconds.

    python plan/part2/established/audit_before_release_probes/what_a_decoder_reads_and_the_networks_of_a_call.py

OUTPUT_BEFORE (commit bf7224b, before the step F-99)
1. A critic of the caller with use_decoder=True. The loss of the reconstruction and the settings that the warning calls ignored
   {}                                             0.0028875  use_decoder
   {'encoder': 'mlp'}                             0.0028875  encoder, use_decoder
   {'activation': 'tanh'}                         0.0028654  activation, use_decoder
   {'hidden_dim': 8}                              0.0030328  hidden_dim, use_decoder
   {'hidden_dim_y': 8}                            0.0030320  hidden_dim_y, use_decoder
   {'encoder_y': 'cnn'}                           0.0028329  encoder_y, use_decoder
   {'reconstruction_weight': 0.5}                 1.4436030  reconstruction_weight, use_decoder
   {'decoder_output_activation_x': 'sigmoid'}     0.0031411  decoder_output_activation_x, use_decoder
   {'kernel_size': 5}                             0.0028875  kernel_size, use_decoder
   {'dropout': 0.2}                               0.0028875  dropout, use_decoder
   A grid beside the same critic
   {'use_decoder': [False, True]}                 ValueError: sweep_grid varies 'use_decoder', but nothing in this call reads Model(use_decoder=...) (Model(custom_critic=...) builds the critic and tak
   {'encoder': ['mlp', 'cnn']}                    ValueError: sweep_grid varies 'encoder', but nothing in this call reads Model(encoder=...) (Model(custom_critic=...) builds the critic and takes only 
   {'hidden_dim': [4, 8]}                         ValueError: sweep_grid varies 'hidden_dim', but nothing in this call reads Model(hidden_dim=...) (Model(custom_critic=...) builds the critic and takes
   {'reconstruction_weight': [0.1, 0.5]}          ValueError: sweep_grid varies 'reconstruction_weight', but nothing in this call reads Model(reconstruction_weight=...) (Model(custom_critic=...) build
   {'kernel_size': [3, 5]}                        ValueError: sweep_grid varies 'kernel_size', but nothing in this call reads Model(kernel_size=...) (Model(custom_critic=...) builds the critic and tak
   A critic of the library with n_layers=0 and activation="tanh"
   use_decoder=True: These settings have no effect in this call and are ignored: Model(activation=...) (applies to the encoders 'ml
   use_decoder=False: These settings have no effect in this call and are ignored: Model(activation=...) (applies to the encoders 'ml
2. A decoder of images beside a critic of the caller
   rows of two axes: RuntimeError: The size of tensor a (16) must match the size of tensor b (128) at non-singleton dimension 1
   windows: RuntimeError: The size of tensor a (2) must match the size of tensor b (4) at non-singleton dimension 3
   images beside rows of two axes: RuntimeError: The size of tensor a (3) must match the size of tensor b (108) at non-singleton dimension 1
   images with given of two axes: RuntimeError: The size of tensor a (3) must match the size of tensor b (108) at non-singleton dimension 1
   the triangles of an image: RuntimeError: The size of tensor a (6) must match the size of tensor b (36) at non-singleton dimension 3
   images: runs
3. An encoder of images in a function over time
   transfer_entropy: RuntimeError: Given groups=1, weight of size [64, 1, 3, 3], expected input[1, 128, 1, 2] to have 1 channels, but got 128 channels instead
   conditional_transfer_entropy: RuntimeError: Given groups=1, weight of size [64, 1, 3, 3], expected input[1, 128, 1, 2] to have 1 channels, but got 128 channels instead
   active_information_storage: RuntimeError: Given groups=1, weight of size [64, 1, 3, 3], expected input[1, 128, 1, 2] to have 1 channels, but got 128 channels instead
   predictive_information: RuntimeError: Given groups=1, weight of size [64, 1, 3, 3], expected input[1, 128, 1, 2] to have 1 channels, but got 128 channels instead
   mi_rate: RuntimeError: Given groups=1, weight of size [64, 1, 3, 3], expected input[1, 128, 1, 3] to have 1 channels, but got 128 channels instead
   custom_quantity: RuntimeError: Given groups=1, weight of size [64, 1, 3, 3], expected input[1, 128, 1, 1] to have 1 channels, but got 128 channels instead
   transfer_entropy, encoder_y: RuntimeError: Given groups=1, weight of size [64, 1, 3, 3], expected input[1, 128, 1, 1] to have 1 channels, but got 128 channels instead
4. The networks that a call of transfer_entropy announces and trains, with 2 permutations
   one direction: "This call trains 6 networks." It trains 6. "Each permutation reruns the whole call. The test costs 2 times the call itself."
   both directions: "This call trains 12 networks." It trains 8. "Each permutation reruns the whole call. The test costs 2 times the call itself."
   both, pairs: "This call trains 48 networks." It trains 32. "Each permutation reruns the whole call. The test costs 2 times the call itself."
   both, a grid of 2: "This call trains 24 networks." It trains 16. "Each permutation reruns the whole call with all 2 configurations of sweep_grid. The test costs 2 times the call itself."
   both, 2 repeats: "This call trains 24 networks." It trains 16. "Each permutation reruns the whole call. The test costs 2 times the call itself."
   both, rigorous: "This call trains 72 networks." It trains 48. "Each permutation reruns the whole call. The test costs 2 times the call itself."
5. A conditional MI whose networks all fail to train
   Conditional MI: 2 of 2 repeats are left out of estimate_mean and estimate_std because a term came out negative on its training rows while its held-out value stood clearly above zero (I(X,W;Y) in 2, I(W;Y) in 2). The two values of that network contradict each other, so its repeat has no value. Those repeats are NaN in result.repeats, where failed_term names the term, and each network's values are in details[config_id]['trainings']. The usual causes are too few epochs or samples. Data far from unit scale can also cause it when the encoders do not scale their input.
6. An encoder of its own for the second side of dimensionality()
   dimensionality(x): a warning about two halves of the same recording
   dimensionality(x, y): a warning about two halves of the same recording
7. The largest score of a critic before the training
   separable, use_variational=False: 0.0000 in training, 0.0000 in evaluation
   separable, use_variational=True: 20.0957 in training, 0.0000 in evaluation
   concat, use_variational=False: 0.0000 in training, 0.0000 in evaluation
   concat, use_variational=True: 10.8197 in training, 0.0000 in evaluation
   hybrid, use_variational=False: 0.0000 in training, 0.0000 in evaluation
   hybrid, use_variational=True: 0.0000 in training, 0.0000 in evaluation

OUTPUT_AFTER (after the step F-99)
1. A critic of the caller with use_decoder=True. The loss of the reconstruction and the settings that the warning calls ignored
   {}                                             0.0028875  -
   {'encoder': 'mlp'}                             0.0028875  -
   {'activation': 'tanh'}                         0.0028654  -
   {'hidden_dim': 8}                              0.0030328  -
   {'hidden_dim_y': 8}                            0.0030320  -
   {'encoder_y': 'cnn'}                           0.0028329  -
   {'reconstruction_weight': 0.5}                 1.4436030  -
   {'decoder_output_activation_x': 'sigmoid'}     0.0031411  -
   {'kernel_size': 5}                             0.0028875  kernel_size
   {'dropout': 0.2}                               0.0028875  dropout
   A grid beside the same critic
   {'use_decoder': [False, True]}                 nan, 0.0028875
   {'encoder': ['mlp', 'cnn']}                    0.0028875, 0.0027974
   {'hidden_dim': [4, 8]}                         0.0029982, 0.0030328
   {'reconstruction_weight': [0.1, 0.5]}          0.2887307, 1.4436030
   {'kernel_size': [3, 5]}                        ValueError: sweep_grid varies 'kernel_size', but nothing in this call reads Model(kernel_size=...) (Model(custom_critic=...) builds the critic and tak
   A critic of the library with n_layers=0 and activation="tanh"
   use_decoder=True: no warning
   use_decoder=False: These settings have no effect in this call and are ignored: Model(activation=...) (applies to the encoders 'ml
2. A decoder of images beside a critic of the caller
   rows of two axes: ValueError: The decoder of Model(encoder='cnn2d') rebuilds images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (240, 16). Pass the images as they are, without a window, or choose an encoder for rows of their shape, such as Model(encoder='mlp').
   windows: ValueError: The decoder of Model(encoder='cnn2d') rebuilds images, rows of shape (samples, channels, height, width). The rows of `x` are windows of shape (samples, channels, window). Pass the images as they are, without a window, or choose an encoder for rows of their shape, such as Model(encoder='mlp').
   images beside rows of two axes: ValueError: The decoder of Model(encoder='cnn2d') rebuilds images, rows of shape (samples, channels, height, width). The rows of `y` are of the shape (120, 3). Pass the images as they are, without a window, or choose an encoder for rows of their shape, such as Model(encoder_y='mlp').
   images with given of two axes: ValueError: The decoder of Model(encoder='cnn2d') rebuilds images, rows of shape (samples, channels, height, width). The rows of `given` are of the shape (120, 3). Pass the images as they are, without a window, or choose an encoder for rows of their shape, such as Model(encoder='mlp').
   the triangles of an image: ValueError: dimensionality(channel_split_method='diagonal') splits each image into two triangles of pixels. A triangle has no rectangular shape (N, C, H, W), but the decoder of Model(encoder='cnn2d') needs one. The decoder of Model(encoder='mlp') rebuilds the triangles.
   images: runs
3. An encoder of images in a function over time
   transfer_entropy: ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). transfer_entropy() builds the rows of `source` as windows of shape (samples, channels, window). Choose an encoder for rows of their shape, such as Model(encoder='mlp').
   conditional_transfer_entropy: ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). conditional_transfer_entropy() builds the rows of `source` as windows of shape (samples, channels, window). Choose an encoder for rows of their shape, such as Model(encoder='mlp').
   active_information_storage: ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). active_information_storage() builds the rows of `x` as windows of shape (samples, channels, window). Choose an encoder for rows of their shape, such as Model(encoder='mlp').
   predictive_information: ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). predictive_information() builds the rows of `x` as windows of shape (samples, channels, window). Choose an encoder for rows of their shape, such as Model(encoder='mlp').
   mi_rate: ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). mi_rate() builds the rows of `x` as windows of shape (samples, channels, window). Choose an encoder for rows of their shape, such as Model(encoder='mlp').
   custom_quantity: ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). custom_quantity() builds the rows of `x` as windows of shape (samples, channels, window). Choose an encoder for rows of their shape, such as Model(encoder='mlp').
   transfer_entropy, encoder_y: ValueError: Model(encoder_y='cnn2d') reads images, rows of shape (samples, channels, height, width). transfer_entropy() builds the rows of `target` as windows of shape (samples, channels, window). Choose an encoder for rows of their shape, such as Model(encoder_y='mlp').
4. The networks that a call of transfer_entropy announces and trains, with 2 permutations
   one direction: "This call trains 6 networks." It trains 6. "Each permutation reruns the whole call. The test costs 2 times the call itself."
   both directions: "This call trains 8 networks." It trains 8. "Each permutation reruns the direction from `source` to `target`. The test costs 2 times the estimate of this direction."
   both, pairs: "This call trains 32 networks." It trains 32. "Each permutation reruns the direction from `source` to `target`. The test costs 2 times the estimate of this direction."
   both, a grid of 2: "This call trains 16 networks." It trains 16. "Each permutation reruns the direction from `source` to `target` with all 2 configurations of sweep_grid. The test costs 2 times the estimate of this direction."
   both, 2 repeats: "This call trains 16 networks." It trains 16. "Each permutation reruns the direction from `source` to `target`. The test costs 2 times the estimate of this direction."
   both, rigorous: "This call trains 48 networks." It trains 48. "Each permutation reruns the direction from `source` to `target`. The test costs 2 times the estimate of this direction."
5. A conditional MI whose networks all fail to train
   Conditional MI: 2 of 2 repeats are left out of estimate_mean and estimate_std because a term has no value. The network of a term failed to train or gave no value (I(X,W;Y) in 2, I(W;Y) in 2). Those repeats are NaN in result.repeats, where failed_term names the term, and each network's values are in details[config_id]['trainings'].
6. An encoder of its own for the second side of dimensionality()
   dimensionality(x): a warning about two halves of the same recording
   dimensionality(x, y): no warning
7. The largest score of a critic before the training
   separable, use_variational=False: 0.0000 in training, 0.0000 in evaluation
   separable, use_variational=True: 20.0957 in training, 0.0000 in evaluation
   concat, use_variational=False: 0.0000 in training, 0.0000 in evaluation
   concat, use_variational=True: 10.8197 in training, 0.0000 in evaluation
   hybrid, use_variational=False: 0.0000 in training, 0.0000 in evaluation
   hybrid, use_variational=True: 0.0000 in training, 0.0000 in evaluation
"""
import logging
import re
import warnings

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.analysis import task as task_module
from neural_mi.models.factory import build_critic

RNG = np.random.default_rng(0)
FLAT = RNG.standard_normal((240, 16))
FLAT_Y = FLAT[:, :3] + RNG.standard_normal((240, 3))
SIGNAL = RNG.standard_normal((1200, 2))
SIGNAL_Y = SIGNAL + RNG.standard_normal((1200, 2))
IMAGE = RNG.standard_normal((120, 1, 8, 8))
SMALL = dict(training=nmi.Training(max_epochs=3), show_progress=False, seed=0)


class Own(torch.nn.Module):
    """A critic of the caller that gives the embedding of each side."""

    def __init__(self, input_dim_x, input_dim_y):
        super().__init__()
        self.f = torch.nn.Linear(sum(input_dim_x) if isinstance(input_dim_x, tuple) else input_dim_x, 4)
        self.g = torch.nn.Linear(input_dim_y, 4)

    def get_embeddings(self, x, y):
        parts = x if isinstance(x, (tuple, list)) else (x,)
        return self.f(torch.cat([part.flatten(1) for part in parts], dim=1)), self.g(y.flatten(1))

    def forward(self, x, y):
        zx, zy = self.get_embeddings(x, y)
        return zx @ zy.T, torch.zeros(())


def answer(call, warns=''):
    """The result of ``call`` or the text of its error, and its warnings that contain ``warns``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            result = call()
        except Exception as error:
            return f'{type(error).__name__}: {error}', []
    return result, [str(w.message) for w in caught if warns and warns in str(w.message)]


def with_decoders(grid=None, **model):
    return answer(lambda: nmi.mi(SIGNAL, SIGNAL_Y, window_size=4, sweep_grid=grid, **SMALL, model=nmi.Model(
        custom_critic=Own, use_decoder=True, **model)), 'no effect')


def part_1():
    print('1. A critic of the caller with use_decoder=True. The loss of the reconstruction and the settings that the '
          'warning calls ignored')
    for model in ({}, dict(encoder='mlp'), dict(activation='tanh'), dict(hidden_dim=8), dict(hidden_dim_y=8),
                  dict(encoder_y='cnn'), dict(reconstruction_weight=0.5), dict(decoder_output_activation_x='sigmoid'),
                  dict(kernel_size=5), dict(dropout=0.2)):
        result, said = with_decoders(**model)
        ignored = re.findall(r'Model\((\w+)=\.\.\.\)', said[0].split(' (Model(custom_critic')[0]) if said else []
        print(f'   {str(model):46s} {result.get("decoder_recon_loss"):.7f}  {", ".join(ignored) or "-"}')
    print('   A grid beside the same critic')
    for grid in ({'use_decoder': [False, True]}, {'encoder': ['mlp', 'cnn']}, {'hidden_dim': [4, 8]},
                 {'reconstruction_weight': [0.1, 0.5]}, {'kernel_size': [3, 5]}):
        result, _ = with_decoders(grid)
        said = (result[:150] if isinstance(result, str)
                else ', '.join(f'{loss:.7f}' for loss in result.repeats['decoder_recon_loss']))
        print(f'   {str(grid):46s} {said}')
    print('   A critic of the library with n_layers=0 and activation="tanh"')
    for decoder in (True, False):
        linear = nmi.Model(n_layers=0, activation='tanh', use_decoder=decoder)
        _, said = answer(lambda: nmi.mi(FLAT, FLAT_Y, model=linear, **SMALL), 'no effect')
        print(f'   use_decoder={decoder}: {said[0][:110] if said else "no warning"}')


def part_2():
    print('2. A decoder of images beside a critic of the caller')
    images = dict(custom_critic=Own, use_decoder=True, encoder='cnn2d')
    calls = {'rows of two axes': lambda: nmi.mi(FLAT, FLAT_Y, model=nmi.Model(**images), **SMALL),
             'windows': lambda: nmi.mi(SIGNAL, SIGNAL_Y, window_size=4, model=nmi.Model(**images), **SMALL),
             'images beside rows of two axes': lambda: nmi.mi(IMAGE, FLAT_Y[:120], model=nmi.Model(**images), **SMALL),
             'images with given of two axes': lambda: nmi.conditional_mi(IMAGE, IMAGE, given=FLAT_Y[:120], **SMALL,
                                                                         model=nmi.Model(**images)),
             'the triangles of an image': lambda: nmi.dimensionality(
                 IMAGE, channel_split_method='diagonal', embedding_dims=[2], model=nmi.Model(**images), **SMALL),
             'images': lambda: nmi.mi(IMAGE, IMAGE, model=nmi.Model(**images), **SMALL)}
    for name, call in calls.items():
        result, _ = answer(call)
        print(f'   {name}: {result if isinstance(result, str) else "runs"}')


def part_3():
    print('3. An encoder of images in a function over time')
    s, k = SIGNAL[:, :1], dict(history_window=2)
    calls = {'transfer_entropy': lambda **m: nmi.transfer_entropy(source=s, target=s, **k, **m),
             'conditional_transfer_entropy': lambda **m: nmi.conditional_transfer_entropy(source=s, target=s, given=s,
                                                                                          **k, **m),
             'active_information_storage': lambda **m: nmi.active_information_storage(s, **k, **m),
             'predictive_information': lambda **m: nmi.predictive_information(s, **k, **m),
             'mi_rate': lambda **m: nmi.mi_rate(s, s, half_window_x=1, **k, **m),
             'custom_quantity': lambda **m: nmi.custom_quantity({'x': s, 'y': s}, {'A': [('x', 0)], 'B': [('y', 0)]},
                                                                **m)}
    for name, call in calls.items():
        result, _ = answer(lambda: call(model=nmi.Model(encoder='cnn2d'), **SMALL))
        print(f'   {name}: {result[:330] if isinstance(result, str) else "runs"}')
    result, _ = answer(lambda: calls['transfer_entropy'](model=nmi.Model(encoder_y='cnn2d'), **SMALL))
    print(f'   transfer_entropy, encoder_y: {result[:330] if isinstance(result, str) else "runs"}')


def part_4():
    print('4. The networks that a call of transfer_entropy announces and trains, with 2 permutations')
    trained, lines, train = [], [], task_module._train

    def counting(task, *args, **kwargs):
        if not task.time_steps:
            trained.append(1)
        return train(task, *args, **kwargs)

    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    nmi.logger.addHandler(handler)
    nmi.set_verbosity('info')
    task_module._train = counting
    x, y = SIGNAL[:160], SIGNAL_Y[:160]
    for name, settings in {'one direction': {}, 'both directions': dict(both_directions=True),
                           'both, pairs': dict(both_directions=True, pairwise=True),
                           'both, a grid of 2': dict(both_directions=True, sweep_grid={'hidden_dim': [4, 5]}),
                           'both, 2 repeats': dict(both_directions=True, n_repeats=2),
                           'both, rigorous': dict(both_directions=True, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3])),
                           }.items():
        trained.clear()
        lines.clear()
        _, said = answer(lambda: nmi.transfer_entropy(
            source=x, target=y, history_window=1, model=nmi.Model(hidden_dim=4, embedding_dim=2), seed=0,
            training=nmi.Training(max_epochs=1), permutation=nmi.Permutation(n_permutations=2), show_progress=False,
            **settings), 'Each permutation')
        announced = next(line for line in lines if line.startswith('This call trains'))
        print(f'   {name}: "{announced}" It trains {len(trained)}. "{said[0][said[0].index("Each permutation"):]}"')
    task_module._train = train
    nmi.set_verbosity('warning')
    nmi.logger.removeHandler(handler)


def part_5():
    print('5. A conditional MI whose networks all fail to train')
    x, w, y = np.random.default_rng(0).standard_normal((3, 200, 1))
    _, said = answer(lambda: nmi.conditional_mi(
        x, y, given=w, n_repeats=2, seed=0, show_progress=False,
        training=nmi.Training(max_epochs=5, learning_rate=1e30)), 'repeats are left out')
    print(f'   {said[0]}')


def part_6():
    print('6. An encoder of its own for the second side of dimensionality()')
    for name, signals in {'dimensionality(x)': (FLAT,), 'dimensionality(x, y)': (FLAT, FLAT_Y)}.items():
        _, said = answer(lambda: nmi.dimensionality(
            *signals, embedding_dims=[1], reference_dim=2, n_restarts=1, seed=0, show_progress=False,
            model=nmi.Model(hidden_dim=8, hidden_dim_y=4, use_shared_encoder=False),
            training=nmi.Training(max_epochs=1)), 'two halves of the same recording')
        print(f'   {name}: {"a warning about two halves of the same recording" if said else "no warning"}')


def part_7():
    print('7. The largest score of a critic before the training')
    x, y = torch.randn(64, 5, 4, generator=torch.Generator().manual_seed(0)), torch.ones(64, 3, 4)
    for critic in ('separable', 'concat', 'hybrid'):
        for variational in (False, True):
            torch.manual_seed(0)
            net = build_critic(critic, dict(
                input_dim_x=20, input_dim_y=12, n_channels_x=5, n_channels_y=3, window_size_x=4, window_size_y=4,
                embedding_dim=8, hidden_dim=16, n_layers=1, use_variational=variational))
            train, evaluation = (net.train(mode)(x, y)[0].abs().max().item() for mode in (True, False))
            print(f'   {critic}, use_variational={variational}: {train:.4f} in training, {evaluation:.4f} in '
                  f'evaluation')


if __name__ == '__main__':
    for part in (part_1, part_2, part_3, part_4, part_5, part_6, part_7):
        part()
