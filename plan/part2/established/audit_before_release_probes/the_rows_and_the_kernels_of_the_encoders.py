"""What each encoder reads: rows without a window, images, kernels of an odd and of an even size, the rows that trained a
saved network, and the settings of a class of the caller.

Part 1 passes rows of the shape (600, 3) and the same rows as windows of one sample, (600, 3, 1), to nmi.mi under each
encoder for windows. Part 2 passes images. Part 3 passes windows of 8 samples and images of 8 by 8 pixels under the
kernel sizes 1 to 5. Part 4 builds a decoder beside a critic of the caller. It prints the mean over 8 repeats and its
standard error. Part 5 gives the rows of part 1 back to the saved network of each encoder. Part 6 builds the two
classes of the section "Custom encoders and critics" of reference/USING.md in four quantities. Every other part prints
the estimates in bits, or the error of the call.

Run it from the root of the repository:
    python plan/part2/established/audit_before_release_probes/the_rows_and_the_kernels_of_the_encoders.py

OUTPUT BEFORE THE STEP F-109
PART 1. Rows without a window, and the same rows as windows of one sample
  gru          ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none.  | 0.751070
  lstm         ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. | 0.739633
  lru          0.848380 | 0.848380
  tcn          1.117851 | 1.117851
  transformer  1.094363 | 1.094363
  deepsets     1.143166 | 1.143166
  cnn          0.957418 | 0.957418
PART 2. Images
  gru          ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. 
  lstm         ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none.
  lru          0.589034
  tcn          0.072331
  transformer  1.056748
  deepsets     0.815859
  cnn          ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (600, 1, 8, 8). Model(encoder='cnn2d') ke
PART 3. The kernel sizes 1, 2, 3, 4 and 5
  cnn    1 1.551140
  cnn    2 ValueError: nmi.Model(kernel_size=...) must be an odd number, so that the kernel centres on its sample. It is 2.
  cnn    3 1.334082
  cnn    4 ValueError: nmi.Model(kernel_size=...) must be an odd number, so that the kernel centres on its sample. It is 4.
  cnn    5 0.986932
  cnn2d  1 1.009313
  cnn2d  2 ValueError: nmi.Model(kernel_size=...) must be an odd number, so that the kernel centres on its sample. It is 2.
  cnn2d  3 1.300971
  cnn2d  4 ValueError: nmi.Model(kernel_size=...) must be an odd number, so that the kernel centres on its sample. It is 4.
  cnn2d  5 1.206937
  tcn    1 0.464368
  tcn    2 0.901376
  tcn    3 1.240583
  tcn    4 1.392678
  tcn    5 1.456736
PART 4. The kernel sizes 3, 4 and 5 of the decoder beside a critic of the caller
  3 0.5418 +- 0.0443
  4 0.5465 +- 0.0462
  5 0.5465 +- 0.0462
PART 5. The saved network of each encoder on the rows of its training, and on them as windows of one sample
  mlp          embeddings of the sum -1229.4294 | embeddings of the sum -1229.4294
  gru          DataShapeError: The network of 'net.pt' cannot read rows of the shapes (600, 3) and (600, 2). It was trained on rows of X with | embeddings of the sum 307.3492
  lstm         DataShapeError: The network of 'net.pt' cannot read rows of the shapes (600, 3) and (600, 2). It was trained on rows of X with | embeddings of the sum -268.0306
  lru          DataShapeError: The network of 'net.pt' cannot read rows of the shapes (600, 3) and (600, 2). It was trained on rows of X with | embeddings of the sum -26.5897
  tcn          DataShapeError: The network of 'net.pt' cannot read rows of the shapes (600, 3) and (600, 2). It was trained on rows of X with | embeddings of the sum 1344.7788
  transformer  DataShapeError: The network of 'net.pt' cannot read rows of the shapes (600, 3) and (600, 2). It was trained on rows of X with | embeddings of the sum 2212.6531
  deepsets     DataShapeError: The network of 'net.pt' cannot read rows of the shapes (600, 3) and (600, 2). It was trained on rows of X with | embeddings of the sum -1009.9934
  cnn          DataShapeError: The network of 'net.pt' cannot read rows of the shapes (600, 3) and (600, 2). It was trained on rows of X with | embeddings of the sum 64.9393
PART 6. The classes of reference/USING.md
  MyEmbedding          mi                       0.857056
  MyEmbedding          conditional_mi           TypeError: MyEmbedding.__init__() takes from 3 to 4 positional arguments but 5 were given
  MyEmbedding          interaction_information  TypeError: MyEmbedding.__init__() takes from 3 to 4 positional arguments but 5 were given
  MyEmbedding          transfer_entropy         TypeError: MyEmbedding.__init__() takes from 3 to 4 positional arguments but 5 were given
  MySequenceEmbedding  mi                       0.659743
  MySequenceEmbedding  conditional_mi           TypeError: MySequenceEmbedding.__init__() takes 3 positional arguments but 5 were given
  MySequenceEmbedding  interaction_information  TypeError: MySequenceEmbedding.__init__() takes 3 positional arguments but 5 were given
  MySequenceEmbedding  transfer_entropy         TypeError: MySequenceEmbedding.__init__() takes 3 positional arguments but 5 were given
OUTPUT AFTER THE STEP F-109
PART 1. Rows without a window, and the same rows as windows of one sample
  gru          0.751070 | 0.751070
  lstm         0.739633 | 0.739633
  lru          0.848380 | 0.848380
  tcn          1.117851 | 1.117851
  transformer  1.094363 | 1.094363
  deepsets     1.143166 | 1.143166
  cnn          0.957418 | 0.957418
PART 2. Images
  gru          0.656175
  lstm         0.536049
  lru          0.589034
  tcn          0.072331
  transformer  1.056748
  deepsets     0.815859
  cnn          ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (600, 1, 8, 8). Model(encoder='cnn2d') ke
PART 3. The kernel sizes 1, 2, 3, 4 and 5
  cnn    1 1.551140
  cnn    2 1.253262
  cnn    3 1.334082
  cnn    4 0.916912
  cnn    5 0.986932
  cnn2d  1 1.009313
  cnn2d  2 1.049594
  cnn2d  3 1.300971
  cnn2d  4 0.944055
  cnn2d  5 1.206937
  tcn    1 0.464368
  tcn    2 0.901376
  tcn    3 1.240583
  tcn    4 1.392678
  tcn    5 1.456736
PART 4. The kernel sizes 3, 4 and 5 of the decoder beside a critic of the caller
  3 0.5418 +- 0.0443
  4 0.5287 +- 0.0420
  5 0.5465 +- 0.0462
PART 5. The saved network of each encoder on the rows of its training, and on them as windows of one sample
  mlp          embeddings of the sum -1229.4294 | embeddings of the sum -1229.4294
  gru          embeddings of the sum 307.3492 | embeddings of the sum 307.3492
  lstm         embeddings of the sum -268.0306 | embeddings of the sum -268.0306
  lru          embeddings of the sum -26.5897 | embeddings of the sum -26.5897
  tcn          embeddings of the sum 1344.7788 | embeddings of the sum 1344.7788
  transformer  embeddings of the sum 2212.6531 | embeddings of the sum 2212.6531
  deepsets     embeddings of the sum -1009.9934 | embeddings of the sum -1009.9934
  cnn          embeddings of the sum 64.9393 | embeddings of the sum 64.9393
PART 6. The classes of reference/USING.md
  MyEmbedding          mi                       0.857056
  MyEmbedding          conditional_mi           0.351634
  MyEmbedding          interaction_information  -0.418977
  MyEmbedding          transfer_entropy         0.000000
  MySequenceEmbedding  mi                       0.659743
  MySequenceEmbedding  conditional_mi           0.217357
  MySequenceEmbedding  interaction_information  -0.538322
  MySequenceEmbedding  transfer_entropy         0.002300
"""
import os
import tempfile
import warnings

import numpy as np
import torch
import torch.nn as nn

import neural_mi as nmi
from neural_mi.models import BaseEncoder

warnings.simplefilter('ignore')
nmi.set_verbosity('error')
RNG = np.random.default_rng(0)
N = 600
Z = RNG.normal(size=(N, 1))
ROWS = Z + 0.5 * RNG.normal(size=(N, 3)), Z + 0.5 * RNG.normal(size=(N, 2))
ONE_SAMPLE = tuple(rows[:, :, None] for rows in ROWS)
WINDOWS = tuple(Z[:, :, None] + RNG.normal(size=(N, channels, 8)) for channels in (3, 2))
IMAGES = tuple(Z[:, :, None, None] + 2 * RNG.normal(size=(N, 1, 8, 8)) for _ in range(2))
THIRD = Z + 0.5 * RNG.normal(size=(N, 1))
SETTINGS = dict(training=nmi.Training(max_epochs=6, batch_size=32, learning_rate=5e-3), device='cpu',
                show_progress=False, seed=0)


def model(**settings):
    return nmi.Model(**{'hidden_dim': 16, 'embedding_dim': 4, 'n_layers': 1, **settings})


def said(call):
    try:
        result = call()
    except Exception as error:
        return f"{type(error).__name__}: {' '.join(str(error).split())[:110]}"
    if hasattr(result, 'dataframe'):
        return f"{result.dataframe['estimate_mean'].iloc[0]:.6f}"
    return f"embeddings of the sum {result[0].sum():.4f}"


class MyEmbedding(BaseEncoder):
    def __init__(self, input_dim, embedding_dim, hidden_dim=64, **kwargs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, embedding_dim))

    def forward(self, x):
        return self.net(x.flatten(1))


class MySequenceEmbedding(BaseEncoder):
    input_style = 'channels'

    def __init__(self, input_dim, embedding_dim, **kwargs):
        super().__init__()
        self.net = nn.GRU(input_dim, embedding_dim, batch_first=True)

    def forward(self, x):
        _, h = self.net(x.permute(0, 2, 1))
        return h.squeeze(0)


class Critic(nn.Module):
    def __init__(self, input_dim_x, input_dim_y):
        super().__init__()
        self.of_x, self.of_y = nn.Linear(input_dim_x, 4), nn.Linear(input_dim_y, 4)

    def get_embeddings(self, x, y):
        return self.of_x(x.flatten(1)), self.of_y(y.flatten(1))

    def forward(self, x, y):
        z_x, z_y = self.get_embeddings(x, y)
        return z_x @ z_y.T, torch.tensor(0.0)


if __name__ == '__main__':
    encoders = ('gru', 'lstm', 'lru', 'tcn', 'transformer', 'deepsets', 'cnn')
    print('PART 1. Rows without a window, and the same rows as windows of one sample')
    for name in encoders:
        print(f'  {name:12}', ' | '.join(said(lambda: nmi.mi(*rows, model=model(encoder=name), **SETTINGS))
                                         for rows in (ROWS, ONE_SAMPLE)))
    print('PART 2. Images')
    for name in encoders:
        print(f'  {name:12}', said(lambda: nmi.mi(*IMAGES, model=model(encoder=name), **SETTINGS)))
    print('PART 3. The kernel sizes 1, 2, 3, 4 and 5')
    for name, rows in (('cnn', WINDOWS), ('cnn2d', IMAGES), ('tcn', WINDOWS)):
        for size in (1, 2, 3, 4, 5):
            print(f'  {name:6} {size}', said(lambda: nmi.mi(*rows, model=model(encoder=name, kernel_size=size),
                                                            **SETTINGS)))
    print('PART 4. The kernel sizes 3, 4 and 5 of the decoder beside a critic of the caller')
    longer = dict(SETTINGS, training=nmi.Training(max_epochs=20, batch_size=32, learning_rate=5e-3), n_repeats=8)
    for size in (3, 4, 5):
        row = nmi.mi(*WINDOWS, model=model(custom_critic=Critic, encoder='cnn', kernel_size=size, use_decoder=True),
                     **longer).dataframe.iloc[0]
        print(f"  {size} {row['estimate_mean']:.4f} +- {row['estimate_std'] / 8 ** 0.5:.4f}")
    print('PART 5. The saved network of each encoder on the rows of its training, and on them as windows of one sample')
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        for name in ('mlp',) + encoders:
            nmi.mi(*ONE_SAMPLE, model=model(encoder=name), output=nmi.Output(save_best_model_path='net.pt'), **SETTINGS)
            print(f'  {name:12}', ' | '.join(said(lambda: nmi.extract_embeddings('net.pt', *rows))
                                             for rows in (ROWS, ONE_SAMPLE)))
            os.remove('net.pt')
        os.chdir('/')
    print('PART 6. The classes of reference/USING.md')
    for made in (MyEmbedding, MySequenceEmbedding):
        settings = dict(SETTINGS, model=model(custom_encoder=made))
        for name, call in {
                'mi': lambda: nmi.mi(*ROWS, **settings),
                'conditional_mi': lambda: nmi.conditional_mi(*ROWS, given=THIRD, **settings),
                'interaction_information': lambda: nmi.interaction_information(*ROWS, THIRD, **settings),
                'transfer_entropy': lambda: nmi.transfer_entropy(source=ROWS[0], target=ROWS[1], history_window=3,
                                                                 **settings)}.items():
            print(f'  {made.__name__:20} {name:24}', said(call))
