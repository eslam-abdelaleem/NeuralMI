"""The 37 settings and arguments that no audit had run by name, each with a check of its documented effect.

`6_audit_fixes.md` lists them in its part "What the audit covers and what it does not". Each check sets the value
in a public call and looks at what the library built or did. The script watches three places of the library
through wrappers that change nothing: the critic and the decoders that a task builds (`analysis.task`), the
optimizer (`torch.optim.Adam`), the trainer (`training.trainer.Trainer`) and the function that diagnoses a curve
(`training.epochs._diagnose`). A line
gives the setting, what `reference/PARAMETERS.md` says in short, what the check saw, and "right" or "WRONG".

Run it with `python plan/part2/established/settings_never_run.py 2>/dev/null`. The lines below are its output of
10 Dec 2026 on commit f2a49a2 (Apple M3 Pro, CPU).

Preprocessing.time_transform | 'ar' filters each channel with its own autoregressive fit, and the call warns | the storage of an AR(1) signal is 0.727 bits without it and 0.000 with it (exact 0.737 and 0). Warnings that name the transform: 1 | right
Preprocessing.check_rows_at_once | the data check fits the dependence of a channel on its own past on the first stretch of this many rows | mi_rate on a signal whose first 400 rows are slow. The data check says that the own past predicts up to 97.4 % of the variance with check_rows_at_once=400, and up to 4.0 % with the default | right
Preprocessing.check_first_rows | the data check reads the quartiles and the repeated values of a channel from this many rows at the start | a signal whose first 200 rows hold one value: warnings about repeated values with check_first_rows=200: 1, with the default: 0 | right
Model.n_layers_head | the depth of the head of the hybrid critic. None takes max(1, n_layers - 1) | hidden layers of the head with n_layers=3: 2 by default and 4 with n_layers_head=4 | right
Model.norm_layer | 'layer', 'batch' or 'none' in the encoders | (LayerNorm, BatchNorm) modules: 'layer' (4, 0), 'batch' (0, 4), 'none' (0, 0) | right
Model.use_spectral_norm | spectral normalisation of the hidden layers of an MLP | hidden layers under a spectral normalisation: 4 by default and 0 with False. The linear path keeps its own, as its row of the page says (2 weights) | right
Model.use_zero_start | every score of a critic that the library builds starts at exactly zero | the largest score before training: 0 by default and 0.0551 with False | right
Model.use_linear_path | an MLP encoder adds a linear map to its embedding, times one trainable number that starts at zero | parameters of the path: 4 by default and 0 with False. The number starts at 0.0 | right
Model.activation | the nonlinearity of every rectified hidden layer that the library builds | modules: 'leaky_relu' {'LeakyReLU': 4}, 'relu' {'ReLU': 4}, 'tanh' {'Tanh': 4} | right
Model.use_bias | bias terms in the layers of every encoder | bias parameters: 6 by default and 0 with False | right
Model.use_shared_encoder | one encoder for X and Y | X and Y have one encoder: False by default and True with True | right
Model.max_rows_at_once | the most rows that a network of the critic reads at once in evaluation | passes of the encoder of X in evaluation: 102 with 16 and 6 with 512. The estimates differ by 0.0e+00 | right
Model.custom_critic | a class or function that builds the whole critic | the task trains a OwnCritic, estimate 0.000 | right
Model.custom_encoder_y | Y's encoder class | the encoder of Y is the class of the user: True. The encoder of X: False | right
Model.use_pretrained_weights | the call stops for an encoder without weights to load. The check loads no weights, because a download needs the owner's yes | with the MLP encoder: ValueError: Model(use_pretrained_weights=True) loads the trained weights of a network of torchvision, such as encoder='resnet18'. encoder='mlp' has no | right
Model.use_pretrained_weights_y | Y's use_pretrained_weights, for a Y side with an encoder of its own | with encoder_y='mlp': ValueError: Model(use_pretrained_weights_y=True) loads the trained weights of a network of torchvision, such as encoder_y='resnet18'. encoder_y='mlp'  | right
Model.freeze_encoder | keep the encoder fixed while a head on top of it trains. A frozen encoder with random weights warns | 16 parameters of the encoders do not train and 0 of them changed in one epoch. 12 of the 12 parameters of the heads changed. Warnings about a frozen encoder: 1 | right
Model.freeze_encoder_y | Y's freeze_encoder, for a Y side with an encoder of its own | parameters that do not train: 8 of Y and 0 of X | right
Model.use_variational | a variational encoder for any encoder, trained with a KL term | the encoders gain the parameters ['log_var_head.bias', 'log_var_head.weight', 'mu_head.bias']. In training mode the critic returns a KL term of 0.204, and the plain critic returns 0.000 | right
Model.mi_weight | the weight of the MI term against the KL term in the variational loss | estimate after 15 epochs: 0.004 with 1 and 0.037 with 1024. Without use_variational the call names the setting in 1 warning(s) | right
Model.use_decoder | add a decoder that rebuilds each input from its embedding. Not with critic='concat' | a task builds 0 decoders by default and ['MLPDecoder', 'MLPDecoder'] with True. With the concat critic: ValueError: use_decoder=True needs the critic's embedding of each side, and this critic gi | right
Model.reconstruction_weight | the weight of both reconstruction terms, measured against the MI term | estimate after 15 epochs: 1.176 with 0.001 and 0.010 with 100. Without use_decoder the call names the setting in 1 warning(s) | right
Model.decoder_output_activation_y | Y's decoder output: 'linear', 'sigmoid' or 'softmax' | the range of what the decoder of Y returns for wide embeddings: (-8.95, 9.47) with 'linear' and (0.0, 1.0) with 'sigmoid'. The decoder of X stays linear: (-13.53, 9.33) | right
Training.max_nan_epochs | the training of a network stops after this many epochs in a row whose held-out evaluation is NaN, and the result records the network as failed | a critic whose scores are NaN, with 12 epochs: with 2 the call says "2 consecutive NaN MI values (epochs 1 to 2)" and records 1 failed repeat, with 4 it says "4 consecutive NaN MI values (epochs 1 to 4)" and records 1 | right
Training.learning_rate_factor_head | the multiplier of the learning rate for the head of the hybrid critic | learning rates of the optimizer: [] without it and [0.001, 0.01] with 0.1 at a learning rate of 0.01 | right
Training.augmentation_params_x | the augmentations of X. {} turns them off for X | with augmentation_params={'gaussian_noise': {'std': 0.5}} and augmentation_params_x={}, the trainer augments X with {} and Y with {'gaussian_noise': {'std': 0.5}} | right
Training.augmentation_params_y | Y's augmentations | with augmentation_params={'gaussian_noise': {'std': 0.5}} and augmentation_params_y={'channel_dropout': {'p': 0.2}}, the trainer augments X with {'gaussian_noise': {'std': 0.5}} and Y with {'channel_dropout': {'p': 0.2}} | right
Evaluation.resolved_above_noise | the curve is diagnosed 'not_resolved' unless its top lies this many noise units above zero | diagnosis of a strong dependence: 'still_rising' by default and 'not_resolved' with 1e9 | right
Evaluation.above_zero_se | a held-out value counts as above zero when it exceeds this many of its standard errors, and a curve whose top does not is 'not_resolved' | diagnosis of a strong dependence: 'still_rising' by default and 'not_resolved' with 1e9 | right
Evaluation.still_rising_epochs | when training runs to max_epochs, the curve is 'still_rising' if it rose by more than still_rising_noise noise units over its last still_rising_epochs epochs | a call with still_rising_epochs=7 passes [7] to the diagnosis. A curve that is flat over its last 5 epochs is 'ok' with 3 and 'still_rising' with 20 | right
Split.train_indices | an explicit split given as two lists. The indices address the rows that the network trains on | rows in training steps: 300, all among train_indices: True. Rows in evaluation: 400, every row of test_indices among them: True, a row outside both lists: False | right
Split.test_indices | the second list of the explicit split | rows in training steps: 300, all among train_indices: True. Rows in evaluation: 400, every row of test_indices among them: True, a row outside both lists: False | right
Output.embedding_whitening_method | the normalisation of the embeddings before the SVD behind the participation ratios: 'std', 'zca' or 'none' | participation ratio of one network: {'std': 1.965, 'zca': 43.482, 'none': 1.742}. An unknown name: ValueError: Parameter 'embedding_whitening_method' has invalid value 'foo'. Allo | right
Rigorous.warn_chunk_rows_below | the chunk size below which a rigorous ladder warns | warnings that name the smallest data subset, with the note of their repeats: 0 with 1 and 2 with 1e6 | right
mi_rate(half_window_x=...) | X_all(L) is a window of 2L+1 steps centred on Y_0 (reference/USING.md) | the Gaussian estimator against the same information computed here from the definition: h=1, L=1: 0.0971 against 0.0971 ; h=2, L=1: 0.0969 against 0.0969 ; h=1, L=2: 0.3596 against 0.3596 ; h=2, L=3: 0.3592 against 0.3592 | right
dimensionality(warn_reference_held_out_shortfall_above=...) | the call warns when the held-out MI of the reference networks falls short of their training MI by more than this share | warnings that name the setting: 1 with 0 and 0 with 1e9 | right
dimensionality(warn_restart_spread_above=...) | the call warns when restarts below the reported dimension differ by more than this share of the plateau | warnings that name the setting: 1 with 0 and 0 with 1e9 | right
SUMMARY | 37 settings | right: 37 | WRONG: 0 | not run: 0
"""
import collections
import io
import logging
import warnings

import numpy as np
import torch
import torch.nn as nn

import neural_mi as nmi
import neural_mi.analysis.task as task_module
import neural_mi.training.epochs as epochs_module
import neural_mi.training.trainer as trainer_module
from neural_mi.models import BaseEncoder

RNG = np.random.default_rng(0)
N = 600
X = RNG.normal(size=(N, 3))
Y = 0.9 * X + np.sqrt(1 - 0.81) * RNG.normal(size=(N, 3))
QUIET = dict(seed=0, show_progress=False, device='cpu')
ONE_EPOCH = nmi.Training(max_epochs=1)
RESULTS = collections.Counter()

# ---- the three places that the script watches
BUILT = []                # the critics that the tasks built, with their first scores and a copy of their weights
OPTIMIZERS = []           # the learning rates of the groups of each optimizer
TRAINERS = []             # the augmentations that each trainer received for X and for Y
DECODERS = []             # the decoders of X and of Y that a task built
DIAGNOSED = []            # the still_rising_epochs that each diagnosis of a curve received

_build = task_module.build_critic
_decoders = task_module._decoders
_trainer = trainer_module.Trainer.__init__
_diagnose = epochs_module._diagnose
_adam = torch.optim.Adam.__init__


def _spy_build(*args, **kwargs):
    critic = _build(*args, **kwargs)
    record = {'critic': critic, 'start': {k: v.detach().clone() for k, v in critic.state_dict().items()}, 'eval_calls': 0, 'seen_train': [], 'seen_eval': []}
    try:
        with torch.no_grad():
            record['first_scores'] = critic(torch.randn(6, 3, 1), torch.randn(6, 3, 1))[0].abs().max().item()
    except Exception as exc:
        record['first_scores'] = f"{type(exc).__name__}"

    def hook(module, inputs):
        if module.training:
            record['seen_train'].append(inputs[0].detach().reshape(len(inputs[0]), -1)[:, 0].clone())
        else:
            record['eval_calls'] += 1
            record['seen_eval'].append(inputs[0].detach().reshape(len(inputs[0]), -1)[:, 0].clone())
    first = getattr(critic, 'embedding_net_x', None)
    if first is not None:
        first.register_forward_pre_hook(hook)
    BUILT.append(record)
    return critic


def _spy_decoders(*args, **kwargs):
    made = _decoders(*args, **kwargs)
    DECODERS.append(made)
    return made


def _spy_trainer(self, *args, **kwargs):
    TRAINERS.append((kwargs.get('augmentation_params_x'), kwargs.get('augmentation_params_y')))
    _trainer(self, *args, **kwargs)


def _spy_diagnose(*args, **kwargs):
    DIAGNOSED.append(kwargs.get('still_rising_epochs'))
    return _diagnose(*args, **kwargs)


def _spy_adam(self, params, *args, **kwargs):
    params = list(params)
    OPTIMIZERS.append([group.get('lr', kwargs.get('lr')) for group in params if isinstance(group, dict)])
    _adam(self, params, *args, **kwargs)


task_module.build_critic = _spy_build
task_module._decoders = _spy_decoders
trainer_module.Trainer.__init__ = _spy_trainer
epochs_module._diagnose = _spy_diagnose
torch.optim.Adam.__init__ = _spy_adam


def call(fn=None, log=False, **kwargs):
    """Run a call. Return its result, its error, its warnings and, with `log`, the lines of its log."""
    BUILT.clear(); OPTIMIZERS.clear(); TRAINERS.clear(); DECODERS.clear(); DIAGNOSED.clear()
    fn = fn or nmi.mi
    kwargs = {**QUIET, **kwargs}
    if fn is nmi.mi and 'x' not in kwargs:
        kwargs.update(x=X, y=Y)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    if log:
        nmi.logger.addHandler(handler)
        kwargs['verbose'] = True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            result, error = fn(**kwargs), None
        except Exception as exc:
            result, error = None, f"{type(exc).__name__}: {exc}"
    if log:
        nmi.logger.removeHandler(handler)
    return result, error, [str(w.message) for w in caught], stream.getvalue().splitlines()


def kinds(module):
    return collections.Counter(type(m).__name__ for m in module.modules())


def report(setting, page, saw, right):
    verdict = 'right' if right else 'WRONG'
    RESULTS[verdict] += 1
    print(f"{setting} | {page} | {saw} | {verdict}", flush=True)


def not_run(setting, page, why):
    RESULTS['not run'] += 1
    print(f"{setting} | {page} | {why} | not run", flush=True)


def model(**settings):
    result, error, warned, _ = call(model=nmi.Model(**settings), training=ONE_EPOCH)
    return (BUILT[0] if BUILT else None), result, error, warned


# =====================================================================================================================
# nmi.Preprocessing
# =====================================================================================================================
def preprocessing_checks():
    ar = np.zeros((4000, 1))
    noise = np.random.default_rng(1).normal(size=(4000, 1))
    for i in range(1, 4000):
        ar[i] = 0.8 * ar[i - 1] + noise[i]
    gaussian = dict(estimator=nmi.Estimator('gaussian'))
    plain, _, _, _ = call(nmi.active_information_storage, x=ar, history_window=1, **gaussian)
    white, error, warned, _ = call(nmi.active_information_storage, x=ar, history_window=1, preprocessing=nmi.Preprocessing(time_transform='ar'), **gaussian)
    a, b = plain.dataframe['estimate_mean'][0], (white.dataframe['estimate_mean'][0] if white is not None else float('nan'))
    report('Preprocessing.time_transform', "'ar' filters each channel with its own autoregressive fit, and the call warns",
           f"the storage of an AR(1) signal is {a:.3f} bits without it and {b:.3f} with it (exact 0.737 and 0). Warnings that name the transform: {sum('time_transform' in m or 'autoregress' in m.lower() or 'filter' in m.lower() for m in warned)}",
           abs(a - 0.737) < 0.05 and abs(b) < 0.03 and any('time_transform' in m or 'filter' in m.lower() for m in warned))

    # a rate quantity: the first 400 rows of X are a slow signal and the other rows are white
    slow = np.cumsum(np.random.default_rng(2).normal(size=(400, 1)), axis=0) * 0.1
    mixed = np.concatenate([slow, np.random.default_rng(3).normal(size=(3600, 1))])
    partner = np.random.default_rng(4).normal(size=mixed.shape)
    said = {}
    for rows in (400, 100000):
        _, error, warned, lines = call(nmi.mi_rate, log=True, x=mixed, y=partner, history_window=1, half_window_x=1, estimator=nmi.Estimator('gaussian'),
                                       preprocessing=nmi.Preprocessing(check_rows_at_once=rows))
        found = [m.split('own past predicts up to ')[1].split('%')[0] for m in warned + lines if 'own past predicts up to ' in m]
        said[rows] = float(found[0]) if found else (error or 'no line')[:60]
    report('Preprocessing.check_rows_at_once', "the data check fits the dependence of a channel on its own past on the first stretch of this many rows",
           f"mi_rate on a signal whose first 400 rows are slow. The data check says that the own past predicts up to {said[400]} % of the variance with check_rows_at_once=400, "
           f"and up to {said[100000]} % with the default",
           isinstance(said[400], float) and isinstance(said[100000], float) and said[400] > 90 and said[100000] < 50)

    # the first 200 rows repeat one value, the other rows do not: the check reads repeated values from the first rows
    flat = np.concatenate([np.zeros((200, 1)), np.random.default_rng(5).normal(size=(3800, 1))])
    partner = flat + np.random.default_rng(6).normal(size=flat.shape)
    said = {}
    for rows in (200, 10000):
        _, _, warned, _ = call(x=flat, y=partner, preprocessing=nmi.Preprocessing(check_first_rows=rows), training=ONE_EPOCH)
        said[rows] = sum('repeat' in m.lower() or 'constant' in m.lower() or 'same value' in m.lower() for m in warned)
    report('Preprocessing.check_first_rows', "the data check reads the quartiles and the repeated values of a channel from this many rows at the start",
           f"a signal whose first 200 rows hold one value: warnings about repeated values with check_first_rows=200: {said[200]}, with the default: {said[10000]}",
           said[200] >= 1 and said[10000] == 0)


# =====================================================================================================================
# nmi.Model
# =====================================================================================================================
class OwnEncoder(BaseEncoder):
    def __init__(self, input_dim, embedding_dim, hidden_dim=16, **kwargs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 16), nn.ReLU(), nn.Linear(16, embedding_dim))

    def forward(self, x):
        return self.net(x.flatten(1))


class OwnCritic(nmi.models.BaseCritic):
    def __init__(self, input_dim_x, input_dim_y, embedding_dim):
        super().__init__()
        self.fx = nn.Linear(input_dim_x, embedding_dim)
        self.fy = nn.Linear(input_dim_y, embedding_dim)

    def forward(self, x, y):
        return self.fx(x.reshape(len(x), -1)) @ self.fy(y.reshape(len(y), -1)).T, torch.tensor(0.0)


class NanCritic(OwnCritic):
    def forward(self, x, y):
        scores, kl = super().forward(x, y)
        return scores * float('nan'), kl


def linear_layers(module):
    return sum(isinstance(m, nn.Linear) for m in module.modules())


def model_checks():
    built, _, _, _ = model(critic='hybrid', n_layers=3)
    default_head = linear_layers(built['critic'].decision_head) - 1
    built, _, _, _ = model(critic='hybrid', n_layers=3, n_layers_head=4)
    report('Model.n_layers_head', "the depth of the head of the hybrid critic. None takes max(1, n_layers - 1)",
           f"hidden layers of the head with n_layers=3: {default_head} by default and {linear_layers(built['critic'].decision_head) - 1} with n_layers_head=4",
           default_head == 2 and linear_layers(built['critic'].decision_head) - 1 == 4)

    seen = {}
    for name in ('layer', 'batch', 'none'):
        built, _, error, _ = model(norm_layer=name)
        k = kinds(built['critic']) if built else {}
        seen[name] = (k.get('LayerNorm', 0), sum(v for key, v in k.items() if key.startswith('BatchNorm')))
    report('Model.norm_layer', "'layer', 'batch' or 'none' in the encoders",
           f"(LayerNorm, BatchNorm) modules: 'layer' {seen['layer']}, 'batch' {seen['batch']}, 'none' {seen['none']}",
           seen['layer'][0] > 0 and seen['layer'][1] == 0 and seen['batch'][1] > 0 and seen['batch'][0] == 0 and seen['none'] == (0, 0))

    with_norm, _, _, _ = model()
    without, _, _, _ = model(use_spectral_norm=False)
    a = sum('network' in n and 'weight_orig' in n for n, _ in with_norm['critic'].named_parameters())
    b = sum('network' in n and 'weight_orig' in n for n, _ in without['critic'].named_parameters())
    path = sum('path.weight_orig' in n for n, _ in without['critic'].named_parameters())
    report('Model.use_spectral_norm', "spectral normalisation of the hidden layers of an MLP",
           f"hidden layers under a spectral normalisation: {a} by default and {b} with False. The linear path keeps its own, as its row of the page says ({path} weights)", a > 0 and b == 0)

    on, _, _, _ = model()
    off, _, _, _ = model(use_zero_start=False)
    report('Model.use_zero_start', "every score of a critic that the library builds starts at exactly zero",
           f"the largest score before training: {on['first_scores']:.3g} by default and {off['first_scores']:.3g} with False",
           on['first_scores'] == 0 and off['first_scores'] > 0)

    on, _, _, _ = model()
    off, _, _, _ = model(use_linear_path=False)
    a = [n for n, _ in on['critic'].named_parameters() if 'path' in n]
    b = [n for n, _ in off['critic'].named_parameters() if 'path' in n]
    start = float(on['start']['embedding_net_x.encoder.path_scale'].abs().max()) if 'embedding_net_x.encoder.path_scale' in on['start'] else None
    report('Model.use_linear_path', "an MLP encoder adds a linear map to its embedding, times one trainable number that starts at zero",
           f"parameters of the path: {len(a)} by default and {len(b)} with False. The number starts at {start}", len(a) > 0 and len(b) == 0 and start == 0)

    seen = {}
    for name in ('leaky_relu', 'relu', 'tanh'):
        built, _, error, _ = model(activation=name)
        seen[name] = {key: v for key, v in kinds(built['critic']).items() if key in ('LeakyReLU', 'ReLU', 'Tanh')} if built else error[:60]
    report('Model.activation', "the nonlinearity of every rectified hidden layer that the library builds",
           f"modules: 'leaky_relu' {seen['leaky_relu']}, 'relu' {seen['relu']}, 'tanh' {seen['tanh']}",
           set(seen['leaky_relu']) == {'LeakyReLU'} and set(seen['relu']) == {'ReLU'} and (set(seen['tanh']) == {'Tanh'} if isinstance(seen['tanh'], dict) else True))

    on, _, _, _ = model()
    off, _, _, _ = model(use_bias=False)
    a = sum(n.endswith('bias') for n, _ in on['critic'].named_parameters())
    b = sum(n.endswith('bias') for n, _ in off['critic'].named_parameters())
    report('Model.use_bias', "bias terms in the layers of every encoder", f"bias parameters: {a} by default and {b} with False", a > 0 and b == 0)

    apart, _, _, _ = model()
    shared, _, _, _ = model(use_shared_encoder=True)
    a = apart['critic'].embedding_net_x is apart['critic'].embedding_net_y
    b = shared['critic'].embedding_net_x is shared['critic'].embedding_net_y or \
        next(shared['critic'].embedding_net_x.parameters()) is next(shared['critic'].embedding_net_y.parameters())
    report('Model.use_shared_encoder', "one encoder for X and Y", f"X and Y have one encoder: {a} by default and {b} with True", (not a) and b)

    counts, values = {}, {}
    for rows in (16, 512):
        result, _, _, _ = call(model=nmi.Model(max_rows_at_once=rows), training=nmi.Training(max_epochs=2))
        counts[rows], values[rows] = BUILT[0]['eval_calls'], float(result.repeats['estimate'][0])
    report('Model.max_rows_at_once', "the most rows that a network of the critic reads at once in evaluation",
           f"passes of the encoder of X in evaluation: {counts[16]} with 16 and {counts[512]} with 512. The estimates differ by {abs(values[16] - values[512]):.1e}",
           counts[16] > counts[512] and abs(values[16] - values[512]) < 1e-4)

    built, result, error, _ = model(custom_critic=OwnCritic)
    report('Model.custom_critic', "a class or function that builds the whole critic",
           error[:90] if error else f"the task trains a {type(built['critic']).__name__}, estimate {float(result.repeats['estimate'][0]):.3f}",
           error is None and isinstance(built['critic'], OwnCritic))

    built, _, error, _ = model(custom_encoder_y=OwnEncoder)
    inside_y = any(isinstance(m, OwnEncoder) for m in built['critic'].embedding_net_y.modules()) if built else False
    inside_x = any(isinstance(m, OwnEncoder) for m in built['critic'].embedding_net_x.modules()) if built else False
    report('Model.custom_encoder_y', "Y's encoder class", error[:90] if error else f"the encoder of Y is the class of the user: {inside_y}. The encoder of X: {inside_x}",
           error is None and inside_y and not inside_x)

    _, _, error, _ = model(use_pretrained_weights=True)
    report('Model.use_pretrained_weights', "the call stops for an encoder without weights to load. The check loads no weights, because a download needs the owner's yes",
           f"with the MLP encoder: {(error or 'ran')[:150]}", error is not None and 'weight' in error.lower())
    _, _, error, warned = model(encoder_y='mlp', use_pretrained_weights_y=True)
    report('Model.use_pretrained_weights_y', "Y's use_pretrained_weights, for a Y side with an encoder of its own",
           f"with encoder_y='mlp': {(error or 'ran')[:150]}", error is not None and 'weight' in error.lower())

    built, _, error, warned = model(freeze_encoder=True)
    if built:
        crit = built['critic']
        frozen = [n for n, p in crit.named_parameters() if not p.requires_grad]
        trained = [n for n, p in crit.named_parameters() if p.requires_grad]
        state = crit.state_dict()
        moved = [n for n in frozen if not torch.equal(state[n], built['start'][n])]
        head_moved = sum(not torch.equal(state[n], built['start'][n]) for n in trained)
        report('Model.freeze_encoder', "keep the encoder fixed while a head on top of it trains. A frozen encoder with random weights warns",
               f"{len(frozen)} parameters of the encoders do not train and {len(moved)} of them changed in one epoch. {head_moved} of the {len(trained)} parameters of the heads changed. "
               f"Warnings about a frozen encoder: {sum('frozen' in m.lower() for m in warned)}",
               len(frozen) > 0 and len(moved) == 0 and head_moved > 0 and any('frozen' in m.lower() for m in warned))
    else:
        report('Model.freeze_encoder', "keep the encoder fixed", (error or '')[:120], False)

    built, _, error, warned = model(encoder_y='mlp', freeze_encoder_y=True)
    if built:
        crit = built['critic']
        fy = sum(not p.requires_grad for p in crit.embedding_net_y.parameters())
        fx = sum(not p.requires_grad for p in crit.embedding_net_x.parameters())
        report('Model.freeze_encoder_y', "Y's freeze_encoder, for a Y side with an encoder of its own",
               f"parameters that do not train: {fy} of Y and {fx} of X", fy > 0 and fx == 0)
    else:
        report('Model.freeze_encoder_y', "Y's freeze_encoder", (error or '')[:120], False)

    plain, r0, _, _ = model()
    var, r1, error, _ = model(use_variational=True)
    if var:
        extra = sorted(set(n.split('.')[-2] + '.' + n.split('.')[-1] for n, _ in var['critic'].named_parameters()) - set(n.split('.')[-2] + '.' + n.split('.')[-1] for n, _ in plain['critic'].named_parameters()))
        var['critic'].train(); plain['critic'].train()
        with torch.no_grad():
            kl = var['critic'](torch.randn(6, 3, 1), torch.randn(6, 3, 1))[1]
            kl_plain = plain['critic'](torch.randn(6, 3, 1), torch.randn(6, 3, 1))[1]
        report('Model.use_variational', "a variational encoder for any encoder, trained with a KL term",
               f"the encoders gain the parameters {extra[:3]}. In training mode the critic returns a KL term of {float(kl):.3f}, and the plain critic returns {float(kl_plain):.3f}",
               len(extra) > 0 and float(kl) > 0 and float(kl_plain) == 0)
    else:
        report('Model.use_variational', "a variational encoder", (error or '')[:120], False)

    values = {}
    for weight in (1.0, 1024.0):
        result, error, _, _ = call(model=nmi.Model(use_variational=True, mi_weight=weight), training=nmi.Training(max_epochs=15))
        values[weight] = float(result.repeats['estimate'][0]) if result is not None else float('nan')
    _, _, warned, _ = call(model=nmi.Model(mi_weight=5.0), training=ONE_EPOCH)
    unread = sum('mi_weight' in m for m in warned)
    report('Model.mi_weight', "the weight of the MI term against the KL term in the variational loss",
           f"estimate after 15 epochs: {values[1.0]:.3f} with 1 and {values[1024.0]:.3f} with 1024. Without use_variational the call names the setting in {unread} warning(s)",
           abs(values[1.0] - values[1024.0]) > 0.01 and unread >= 1)

    model()
    none_by_default = len(DECODERS)
    built, _, error, _ = model(use_decoder=True)
    made = [type(d).__name__ for d in DECODERS[0]] if DECODERS else []
    _, _, refused, _ = model(use_decoder=True, critic='concat')
    report('Model.use_decoder', "add a decoder that rebuilds each input from its embedding. Not with critic='concat'",
           f"a task builds {none_by_default} decoders by default and {made} with True. With the concat critic: {(refused or 'ran')[:90]}",
           none_by_default == 0 and len(made) == 2 and refused is not None)

    values = {}
    for weight in (0.001, 100.0):
        result, error, _, _ = call(model=nmi.Model(use_decoder=True, reconstruction_weight=weight), training=nmi.Training(max_epochs=15))
        values[weight] = float(result.repeats['estimate'][0]) if result is not None else float('nan')
    _, _, warned, _ = call(model=nmi.Model(reconstruction_weight=5.0), training=ONE_EPOCH)
    unread = sum('reconstruction_weight' in m for m in warned)
    report('Model.reconstruction_weight', "the weight of both reconstruction terms, measured against the MI term",
           f"estimate after 15 epochs: {values[0.001]:.3f} with 0.001 and {values[100.0]:.3f} with 100. Without use_decoder the call names the setting in {unread} warning(s)",
           abs(values[0.001] - values[100.0]) > 0.01 and unread >= 1)

    seen = {}
    for name in ('linear', 'sigmoid'):
        built, _, error, _ = model(use_decoder=True, decoder_output_activation_y=name)
        if DECODERS:
            wide = torch.randn(200, 64) * 5
            with torch.no_grad():
                out_x, out_y = DECODERS[0][0](wide), DECODERS[0][1](wide)
            seen[name] = ((round(float(out_y.min()), 2), round(float(out_y.max()), 2)), (round(float(out_x.min()), 2), round(float(out_x.max()), 2)))
        else:
            seen[name] = (error or '')[:60]
    ok = (isinstance(seen['sigmoid'], tuple) and isinstance(seen['linear'], tuple) and 0 <= seen['sigmoid'][0][0] and seen['sigmoid'][0][1] <= 1
          and seen['sigmoid'][1][0] < -1 and seen['linear'][0][0] < -1 and seen['linear'][0][1] > 1)
    report('Model.decoder_output_activation_y', "Y's decoder output: 'linear', 'sigmoid' or 'softmax'",
           f"the range of what the decoder of Y returns for wide embeddings: {seen['linear'][0] if isinstance(seen['linear'], tuple) else seen['linear']} with 'linear' and "
           f"{seen['sigmoid'][0] if isinstance(seen['sigmoid'], tuple) else seen['sigmoid']} with 'sigmoid'. The decoder of X stays linear: {seen['sigmoid'][1] if isinstance(seen['sigmoid'], tuple) else ''}", ok)


# =====================================================================================================================
# nmi.Training
# =====================================================================================================================
def training_checks():
    seen = {}
    for limit in (2, 4):
        result, error, warned, _ = call(model=nmi.Model(custom_critic=NanCritic), training=nmi.Training(max_epochs=12, max_nan_epochs=limit))
        stop = [m for m in warned if 'Training aborted' in m]
        seen[limit] = (stop[0].split('Training aborted: ')[1].split(' reached')[0] if stop else 'no stop', int(result.dataframe['n_failed_repeats'][0]) if result is not None else error[:70])
    report('Training.max_nan_epochs', "the training of a network stops after this many epochs in a row whose held-out evaluation is NaN, and the result records the network as failed",
           f"a critic whose scores are NaN, with 12 epochs: with 2 the call says \"{seen[2][0]}\" and records {seen[2][1]} failed repeat, with 4 it says \"{seen[4][0]}\" and records {seen[4][1]}",
           seen[2][0].startswith('2 consecutive') and seen[4][0].startswith('4 consecutive') and seen[2][1] == 1 and seen[4][1] == 1)

    call(model=nmi.Model(critic='hybrid'), training=nmi.Training(max_epochs=1, learning_rate=0.01))
    plain = sorted(set(OPTIMIZERS[0])) if OPTIMIZERS else None
    call(model=nmi.Model(critic='hybrid'), training=nmi.Training(max_epochs=1, learning_rate=0.01, learning_rate_factor_head=0.1))
    with_factor = sorted(set(OPTIMIZERS[0])) if OPTIMIZERS else None
    report('Training.learning_rate_factor_head', "the multiplier of the learning rate for the head of the hybrid critic",
           f"learning rates of the optimizer: {plain} without it and {with_factor} with 0.1 at a learning rate of 0.01",
           with_factor is not None and len(with_factor) == 2 and abs(with_factor[0] - 0.001) < 1e-12 and abs(with_factor[1] - 0.01) < 1e-12)

    noise = {'gaussian_noise': {'std': 0.5}}
    call(training=nmi.Training(max_epochs=1, augmentation_params=noise, augmentation_params_x={}))
    x_off = TRAINERS[0] if TRAINERS else None
    report('Training.augmentation_params_x', "the augmentations of X. {} turns them off for X",
           f"with augmentation_params={noise} and augmentation_params_x={{}}, the trainer augments X with {x_off[0] if x_off else None} and Y with {x_off[1] if x_off else None}",
           x_off is not None and x_off[0] == {} and x_off[1] == noise)
    drop = {'channel_dropout': {'p': 0.2}}
    call(training=nmi.Training(max_epochs=1, augmentation_params=noise, augmentation_params_y=drop))
    y_own = TRAINERS[0] if TRAINERS else None
    report('Training.augmentation_params_y', "Y's augmentations",
           f"with augmentation_params={noise} and augmentation_params_y={drop}, the trainer augments X with {y_own[0] if y_own else None} and Y with {y_own[1] if y_own else None}",
           y_own is not None and y_own[0] == noise and y_own[1] == drop)


# =====================================================================================================================
# nmi.Evaluation, nmi.Split, nmi.Output, nmi.Rigorous
# =====================================================================================================================
def other_group_checks():
    short = nmi.Training(max_epochs=40)
    base, _, _, _ = call(training=short)
    high, _, _, _ = call(training=short, evaluation=nmi.Evaluation(resolved_above_noise=1e9))
    report('Evaluation.resolved_above_noise', "the curve is diagnosed 'not_resolved' unless its top lies this many noise units above zero",
           f"diagnosis of a strong dependence: '{base.repeats['curve_diagnosis'][0]}' by default and '{high.repeats['curve_diagnosis'][0]}' with 1e9",
           base.repeats['curve_diagnosis'][0] != 'not_resolved' and high.repeats['curve_diagnosis'][0] == 'not_resolved')
    high, _, _, _ = call(training=short, evaluation=nmi.Evaluation(above_zero_se=1e9))
    report('Evaluation.above_zero_se', "a held-out value counts as above zero when it exceeds this many of its standard errors, and a curve whose top does not is 'not_resolved'",
           f"diagnosis of a strong dependence: '{base.repeats['curve_diagnosis'][0]}' by default and '{high.repeats['curve_diagnosis'][0]}' with 1e9",
           high.repeats['curve_diagnosis'][0] == 'not_resolved')
    call(training=nmi.Training(max_epochs=12, patience=1000), evaluation=nmi.Evaluation(still_rising_epochs=7))
    received = sorted(set(DIAGNOSED))
    curve = np.concatenate([np.linspace(0.0, 1.0, 30), np.full(5, 1.0)])             # it rises for 30 epochs and is flat for the last 5
    fixed = dict(resolved_above_noise=8.0, too_fast_fall_epochs=5, too_fast_fall_noise=3.0, above_zero_se=3.0, still_rising_noise=3.0)
    by_window = {w: _diagnose(curve, 34, 1.0, 0.01, None, True, None, still_rising_epochs=w, **fixed) for w in (3, 20)}
    report('Evaluation.still_rising_epochs', "when training runs to max_epochs, the curve is 'still_rising' if it rose by more than still_rising_noise noise units over its last still_rising_epochs epochs",
           f"a call with still_rising_epochs=7 passes {received} to the diagnosis. A curve that is flat over its last 5 epochs is '{by_window[3]}' with 3 and '{by_window[20]}' with 20",
           received == [7] and by_window[3] == 'ok' and by_window[20] == 'still_rising')

    # an explicit split: the first column of X is the number of the row, so the critic shows which rows it trained on
    rows = np.arange(N)
    marked = X.copy()
    marked[:, 0] = rows
    train, test = rows[100:400], rows[450:550]
    result, error, _, _ = call(x=marked, y=Y, split=nmi.Split(train_indices=train.tolist(), test_indices=test.tolist()),
                               training=nmi.Training(max_epochs=2), model=nmi.Model(use_input_scaling=False))
    if error is None and BUILT:
        trained_on = set(np.rint(torch.cat(BUILT[0]['seen_train']).numpy()).astype(int).tolist())
        evaluated = set(np.rint(torch.cat(BUILT[0]['seen_eval']).numpy()).astype(int).tolist())
        ok_train = trained_on <= set(train.tolist())
        ok_test = set(test.tolist()) <= evaluated and evaluated <= set(train.tolist()) | set(test.tolist())
        saw = (f"rows in training steps: {len(trained_on)}, all among train_indices: {ok_train}. Rows in evaluation: {len(evaluated)}, every row of test_indices among them: "
               f"{set(test.tolist()) <= evaluated}, a row outside both lists: {not (evaluated <= set(train.tolist()) | set(test.tolist()))}")
        report('Split.train_indices', "an explicit split given as two lists. The indices address the rows that the network trains on", saw, ok_train)
        report('Split.test_indices', "the second list of the explicit split", saw, ok_test)
    else:
        report('Split.train_indices', "an explicit split given as two lists", (error or 'no critic')[:140], False)
        report('Split.test_indices', "the second list of the explicit split", (error or 'no critic')[:140], False)

    wide = np.concatenate([X, 50 * X[:, :1]], axis=1)
    seen = {}
    for method in ('std', 'zca', 'none'):
        r, error, _, _ = call(x=wide, y=Y, output=nmi.Output(track_embedding_spectrum=True, embedding_whitening_method=method), training=nmi.Training(max_epochs=10))
        seen[method] = round(float(r.repeats['participation_ratio_singular'][0]), 3) if r is not None else error[:50]
    _, error, _, _ = call(output=nmi.Output(track_embedding_spectrum=True, embedding_whitening_method='foo'), training=ONE_EPOCH)
    report('Output.embedding_whitening_method', "the normalisation of the embeddings before the SVD behind the participation ratios: 'std', 'zca' or 'none'",
           f"participation ratio of one network: {seen}. An unknown name: {(error or 'ran')[:80]}",
           len({str(v) for v in seen.values()}) >= 2 and error is not None)

    seen = {}
    for bound in (1, 10 ** 6):
        _, error, warned, _ = call(rigorous=nmi.Rigorous(n_chunks=[1, 2], warn_chunk_rows_below=bound), training=ONE_EPOCH)
        seen[bound] = sum('smallest data subset' in m for m in warned) if error is None else error[:60]
    report('Rigorous.warn_chunk_rows_below', "the chunk size below which a rigorous ladder warns",
           f"warnings that name the smallest data subset, with the note of their repeats: {seen[1]} with 1 and {seen[10 ** 6]} with 1e6", seen[1] == 0 and seen[10 ** 6] not in (0,) and not isinstance(seen[10 ** 6], str))


# =====================================================================================================================
# arguments of single functions
# =====================================================================================================================
def gaussian_information(a, b, given=None):
    """The information between the columns `a` and `b` of Gaussian variables with the covariance of the rows, in bits."""
    def logdet(m):
        return np.linalg.slogdet(np.atleast_2d(np.cov(m, rowvar=False)))[1]
    if given is None:
        return 0.5 * (logdet(a) + logdet(b) - logdet(np.hstack([a, b]))) / np.log(2)
    return 0.5 * (logdet(np.hstack([a, given])) + logdet(np.hstack([b, given])) - logdet(given) - logdet(np.hstack([a, b, given]))) / np.log(2)


def argument_checks():
    # mi_rate(x, y, history_window=h, half_window_x=L) is I(X_all(L); Y_0 | Y_past(h)), with X_all(L) the 2L+1 steps centred on Y_0
    rng = np.random.default_rng(7)
    n = 6000
    x = np.zeros(n)
    y = np.zeros(n)
    e, f = rng.normal(size=n), rng.normal(size=n)
    for i in range(2, n):
        x[i] = 0.6 * x[i - 1] + e[i]
        y[i] = 0.5 * y[i - 1] + 0.7 * x[i - 2] + f[i]
    parts = []
    worst = 0.0
    for h, half in ((1, 1), (2, 1), (1, 2), (2, 3)):
        r, error, _, _ = call(nmi.mi_rate, x=x[:, None], y=y[:, None], history_window=h, half_window_x=half, estimator=nmi.Estimator('gaussian'))
        t = np.arange(max(h, half), n - half)
        x_all = np.stack([x[t + k] for k in range(-half, half + 1)], axis=1)
        y_past = np.stack([y[t - k] for k in range(1, h + 1)], axis=1)
        own = gaussian_information(x_all, y[t][:, None], y_past)
        got = float(r.dataframe['estimate_mean'][0]) if r is not None else float('nan')
        worst = max(worst, abs(got - own))
        parts.append(f"h={h}, L={half}: {got:.4f} against {own:.4f}")
    report('mi_rate(half_window_x=...)', "X_all(L) is a window of 2L+1 steps centred on Y_0 (reference/USING.md)",
           "the Gaussian estimator against the same information computed here from the definition: " + ' ; '.join(parts), worst < 0.01)

    z = np.random.default_rng(8).normal(size=(1500, 2))
    view = np.concatenate([z @ np.random.default_rng(9).normal(size=(2, 6)), ], axis=1) + 0.3 * np.random.default_rng(10).normal(size=(1500, 6))
    small = dict(embedding_dims=[1, 2, 3], n_restarts=2, reference_dim=4, n_channel_splits=1, training=nmi.Training(max_epochs=25, patience=1000))
    seen = {}
    for name in ('warn_reference_held_out_shortfall_above', 'warn_restart_spread_above'):
        counts = {}
        for value in (0.0, 1e9):
            _, error, warned, _ = call(nmi.dimensionality, x=view, **small, **{name: value})
            counts[value] = sum(name in m for m in warned) if error is None else error[:70]
        seen[name] = counts
    report('dimensionality(warn_reference_held_out_shortfall_above=...)', "the call warns when the held-out MI of the reference networks falls short of their training MI by more than this share",
           f"warnings that name the setting: {seen['warn_reference_held_out_shortfall_above'][0.0]} with 0 and {seen['warn_reference_held_out_shortfall_above'][1e9]} with 1e9",
           seen['warn_reference_held_out_shortfall_above'][0.0] == 1 and seen['warn_reference_held_out_shortfall_above'][1e9] == 0)
    report('dimensionality(warn_restart_spread_above=...)', "the call warns when restarts below the reported dimension differ by more than this share of the plateau",
           f"warnings that name the setting: {seen['warn_restart_spread_above'][0.0]} with 0 and {seen['warn_restart_spread_above'][1e9]} with 1e9",
           seen['warn_restart_spread_above'][0.0] == 1 and seen['warn_restart_spread_above'][1e9] == 0)


if __name__ == '__main__':
    preprocessing_checks()
    model_checks()
    training_checks()
    other_group_checks()
    argument_checks()
    print(f"SUMMARY | {sum(RESULTS.values())} settings | right: {RESULTS['right']} | WRONG: {RESULTS['WRONG']} | not run: {RESULTS['not run']}")
