# tests/test_flow.py
"""The flow check as a test file.

The checks run through the public calls of `neural_mi` and cover three things.
Two routes to one quantity give one number for the same seed (group A). Each named
function and each mode that estimates a quantity gives its known answer with KSG,
within the bias of KSG at this sample size (group B). The quantities that must be
zero are close to zero (group C). Two more tests come from the follow-up of the
check: the raw terms of the two routes of transfer entropy agree term by term, and
the sign of the lag follows the documented rule.

The check also had a group of calls that only have to run. It is left out here.

Checks of group A that the suite already holds are not repeated here.
- "same seed twice" is `test_reproducibility.py::TestEstimateModeReproducibility::
  test_same_seed_reproduces_across_separate_calls`.
- "n_workers 1 vs 2" is `test_reproducibility.py::TestReproducibilityUnderParallelism::
  test_repeats_match_between_serial_and_parallel`. It compares to a relative 1e-3.
"""
import math
import os

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi import Conditional, Interaction, Lag, Model, Output, Processing, Training
from neural_mi.analysis.quantity import te_spec
from neural_mi.generators import generate_lagged_pair, generate_shared_latent_gaussian

LN2 = math.log(2)

FAST = dict(training=Training(n_epochs=3, batch_size=64), model=Model(embedding_dim=4, hidden_dim=16),
            seed=0, verbose=False, show_progress=False, device='cpu')
KSG = dict(estimator=nmi.Estimator(name='ksg'), seed=0, verbose=False, show_progress=False)


def WIN(n):
    return Processing(x='continuous', x_params={'window_size': n})


def val(r, col='mi_mean', where=None):
    df = r.dataframe
    if where:
        for k, v in where.items():
            df = df[df[k] == v]
    for c in (col, 'mi_mean', 'mi'):
        if c in df.columns:
            return float(df[c].iloc[0])
    raise KeyError(f"no value column among {list(r.dataframe.columns)}")


def same(a, b):
    assert a == pytest.approx(b, abs=1e-9), f"{a!r} != {b!r}"


def near(est, exact, rel=0.25, floor=0.05):
    assert abs(est - exact) <= max(floor, rel * abs(exact)), f"estimate={est:.4f} exact={exact:.4f} bits"


def past(name, K=2):
    return [(name, s) for s in range(-K, 0)]


@pytest.fixture(scope='module')
def gauss():
    data, oracle = generate_shared_latent_gaussian(T=3000, dims={'x': 1, 'y': 1, 'w': 1}, seed=1)
    x, y, w = (np.asarray(data[k], dtype=np.float32) for k in ('x', 'y', 'w'))
    return x, y, w, oracle


@pytest.fixture(scope='module')
def exact(gauss):
    oracle = gauss[3]
    ex_raw = oracle.exact([('x', 0)], [('y', 0)])
    r_xy = np.corrcoef(gauss[0][:, 0], gauss[1][:, 0])[0, 1]
    gauss_nats = -0.5 * math.log(1 - r_xy ** 2)
    in_nats = abs(ex_raw - gauss_nats) < abs(ex_raw - gauss_nats / LN2)

    def fn(A, B, C=()):
        v = oracle.exact(A, B, C)
        return v / LN2 if in_nats else v
    return fn


@pytest.fixture(scope='module')
def short(gauss):
    x, y, w, _ = gauss
    return x[:800], y[:800], w[:800]


@pytest.fixture(scope='module')
def independent():
    rng = np.random.default_rng(0)
    return tuple(rng.normal(size=(3000, 1)).astype(np.float32) for _ in range(3))


@pytest.fixture(scope='module')
def estimate(short):
    return nmi.run(short[0], short[1], **FAST)


@pytest.fixture(scope='module')
def window4(short):
    return val(nmi.run(short[0], short[1], processing=WIN(4), **FAST))


@pytest.fixture(scope='module')
def te_result(short):
    return nmi.transfer_entropy(source=short[0], target=short[1], history_window=2, **FAST)


# ------------------------------------------------------------------ A: two routes give one number

def test_estimate_equals_sweep_with_one_repeat(short, estimate):
    r = nmi.run(short[0], short[1], sweep_grid={'run_id': [0]}, **FAST)
    same(val(estimate), val(r))


def test_rows_given_equal_windows_of_one_sample(short, estimate):
    same(val(estimate), val(nmi.run(short[0], short[1], processing=WIN(1), **FAST)))


def test_block_mi_equals_run_with_a_windowed_processing(short, window4):
    same(val(nmi.block_mi(short[0], short[1], window_size=4, **FAST)), window4)


def test_lag_at_zero_equals_estimate_with_windows_of_four(short, window4):
    r = nmi.run(short[0], short[1], mode='lag', lag=Lag(lag_range=[0]), processing=WIN(4), **FAST)
    same(val(r), window4)


def test_grid_over_window_size_equals_separate_calls(short, window4):
    xs, ys, _ = short
    g = nmi.run(xs, ys, sweep_grid={'window_size': [2, 4]}, processing=WIN(2), **FAST)
    same(val(g, where={'window_size': 2}), val(nmi.run(xs, ys, processing=WIN(2), **FAST)))
    same(val(g, where={'window_size': 4}), window4)


def test_pairwise_for_one_pair_equals_estimate(short, estimate):
    r = nmi.run(np.hstack([short[0], short[1]]), mode='pairwise', **FAST)
    same(val(r), val(estimate))


def test_bits_equal_nats_over_ln2(short, estimate):
    n = val(nmi.run(short[0], short[1], output=Output(units='nats'), **FAST))
    same(val(estimate), n / LN2)


def test_transfer_entropy_equals_offset_quantity_with_te_spec(short, te_result):
    xs, ys, _ = short
    b = nmi.offset_quantity({'x': xs, 'y': ys}, te_spec(2), **FAST)
    same(val(te_result), val(b))


def test_conditional_transfer_entropy_equals_offset_quantity(short):
    xs, ys, ws = short
    a = nmi.conditional_transfer_entropy(source=xs, target=ys, given=ws, history_window=2, **FAST)
    b = nmi.offset_quantity({'x': xs, 'y': ys, 'w': ws}, te_spec(2, conditioned_on_w=True), **FAST)
    same(val(a), val(b))


def test_bidirectional_forward_value_equals_one_direction(short, te_result):
    r = nmi.transfer_entropy(source=short[0], target=short[1], history_window=2, bidirectional=True, **FAST)
    same(val(r), val(te_result))


def test_mode_conditional_equals_offset_quantity_at_offset_zero(short):
    xs, ys, ws = short
    a = nmi.run(xs, ys, mode='conditional', conditional=Conditional(w_data=ws), **FAST)
    b = nmi.offset_quantity({'x': xs, 'y': ys, 'w': ws},
                            {'A': [('x', 0)], 'B': [('y', 0)], 'C': [('w', 0)]}, **FAST)
    same(val(a), val(b))


def test_interaction_information_equals_mode_interaction(short):
    xs, ys, ws = short
    a = nmi.interaction_information(xs, ys, ws, **FAST)
    b = nmi.run(xs, ys, mode='interaction', interaction=Interaction(w_data=ws), **FAST)
    same(val(a), val(b))


def test_named_function_with_a_list_equals_separate_calls(short):
    xs = short[0]
    g = nmi.active_information_storage(xs, k=[1, 2], **FAST)
    same(val(g, where={'k': 1}), val(nmi.active_information_storage(xs, k=1, **FAST)))
    same(val(g, where={'k': 2}), val(nmi.active_information_storage(xs, k=2, **FAST)))


def test_save_and_load_keep_the_dataframe(short, tmp_path):
    r = nmi.run(short[0], short[1], sweep_grid={'run_id': [0]}, **FAST)
    path = r.save(os.path.join(str(tmp_path), 'r'))
    back = nmi.Results.load(path)
    assert back.dataframe.equals(r.dataframe)


def test_transfer_entropy_terms_equal_offset_quantity_terms(short):
    """The raw terms agree one by one, not only their difference."""
    xs, ys, _ = short
    a = nmi.transfer_entropy(source=xs, target=ys, history_window=2, **FAST).runs.iloc[0]
    b = nmi.offset_quantity({'x': xs, 'y': ys}, te_spec(2), **FAST).runs.iloc[0]
    same(float(a['i_xypast_yfuture']), float(b['mi_xw_y']))
    same(float(a['i_ypast_yfuture']), float(b['mi_w_y']))
    same(float(a['i_xypast_yfuture']) - float(a['i_ypast_yfuture']),
         float(b['mi_xw_y']) - float(b['mi_w_y']))


def test_lag_sign_when_y_follows_x_by_three_rows():
    out = generate_lagged_pair(n_samples=4000, lag=3, dim=1)
    xl, yl = (np.asarray(a, dtype=np.float32) for a in out[:2])
    lags = list(range(-5, 6))
    r = nmi.run(xl, yl, mode='lag', lag=Lag(lag_range=lags), **KSG)
    got = {int(l): float(v) for l, v in zip(r.dataframe['lag'], r.dataframe['mi_mean'])}
    assert max(got, key=got.get) == 3


# ------------------------------------------------------------------ B: known answers with KSG

def test_run_xy(gauss, exact):
    x, y, _, _ = gauss
    near(val(nmi.run(x, y, **KSG)), exact([('x', 0)], [('y', 0)]))


def test_instantaneous_mi(gauss, exact):
    x, y, _, _ = gauss
    near(val(nmi.instantaneous_mi(x, y, **KSG)), exact([('x', 0)], [('y', 0)]))


def test_active_information_storage(gauss, exact):
    near(val(nmi.active_information_storage(gauss[0], k=2, **KSG)), exact(past('x'), [('x', 0)]))


def test_predictive_information(gauss, exact):
    near(val(nmi.predictive_information(gauss[0], k=2, **KSG)),
         exact(past('x'), [('x', 0), ('x', 1)]))


def test_cross_predictive_information(gauss, exact):
    x, y, _, _ = gauss
    near(val(nmi.cross_predictive_information(source=x, target=y, k=2, **KSG)),
         exact(past('x'), [('y', 0), ('y', 1)]))


def test_block_mi(gauss, exact):
    x, y, _, _ = gauss
    near(val(nmi.block_mi(x, y, window_size=2, **KSG)),
         exact([('x', 0), ('x', 1)], [('y', 0), ('y', 1)]))


def test_transfer_entropy_x_to_y(gauss, exact):
    x, y, _, _ = gauss
    near(val(nmi.transfer_entropy(source=x, target=y, history_window=2, **KSG)),
         exact(past('x'), [('y', 0)], past('y')))


def test_transfer_entropy_prediction_horizon_equals_offset_quantity(short):
    xs, ys, _ = short
    a = nmi.transfer_entropy(source=xs, target=ys, history_window=2, prediction_horizon=2, **FAST)
    b = nmi.offset_quantity({'x': xs, 'y': ys}, te_spec(2, 2), **FAST)
    same(val(a), val(b))
    assert a.params['prediction_horizon'] == 2


def test_transfer_entropy_prediction_horizon_value(gauss, exact):
    x, y, _, _ = gauss
    near(val(nmi.transfer_entropy(source=x, target=y, history_window=2, prediction_horizon=2, **KSG)),
         exact(past('x'), [('y', 0), ('y', 1)], past('y')))


def test_transfer_entropy_default_prediction_horizon_is_one(short):
    xs, ys, _ = short
    same(val(nmi.transfer_entropy(source=xs, target=ys, history_window=2, **FAST)),
         val(nmi.transfer_entropy(source=xs, target=ys, history_window=2, prediction_horizon=1, **FAST)))


def test_prediction_horizon_is_one_whole_number(short):
    xs, ys, ws = short
    for bad in ([1, 2], 0, 1.5):
        with pytest.raises(ValueError, match='prediction_horizon'):
            nmi.transfer_entropy(source=xs, target=ys, history_window=2, prediction_horizon=bad, **FAST)
        with pytest.raises(ValueError, match='prediction_horizon'):
            nmi.conditional_transfer_entropy(source=xs, target=ys, given=ws, history_window=2,
                                             prediction_horizon=bad, **FAST)


def test_transfer_entropy_takes_every_argument_by_name():
    """The value depends on the order of the two signals, so the call names them, and every other argument too."""
    import inspect
    for function, leading in ((nmi.transfer_entropy, ['source', 'target', 'history_window']),
                              (nmi.conditional_transfer_entropy, ['source', 'target', 'given', 'history_window'])):
        parameters = inspect.signature(function).parameters
        assert list(parameters)[:len(leading)] == leading
        assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters.values())


def test_transfer_entropy_y_to_x(gauss, exact):
    x, y, _, _ = gauss
    near(val(nmi.transfer_entropy(source=y, target=x, history_window=2, **KSG)),
         exact(past('y'), [('x', 0)], past('x')))


def test_transfer_entropy_bidirectional_reverse_column(gauss, exact):
    x, y, _, _ = gauss
    r = nmi.transfer_entropy(source=x, target=y, history_window=2, bidirectional=True, **KSG)
    col = next((c for c in ('te_yx_mean', 'te_yx') if c in r.dataframe.columns), None)
    assert col is not None, list(r.dataframe.columns)
    near(float(r.dataframe[col].iloc[0]), exact(past('y'), [('x', 0)], past('x')))


def test_conditional_transfer_entropy(gauss, exact):
    x, y, w, _ = gauss
    near(val(nmi.conditional_transfer_entropy(source=x, target=y, given=w, history_window=2, **KSG)),
         exact(past('x'), [('y', 0)], past('y') + past('w')))


def test_instantaneous_exchange(gauss, exact):
    x, y, _, _ = gauss
    near(val(nmi.instantaneous_exchange(x, y, k=2, **KSG)),
         exact([('x', 0)], [('y', 0)], past('x') + past('y')))


def test_directed_information_rate(gauss, exact):
    x, y, _, _ = gauss
    near(val(nmi.directed_information_rate(source=x, target=y, k=2, **KSG)),
         exact([('x', s) for s in range(-2, 1)], [('y', 0)], past('y')))


def test_mi_rate(gauss, exact):
    x, y, _, _ = gauss
    near(val(nmi.mi_rate(x, y, h=2, half_width=1, **KSG)),
         exact([('x', s) for s in (-1, 0, 1)], [('y', 0)], past('y')))


def test_mode_conditional(gauss, exact):
    x, y, w, _ = gauss
    r = nmi.run(x, y, mode='conditional', conditional=Conditional(w_data=w), **KSG)
    near(val(r), exact([('x', 0)], [('y', 0)], [('w', 0)]))


def test_mode_interaction(gauss, exact):
    x, y, w, _ = gauss
    r = nmi.run(x, y, mode='interaction', interaction=Interaction(w_data=w), **KSG)
    ex = exact([('x', 0), ('w', 0)], [('y', 0)]) - exact([('x', 0)], [('y', 0)]) - exact([('w', 0)], [('y', 0)])
    near(val(r), ex)


def test_mode_lag_follows_the_exact_curve(gauss, exact):
    x, y, _, _ = gauss
    r = nmi.run(x, y, mode='lag', lag=Lag(lag_range=[-2, -1, 0, 1, 2]), **KSG)
    got = {int(l): float(v) for l, v in zip(r.dataframe['lag'], r.dataframe['mi_mean'])}
    # The pair is symmetric in time, so either convention of the sign fits the exact curve.
    conv = {'y later by lag': {l: exact([('x', 0)], [('y', l)]) for l in got},
            'x later by lag': {l: exact([('x', l)], [('y', 0)]) for l in got}}
    fits = [name for name, e in conv.items()
            if all(abs(got[l] - e[l]) <= max(0.05, 0.25 * abs(e[l])) for l in got)]
    assert fits, f"got {got}"


def test_mode_pairwise_map(gauss, exact):
    x, y, w, _ = gauss
    r = nmi.run(np.hstack([x, y, w]), mode='pairwise', **KSG)
    names = ['x', 'y', 'w']
    for _, row in r.dataframe.iterrows():
        i, j = int(row['ch_x']), int(row['ch_y'])
        near(float(row['mi_mean']), exact([(names[i], 0)], [(names[j], 0)]))


# ------------------------------------------------------------------ C: nulls

def test_independent_signals_give_about_zero(independent):
    xi, yi, _ = independent
    assert abs(val(nmi.run(xi, yi, **KSG))) < 0.03


def test_transfer_entropy_between_independent_series_is_about_zero(independent):
    xi, yi, _ = independent
    assert abs(val(nmi.transfer_entropy(source=xi, target=yi, history_window=2, **KSG))) < 0.03


def test_conditioning_on_an_independent_signal_changes_nothing(gauss, independent):
    x, y, _, _ = gauss
    a = val(nmi.run(x, y, **KSG))
    b = val(nmi.run(x, y, mode='conditional', conditional=Conditional(w_data=independent[2]), **KSG))
    assert abs(a - b) < 0.05


def test_interaction_with_an_independent_signal_is_about_zero(gauss, independent):
    x, y, _, _ = gauss
    r = nmi.run(x, y, mode='interaction', interaction=Interaction(w_data=independent[2]), **KSG)
    assert abs(val(r)) < 0.05


def test_plot_of_a_ksg_estimate_is_one_bar(short):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r = nmi.run(short[0], short[1], **KSG)
    ax = r.plot(show=False)
    assert len(ax.patches) == 1
    assert ax.patches[0].get_height() == pytest.approx(r.mi_estimate)
    plt.close('all')
