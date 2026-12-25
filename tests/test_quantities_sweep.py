"""Model-hyperparameter sweeps through the quantities API."""
import numpy as np
import pytest

import neural_mi as nmi
from neural_mi import quantities as q
from neural_mi.results import Results


def _ar1(T=4000, n_ch=3, phi=0.8, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((T + 100, n_ch))
    for t in range(1, T + 100):
        x[t] = phi * x[t - 1] + rng.normal(0, 1, n_ch)
    return x[100:].astype('float32')


_FAST = dict(training=nmi.Training(max_epochs=6, patience=3, batch_size=128),
             model=nmi.Model(encoder='mlp', embedding_dim=8, hidden_dim=32),
             n_workers=1, show_progress=False)


class TestQuantitySweep:
    def test_sweep_grid_aggregates_over_a_group_variable(self):
        x = _ar1()
        r = q.active_information_storage(
            x, history_window=2, n_repeats=2, sweep_grid={'hidden_dim': [16, 32]},
            **{k: v for k, v in _FAST.items() if k != 'model'},
            model=nmi.Model(encoder='mlp', embedding_dim=8))
        assert isinstance(r, Results)
        df = r.dataframe
        assert 'estimate_mean' in df.columns and 'estimate_std' in df.columns
        assert sorted(df['hidden_dim']) == [16, 32]

    def test_without_a_grid_it_is_still_a_single_estimate(self):
        x = _ar1()
        r = q.active_information_storage(x, history_window=2, **_FAST)
        assert isinstance(r, Results)
        assert np.isfinite(r.estimate)

    def test_parameter_sweep_over_k_is_unchanged(self):
        x = _ar1()
        r = q.active_information_storage(x, history_window=[1, 2], **_FAST)
        assert isinstance(r, nmi.Results)
        assert sorted(r.dataframe['history_window']) == [1, 2]

    @pytest.mark.parametrize('fn,kwargs', [
        (q.predictive_information, dict(history_window=2)),
        (q.cross_predictive_information, dict(history_window=2)),
    ])
    def test_other_single_mi_quantities_accept_a_grid(self, fn, kwargs):
        x = _ar1()
        # cross_predictive_information depends on the order of its two signals, so the call names them.
        signals = {'x': x} if fn is q.predictive_information else {'source': x, 'target': _ar1(seed=1)}
        r = fn(**signals, **kwargs,
               n_repeats=1, sweep_grid={'hidden_dim': [16, 32]},
               **{k: v for k, v in _FAST.items() if k != 'model'},
               model=nmi.Model(encoder='mlp', embedding_dim=8))
        assert isinstance(r, Results)
        assert 'estimate_mean' in r.dataframe.columns


class TestMiRateSweepsEitherWindow:
    """`mi_rate` carries two windows and both change the answer.

    A curve that has flattened along one of them proves nothing on its own: too
    narrow a window on X reads low, and too little conditioning history reads
    high or low. Sweeping either one has to be possible for that check to be
    doable at all.
    """

    @staticmethod
    def _cfg():
        from neural_mi import Model, Training
        return dict(model=Model(embedding_dim=4,
                                hidden_dim=16, n_layers=1),
                    training=Training(max_epochs=1), n_workers=1, show_progress=False)

    @staticmethod
    def _pair():
        rng = np.random.default_rng(0)
        latent = rng.standard_normal((400, 2))
        mk = lambda: (latent @ rng.standard_normal((2, 2))
                      + 0.4 * rng.standard_normal((400, 2))).astype(np.float32)
        return mk(), mk()

    def test_sweeping_the_history_records_the_fixed_half_width(self):
        x, y = self._pair()
        r = q.mi_rate(x, y, history_window=[1, 2], half_window_x=5, **self._cfg())
        assert list(r.dataframe['history_window']) == [1, 2]
        assert r.settings['config_keys'] == ['history_window']
        assert r.settings['half_window_x'] == 5

    def test_sweeping_half_width_records_the_fixed_history(self):
        x, y = self._pair()
        r = q.mi_rate(x, y, history_window=2, half_window_x=[3, 5], **self._cfg())
        assert r.dataframe['half_window_x'].tolist() == [3, 5]
        assert r.settings['config_keys'] == ['half_window_x']
        assert r.settings['history_window'] == 2

    def test_both_at_once_sweeps_every_pair_of_values(self):
        """A list for each window costs one estimate for each pair of values. The call announces the cost and
        does not refuse it."""
        x, y = self._pair()
        r = q.mi_rate(x, y, history_window=[1, 2], half_window_x=[3, 5], **self._cfg())
        assert r.settings['config_keys'] == ['history_window', 'half_window_x']
        assert list(zip(r.dataframe['history_window'], r.dataframe['half_window_x'])) == [(1, 3), (1, 5), (2, 3), (2, 5)]


def test_a_window_is_a_list_in_its_argument_and_no_key_of_the_grid():
    """history_window=[1, 2] runs every value as a configuration. The grid refuses the window, so the call has one
    form for it."""
    import warnings
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 2)).astype(np.float32)
    y = (np.roll(x, 1, axis=0) + 0.5 * rng.standard_normal((400, 2))).astype(np.float32)
    fast = dict(model=nmi.Model(embedding_dim=4, hidden_dim=8), training=nmi.Training(max_epochs=2, batch_size=64),
                seed=0, show_progress=False, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        listed = nmi.transfer_entropy(source=x, target=y, history_window=[1, 2], **fast)
    assert listed.settings['config_keys'] == ['history_window']
    assert list(listed.dataframe['history_window']) == [1, 2]
    with pytest.raises(ValueError, match="takes 'history_window' as its own argument"):
        nmi.transfer_entropy(source=x, target=y, history_window=1, sweep_grid={'history_window': [1, 2]}, **fast)


@pytest.mark.parametrize('key, values', [('history_window', [1, 2]), ('future_window', [1, 2]), ('stride', [1, 2]),
                                         ('both_directions', [True, False])])
def test_a_key_of_the_grid_that_is_an_argument_gets_a_form_that_runs(key, values):
    """A window of a quantity takes a list, so the refusal of the key of the grid offers the list. The stride and
    the choice of both directions take one value, so the refusal says that and offers no list."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 2)).astype(np.float32)
    y = (np.roll(x, 1, axis=0) + 0.5 * rng.standard_normal((400, 2))).astype(np.float32)
    call = dict(source=x, target=y, estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
    with pytest.raises(ValueError) as refused:
        nmi.transfer_entropy(**{'history_window': 1, **call}, sweep_grid={key: values})
    text = str(refused.value)
    assert text.startswith(f"transfer_entropy() takes '{key}' as its own argument.")
    if f"{key}=[...]" in text:
        assert len(nmi.transfer_entropy(**{'history_window': 1, **call, key: values}).dataframe) == 2
    else:
        assert text.endswith(f"The argument takes one value, so leave '{key}' out of sweep_grid and make one call "
                             f"for each value.")
        with pytest.raises(TypeError):
            nmi.transfer_entropy(**{'history_window': 1, **call, key: values})


def test_the_spec_of_a_custom_quantity_takes_one_value():
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((2, 400, 2))
    spec = {'A': [('x', -1)], 'B': [('y', 0)]}
    with pytest.raises(ValueError, match="custom_quantity\\(\\) takes 'spec' as its own argument. The argument takes "
                                         "one value, so leave 'spec' out of sweep_grid"):
        nmi.custom_quantity({'x': x, 'y': y}, spec, sweep_grid={'spec': [spec, spec]},
                            estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
