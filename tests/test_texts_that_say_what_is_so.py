# tests/test_texts_that_say_what_is_so.py
"""Each message says what the library does, in the names of the call.

A wrong name gets a near name of its own place first. A name that another place has gets that place and the call
to write. A wrong word of a setting of choices gets the near word. Each test below makes one call of the list and
reads its text.
"""
import io
import logging
import warnings

import matplotlib
import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.data import create_dataset

matplotlib.use('Agg')

KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
FAST = dict(training=nmi.Training(max_epochs=1), model=nmi.Model(hidden_dim=8, embedding_dim=2), show_progress=False,
            seed=0)
X, Y = np.random.default_rng(0).normal(size=(2, 400, 2))


def _refusal(fn):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises((TypeError, ValueError)) as caught:
            fn()
    return str(caught.value)


def _warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fn()
    return [str(w.message) for w in caught]


class TestTheRuleOnNames:

    @pytest.mark.parametrize('call, text', [
        (lambda: nmi.dimensionality(X, embedding_dim=[1, 2]), "dimensionality() takes no `embedding_dim`. Did you mean "
         "`embedding_dims`? It is a setting of nmi.Model(), as in model=nmi.Model(embedding_dim=...)."),
        (lambda: nmi.transfer_entropy(source=X, target=Y, history_window=2, bidirectional=True),
         "transfer_entropy() takes no `bidirectional`. Did you mean `both_directions`?"),
        (lambda: nmi.mi(x_data=X), "mi() takes no `x_data`. Did you mean `x`?"),
        (lambda: nmi.mi(X, Y, bin_size=1.0), "mi() takes no `bin_size`. It is a setting of nmi.Spikes(), as in "
                                             "nmi.Spikes(data, bin_size=...)."),
    ])
    def test_a_near_name_of_the_place_comes_first(self, call, text):
        assert _refusal(call) == text

    def test_an_argument_that_a_function_refuses_gives_the_reason(self):
        assert _refusal(lambda: nmi.dimensionality(X, rigorous=True)) == (
            "dimensionality() takes no `rigorous`, because no ladder is defined for its curve. It is an argument of "
            "every function but dimensionality() and coding_precision(), as in mi(..., rigorous=...).")

    @pytest.mark.parametrize('function, more', [('conditional_transfer_entropy', {'given': 'w'}), ('transfer_entropy', {})])
    def test_a_refusal_of_a_window_names_the_function_of_the_call(self, function, more):
        x, y, w = np.random.default_rng(0).normal(size=(3, 200, 1))
        given = {name: {'w': w}[value] for name, value in more.items()}
        assert _refusal(lambda: getattr(nmi, function)(source=x, target=y, **given, history_window=0, **KSG)) == (
            f"{function}(history_window=...) must be a whole number of at least 1. It is 0. {function}() counts its "
            f"windows in time steps.")

    @pytest.mark.parametrize('key, setting', [('encoder', 'encoder'), ('critic', 'critic')])
    def test_a_wrong_choice_of_a_grid_says_sweep_grid(self, key, setting):
        assert _refusal(lambda: nmi.mi(X, Y, sweep_grid={key: ['foo']}, **FAST)).startswith(
            f"nmi.Model({setting}=...) in sweep_grid must be ")

    def test_an_argument_of_a_function_shows_the_call(self):
        assert _refusal(lambda: nmi.Training(window_size=3)).endswith(", as in mi(..., window_size=...).")

    def test_a_group_in_the_place_of_another(self):
        assert _refusal(lambda: nmi.mi(X, Y, model=nmi.Training())) == (
            "mi() takes `model` as nmi.Model(...). The value is nmi.Training(...). mi() takes it as training=...")

    @pytest.mark.parametrize('call, near', [
        (lambda: nmi.mi(X, Y, model=nmi.Model(critic='Separable')), 'separable'),
        (lambda: nmi.mi(X, Y, output=nmi.Output(units='nat')), 'nats'),
        (lambda: nmi.mi(X, Y, estimator=nmi.Estimator('KSG')), 'ksg'),
        (lambda: nmi.mi(X, Y, training=nmi.Training(optimizer='Adam')), 'adam'),
    ])
    def test_a_wrong_word_names_the_near_word(self, call, near):
        assert _refusal(call).endswith(f"Did you mean {near!r}?")

    def test_create_dataset_answers_with_the_rule(self):
        assert _refusal(lambda: create_dataset(X, Y, window_size=5, max_epochs=5)) == (
            "create_dataset() takes no `max_epochs`. It is a setting of nmi.Training(), as in "
            "training=nmi.Training(max_epochs=...).")

    def test_a_dict_is_no_signal(self):
        assert _refusal(lambda: nmi.mi({'data': X}, Y, **KSG)).startswith(
            "mi() takes `x` as an array or as a record of its kind")
        assert _refusal(lambda: nmi.dimensionality({'x': X}, **FAST)).startswith(
            "dimensionality() takes `x` as an array or as a record of its kind")

    @pytest.mark.parametrize('data, kind', [(np.hstack([X, Y]), 'ndarray'), (X, 'ndarray'), (X[:, 0], 'ndarray'),
                                            ([X, Y], 'list'), ((X, Y), 'tuple'), (nmi.Continuous(X), 'Continuous'),
                                            ('xy', 'str'), (3, 'int')])
    def test_a_signal_is_no_dict_of_signals(self, data, kind):
        """custom_quantity() takes its signals by name. A value of another form is refused with that form."""
        spec = {'A': [('x', -1)], 'B': [('y', 0)]}
        assert _refusal(lambda: nmi.custom_quantity(data, spec, **KSG)) == (
            "custom_quantity() takes `data` as a dict of the signals of the call by name, as in {'x': x, 'y': y}. "
            f"It is of the type {kind}.")

    def test_a_dict_without_a_signal_is_refused_and_pairs_of_a_name_and_a_signal_run(self):
        spec = {'A': [('x', -1)], 'B': [('y', 0)]}
        assert _refusal(lambda: nmi.custom_quantity({}, spec, **KSG)) == (
            "custom_quantity() takes `data` as a dict of the signals of the call by name, as in {'x': x, 'y': y}. "
            "It holds no signal.")
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            of_dict = nmi.custom_quantity({'x': X, 'y': Y}, spec, **KSG).estimate
            assert nmi.custom_quantity([('x', X), ('y', Y)], spec, **KSG).estimate == of_dict


class TestAResult:

    def test_get_names_a_near_key(self):
        result = nmi.mi(X, Y, **KSG)
        said = _warnings(lambda: result.get('estimate_maen'))
        assert said == ["result.get() finds `estimate_maen` in no table of this result and returns None. Did you mean "
                        "`estimate_mean`?"]

    def test_plot_names_a_near_argument(self):
        result = nmi.mi(X, Y, sweep_grid={'n_neighbors': [3, 4]}, **KSG)
        assert _refusal(lambda: result.plot(config_idd=0)) == "plot() takes no `config_idd`. Did you mean `config_id`?"

    def test_plot_sweep_curve_names_a_near_column(self):
        from neural_mi.visualize.plot import plot_sweep_curve
        result = nmi.mi(X, Y, sweep_grid={'n_neighbors': [3, 4]}, **KSG)
        assert _refusal(lambda: plot_sweep_curve(result.dataframe, 'n_neighbour', show=False)) == (
            "plot_sweep_curve() reads the column `n_neighbour`, and the dataframe has none. Did you mean "
            "`n_neighbors`?")

    def test_best_of_a_difference_quantity(self):
        result = nmi.mi_rate(X, Y, history_window=[2, 4], half_window_x=1, training=nmi.Training(max_epochs=2),
                             model=nmi.Model(hidden_dim=8, embedding_dim=2), show_progress=False, seed=0)
        assert _refusal(lambda: result.best).startswith(
            "best ranks the configurations by their held-out MI. A difference quantity has a held-out MI for each of "
            "its terms and none of its own.")

    def test_animate_refuses_a_rate_of_zero(self):
        from neural_mi.visualize.animate import animate_training
        assert _refusal(lambda: animate_training(None, fps=0)) == "animate(fps=...) must be a number above 0. It is 0."


class TestTheWarnings:

    def test_a_spike_record_does_not_read_one_setting_of_the_other_form(self):
        spikes = [np.sort(np.random.default_rng(1).uniform(0, 30, 900))]
        said = _warnings(lambda: nmi.mi(nmi.Spikes(spikes, bin_size=0.5, max_spikes_per_window=10),
                                        nmi.Spikes(spikes, bin_size=0.5), window_size=1.0, **KSG))
        assert any("With bin_size a window holds the counts of its bins, so nmi.Spikes() does not read it." in text
                   for text in said)

    def test_spikes_stored_as_a_padding_value_inside_the_window(self):
        # Spikes 2 s after the start of a window of 4 s are stored as 2.0, the value of an empty slot here.
        spikes = [np.concatenate([np.arange(0.0, 40.0, 4.0) + 2.0, [0.0]])]
        said = _warnings(lambda: nmi.mi(nmi.Spikes(spikes, padding_value=2.0), nmi.Spikes(spikes, padding_value=2.0),
                                        window_size=4.0, **KSG))
        assert any(" are stored as 2, the value of an empty slot of nmi.Spikes(padding_value=2)" in text
                   for text in said)
        assert not any('exactly at the start' in text for text in said)

    def test_the_small_sample_warning_without_a_network_gives_no_advice_on_networks(self):
        said = [text for text in _warnings(lambda: nmi.mi(X[:150], Y[:150], **KSG)) if text.startswith('Only 150')]
        assert said and 'Model(dropout' not in said[0] and said[0].endswith(
            "rigorous=True tests whether the estimate still moves with the sample size.")

    @pytest.mark.parametrize('call, names_it', [
        (lambda: nmi.mi(X[:150], Y[:150], **KSG), True),
        (lambda: nmi.mi(X[:150], Y[:150], rigorous=False, **KSG), True),
        (lambda: nmi.transfer_entropy(source=X[:150], target=Y[:150], history_window=1, **KSG), True),
        (lambda: nmi.mi(X[:150], Y[:150], rigorous=True, **KSG), False),
        (lambda: nmi.mi(X[:150], Y[:150], rigorous=nmi.Rigorous(n_chunks=[1, 2]), **KSG), False),
        (lambda: nmi.dimensionality(X[:150], embedding_dims=[1], reference_dim=2, n_restarts=1, n_channel_splits=1,
                                    training=nmi.Training(max_epochs=1), show_progress=False, seed=0), False),
        (lambda: nmi.coding_precision(X[:150], Y[:150], corruption_levels=[0.5], n_noise_draws=1, **FAST), False),
    ], ids=['mi', 'mi with rigorous=False', 'transfer_entropy', 'mi with rigorous=True', 'mi with Rigorous(...)',
            'dimensionality', 'coding_precision'])
    def test_the_small_sample_warning_names_rigorous_where_the_call_can_turn_it_on(self, call, names_it):
        """dimensionality() and coding_precision() take no ``rigorous``, and a call with the correction uses it."""
        said = [text for text in _warnings(call) if text.startswith('Only ')]
        assert len(said) == 1
        assert ("rigorous=True tests whether the estimate still moves with the sample size." in said[0]) == names_it
        assert "Many dimensions or little information need far more." in said[0]

    def test_a_count_of_one_is_singular(self):
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        nmi.logger.addHandler(handler)
        nmi.set_verbosity('info')
        try:
            nmi.mi(X, Y, **FAST)
        finally:
            nmi.set_verbosity('warning')
            nmi.logger.removeHandler(handler)
        assert "This call trains 1 network." in stream.getvalue()

    def test_the_remedy_of_dropped_windows_names_the_argument_of_the_call(self):
        t = np.arange(300) / 100.0
        given = np.delete(t, np.arange(100, 150))
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        nmi.logger.addHandler(handler)
        nmi.set_verbosity('info')
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                nmi.conditional_mi(nmi.Continuous(X[:300, :1], timestamps=t), nmi.Continuous(Y[:300, :1], timestamps=t),
                                   given=nmi.Continuous(X[:250, 1:], timestamps=given), window_size=0.05, **KSG)
        finally:
            nmi.set_verbosity('warning')
            nmi.logger.removeHandler(handler)
        assert "given=nmi.Continuous(data, interpolation_method=" in stream.getvalue()

    def test_the_embeddings_of_a_ladder_name_the_call_without_it(self):
        assert _refusal(lambda: nmi.mi(X, Y, rigorous=True, output=nmi.Output(return_embeddings=True), **FAST)).endswith(
            "mi() without rigorous returns the embeddings of its networks.")
