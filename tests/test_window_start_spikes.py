# tests/test_window_start_spikes.py
"""A spike exactly at the start of its window is stored as the padding value, so the estimate reads it as no
spike. The call warns when more than warn_window_start_spike_fraction_above of the spikes of a stream are
stored so, and start_pad_fraction stores every spike a part of the window later."""
import warnings
import neural_mi as nmi
from neural_mi.data.plan import resolve_stream

import numpy as np
import pytest
import torch

from neural_mi.analysis.precision import _pad
from neural_mi.data import create_dataset
from neural_mi.data.corruption import corrupt
from neural_mi.generators import generate_spike_pair

_WARNING = 'exactly at the start of their window'


def _clock_spikes(seed=0, n_ticks=20000, rate=0.1):
    """One neuron that spikes on a clock of one tick: about one spike in ten falls on the start of a window of
    ten ticks."""
    rng = np.random.default_rng(seed)
    return [np.flatnonzero(rng.random(n_ticks) < rate).astype(float)]


def _built(spikes, **settings):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        built = create_dataset(nmi.Spikes(spikes, drop_empty_windows=False, **settings), window_size=10.0)
    return built, [str(w.message) for w in caught if _WARNING in str(w.message)]


def test_spikes_on_a_clock_warn_with_their_count_and_share():
    spikes = _clock_spikes()
    built, messages = _built(spikes)
    starts = built.window_times
    inside = spikes[0][(spikes[0] >= starts[0]) & (spikes[0] < starts[-1] + 10.0)]
    at_start = int(np.isin(inside, starts).sum())
    assert len(messages) == 1
    assert messages[0].startswith(f"{at_start} of the {len(inside)} spikes of the signal `x` ({at_start / len(inside):.1%})")
    assert 'warn_window_start_spike_fraction_above=0.01' in messages[0]
    assert not _built(spikes, start_pad_fraction=0.05)[1]
    assert not _built(spikes, padding_value=-1.0)[1]


def test_the_spikes_of_the_generator_give_no_warning():
    """One spike of each side is at the start of a window: the spike at time 0 that fixes the grid."""
    x, y, _ = generate_spike_pair(n_windows=400, window_size=1.0, n_channels=3, seed=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        create_dataset(nmi.Spikes(x), nmi.Spikes(y), window_size=1.0)
    assert not [w for w in caught if _WARNING in str(w.message)]


def test_a_pad_adds_to_every_slot_with_a_spike():
    spikes = _clock_spikes(seed=1)
    without = create_dataset(nmi.Spikes(spikes, drop_empty_windows=False, warn_window_start_spike_fraction_above=1.0), window_size=10.0).x_data
    padded = create_dataset(nmi.Spikes(spikes, drop_empty_windows=False, start_pad_fraction=0.05), window_size=10.0).x_data
    held = padded != 0.0
    assert torch.allclose(padded[held], without[held] + 0.5, atol=1e-5)
    assert torch.all(padded[~held] == 0.0)


@pytest.mark.parametrize('method', ['rounding', 'noise'])
def test_the_corruption_of_padded_windows_is_the_corruption_without_the_pad(method):
    spikes = _clock_spikes(seed=2)
    params = {'window_size': 10.0, 'drop_empty_windows': False}
    without = create_dataset(nmi.Spikes(spikes, drop_empty_windows=False, warn_window_start_spike_fraction_above=1.0),
                             window_size=10.0).x_data
    padded = create_dataset(nmi.Spikes(spikes, drop_empty_windows=False, start_pad_fraction=0.05),
                            window_size=10.0).x_data
    pad = _pad(resolve_stream(spikes, None, 'spike', {**params, 'start_pad_fraction': 0.05}), None)
    assert pad == pytest.approx(0.5)
    got = corrupt(padded, 0.3, method, 0.0, generator=torch.Generator().manual_seed(0), offset=pad)
    expected = corrupt(without, 0.3, method, 0.0, generator=torch.Generator().manual_seed(0))
    held = without != 0.0
    assert torch.allclose(got[held], expected[held] + pad, atol=1e-5)


def test_a_spike_a_rounding_error_before_the_start_of_a_window_lies_on_the_start():
    """A spike within the tolerance of the grid before an edge of a window belongs to the window that starts there.
    Its time since the start is 0, so the rule for a spike exactly at the start applies to it."""
    from neural_mi.data.processors.spikes import spikes_in_windows
    window, _, since = spikes_in_windows(np.array([0.03 - 1e-15]), np.array([0.0, 0.01, 0.02, 0.03]), 0.01,
                                         tolerance=1e-8)
    assert (window.tolist(), since.tolist()) == ([3], [0.0])
