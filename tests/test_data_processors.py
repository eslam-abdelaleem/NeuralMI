# tests/test_data_processors.py
import pytest
import numpy as np
import torch
import warnings

from neural_mi.data.handler import (WindowManager, PairedTemporalDataset, PairedDataset,
                                    create_dataset, reset_retention_warnings)
from neural_mi.data.temporal import ContinuousWindowDataset, SpikeWindowDataset, CategoricalWindowDataset
from neural_mi.data.static import StaticDataset

# Fixtures for data generation
@pytest.fixture
def continuous_data():
    """Generate continuous data and time vector."""
    return np.random.randn(100, 2), np.arange(100)

@pytest.fixture
def spike_data():
    """Generate spike data."""
    return [np.sort(np.random.rand(200) * 100), np.sort(np.random.rand(150) * 100)]

@pytest.fixture
def categorical_data():
    """Generate categorical data and time vector."""
    return np.random.randint(0, 3, size=(100, 2)), np.arange(100)

# WindowManager Tests
def test_window_manager_creation():
    """Test basic creation of WindowManager."""
    wm = WindowManager(window_size=1.0, t_start=0.0, t_end=10.0)
    assert wm.n_windows == 10
    assert np.allclose(wm.window_times, np.arange(0.0, 10.0, 1.0))


# ContinuousWindowDataset Tests
def test_continuous_window_dataset(continuous_data):
    """Test ContinuousWindowDataset windowing."""
    data, time = continuous_data
    wm = WindowManager(window_size=10, t_start=0, t_end=100)
    dataset = ContinuousWindowDataset(data, time, window_manager=wm)
    dataset.move_data_to_windows()
    assert len(dataset) == 10
    assert dataset.data.shape[0] == 10
    assert dataset.data.shape[1] == 2
    assert dataset.data.shape[2] > 0

def test_continuous_window_warns_on_heavily_gap_interpolated_retained_window(caplog):
    """min_coverage_fraction only counts raw timestamps per window, not
    how much of a *retained* window's content is fabricated by np.interp
    bridging a large internal gap. A window can pass coverage on the
    strength of a few real timestamps near its start while most of its span
    sits deep inside an empty gap -- that must be surfaced, not silent.
    (remove_invalid_windows(), where this is checked, only runs via the full
    PairedTemporalDataset orchestration -- not from a bare
    ContinuousWindowDataset -- so exercise it through that path.)"""
    t = np.concatenate([np.arange(0, 10, 1.0), np.arange(90, 100, 1.0)])
    data = np.random.randn(len(t), 1)
    x_dataset = ContinuousWindowDataset(data, time_vector=t, min_coverage_fraction=0.2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        PairedTemporalDataset(x_dataset, window_size=20.0, t_start=0.0, t_end=80.0)
    assert any('bridged by interpolation' in str(w.message) for w in caught)


def test_continuous_window_no_gap_warning_for_clean_data(caplog):
    """A dataset with no large internal gaps must not trigger the gap-interpolation warning."""
    t = np.arange(0, 100, 1.0)
    data = np.random.randn(len(t), 1)
    x_dataset = ContinuousWindowDataset(data, time_vector=t)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        PairedTemporalDataset(x_dataset, window_size=10.0, t_start=0.0, t_end=90.0)
    assert not any('bridged by interpolation' in str(w.message) for w in caught)


class TestTheChecksAreProcessorSettings:
    """Each threshold the continuous and categorical processors check their streams by is a processor
    setting, and its message names it."""

    @staticmethod
    def _gappy(**settings):
        t = np.concatenate([np.arange(0, 10, 1.0), np.arange(90, 100, 1.0)])
        x = ContinuousWindowDataset(np.random.default_rng(0).standard_normal((len(t), 1)), time_vector=t,
                                    min_coverage_fraction=0.2, **settings)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            PairedTemporalDataset(x, window_size=20.0, t_start=0.0, t_end=80.0)
        return [str(w.message) for w in caught if 'bridged by interpolation' in str(w.message)]

    def test_bridged_share_and_gap_multiple(self):
        messages = self._gappy()
        assert messages and 'bridged_share=0.3' in messages[0] and 'gap_multiple=3' in messages[0]
        assert not self._gappy(bridged_share=0.99)
        assert not self._gappy(gap_multiple=1000.0)

    def test_period_tolerance(self):
        t = np.r_[0.0, np.arange(1.04, 100.0, 1.0)]          # the first interval is 4% long
        data = np.random.default_rng(1).standard_normal((len(t), 1))
        for tolerance, warned in ((None, False), (0.01, True)):
            settings = {} if tolerance is None else {'period_tolerance': tolerance}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                ContinuousWindowDataset(data, time_vector=t, **settings)
            messages = [str(w.message) for w in caught if 'first inter-sample interval' in str(w.message)]
            assert bool(messages) == warned
        assert 'period_tolerance=0.01' in messages[0]

    def test_padded_share(self):
        data = np.random.default_rng(2).standard_normal((100, 1))
        for share, warned in ((0.5, False), (None, True)):
            settings = {} if share is None else {'padded_share': share}
            # Windows up to time 120 run 20 samples past the last one: a sixth of the points.
            wm = WindowManager(window_size=10, t_start=0, t_end=120)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                ContinuousWindowDataset(data, np.arange(100), window_manager=wm, **settings)
            messages = [str(w.message) for w in caught if 'zero-padded' in str(w.message)]
            assert bool(messages) == warned
        assert 'padded_share=0.1' in str(messages)

    def test_max_encoding_width_through_the_processor(self):
        """The processor builds the dataset before it knows the window, so the width is checked when the rows
        are windowed: 4 categories over 10 samples make 40 columns."""
        data = np.random.default_rng(5).integers(0, 4, size=(200, 1))
        for width, warned in ((100, False), (20, True)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                create_dataset(data, data.copy(), processor_type_x='categorical',
                               processor_params_x={'window_size': 10, 'encoding': 'full_trajectory',
                                                   'max_encoding_width': width},
                               processor_type_y='categorical', processor_params_y={'window_size': 10})
            assert any('max_encoding_width' in str(w.message) for w in caught) == warned

    def test_max_encoding_width(self):
        data = np.random.default_rng(3).integers(0, 3, size=(100, 1))
        wm = WindowManager(window_size=10, t_start=0, t_end=100)
        for width, warned in ((None, False), (20, True)):
            settings = {} if width is None else {'max_encoding_width': width}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                CategoricalWindowDataset(data, np.arange(100), window_manager=wm, encoding='full_trajectory',
                                         **settings)
            messages = [str(w.message) for w in caught if 'full_trajectory' in str(w.message)]
            assert bool(messages) == warned
        assert 'max_encoding_width=20' in messages[0]

    def test_the_processor_passes_them_on(self):
        x = np.random.default_rng(4).standard_normal((200, 1))
        datasets = create_dataset(x, x.copy(), x_time=np.arange(200), y_time=np.arange(200),
                                  processor_type_x='continuous',
                                  processor_params_x={'window_size': 10, 'gap_multiple': 7.0,
                                                      'bridged_share': 0.6, 'period_tolerance': 0.2,
                                                      'padded_share': 0.4},
                                  processor_type_y='continuous', processor_params_y={'window_size': 10})
        x_side = datasets.x_dataset if hasattr(datasets, 'x_dataset') else datasets.datasets[0]
        assert (x_side.gap_multiple, x_side.bridged_share, x_side.period_tolerance, x_side.padded_share) == \
            (7.0, 0.6, 0.2, 0.4)


def test_continuous_window_with_jumps():
    """Test ContinuousWindowDataset dealing with jumps in time with no data"""
    x = np.hstack((np.linspace(0, 100, 1000), np.linspace(200, 300, 1000)))
    dat = np.vstack((np.sin(x), np.cos(x))).T
    window_size = 1.5
    wm = WindowManager(window_size, t_start=x[0], t_end=x[-1])
    dataset = ContinuousWindowDataset(dat, time_vector=x, window_manager=wm)
    window_on_jump_ind = np.floor(100/window_size).astype(int)
    jump_window = dataset[window_on_jump_ind]
    valid_windows = dataset.validate_window_coverage()
    assert torch.all(jump_window[:,0:5] != 0.0) # Start of window has data
    # NOTE: New interpolation logic interpolates across gaps, so zeros are not guaranteed unless we mask
    # assert torch.all(jump_window[:,-5:] == 0.0)
    assert wm.n_windows == len(valid_windows)
    # +1 is b/c last window is open interval (window_times only define start of each window)
    assert (np.sum(wm.window_times < 100) + np.sum(wm.window_times > 200) + 1) == np.sum(valid_windows)


# SpikeWindowDataset Tests
def test_spike_window_dataset(spike_data):
    """Test SpikeWindowDataset windowing."""
    wm = WindowManager(window_size=1.0, t_start=0, t_end=100)
    dataset = SpikeWindowDataset(spike_data, window_manager=wm)
    dataset.move_data_to_windows()
    assert len(dataset) == 100
    assert dataset.data.shape[0] == wm.n_windows
    assert dataset.data.shape[1] == 2
    assert dataset.data.shape[2] > 0

# CategoricalWindowDataset Tests
def test_categorical_window_dataset(categorical_data):
    """Test CategoricalWindowDataset windowing."""
    data, time = categorical_data
    wm = WindowManager(window_size=10, t_start=0, t_end=100)
    dataset = CategoricalWindowDataset(data, time, window_manager=wm)
    dataset.move_data_to_windows()
    assert len(dataset) == 10
    assert dataset.data.shape[0] == 10
    assert dataset.data.shape[1] == 2
    assert dataset.data.shape[2] > 0

def test_categorical_window_dataset_rejects_negative_integer_labels():
    """Integer-typed labels with negative values must raise a clear error
    (they would otherwise reach np.bincount unvalidated via n_categories)."""
    data = np.array([[-1, 0], [1, 2], [0, -1]], dtype=np.int64)
    time = np.arange(3)
    with pytest.raises(ValueError, match="non-negative"):
        CategoricalWindowDataset(data, time)

def test_categorical_window_dataset_float_labels_still_relabeled():
    """Non-integer labels (e.g. floats) are still auto-relabeled, unaffected
    by the new negative-integer guard."""
    data = np.array([1.5, 2.5, 2.5, 1.5], dtype=np.float64)
    time = np.arange(4)
    dataset = CategoricalWindowDataset(data, time)
    assert dataset.data_orig.min() >= 0

def test_categorical_window_dataset_non_integer_relabel_says_so_and_is_consistent(caplog):
    """Non-integer input (a float array the caller forgot to .astype(int))
        needs no pre-cast: DataValidator lets it through (see
        tests/test_validation.py), and CategoricalWindowDataset relabels it to
        consecutive integer codes and logs it. The relabeling is a bijection in
        ascending value order: 1.5 -> 0, 2.5 -> 1, 3.5 -> 2.
    """
    import logging
    data = np.array([1.5, 2.5, 3.5, 2.5, 1.5], dtype=np.float64)
    time = np.arange(5)
    with caplog.at_level(logging.INFO, logger='neural_mi'):
        dataset = CategoricalWindowDataset(data, time)
    assert any('relabeled to consecutive integer category codes' in r.message
              for r in caplog.records)
    np.testing.assert_array_equal(dataset.data_orig.flatten(), [0, 1, 2, 1, 0])

def test_categorical_window_dataset_integer_labels_no_relabel_warning(caplog):
    """Already-integer-typed data must not trigger the relabeling message."""
    import logging
    data = np.array([0, 1, 2, 1, 0], dtype=np.int64)
    time = np.arange(5)
    with caplog.at_level(logging.INFO, logger='neural_mi'):
        CategoricalWindowDataset(data, time)
    assert not any('relabeled to consecutive integer category codes' in r.message
                  for r in caplog.records)

# PairedTemporalDataset Tests
def test_paired_temporal_dataset(continuous_data, spike_data):
    """Test PairedTemporalDataset alignment and windowing."""
    c_data, c_time = continuous_data
    s_data = spike_data

    # Initialize datasets without window manager first
    x_dataset = ContinuousWindowDataset(c_data, c_time)
    y_dataset = SpikeWindowDataset(s_data)
    
    paired_dataset = PairedTemporalDataset(x_dataset, y_dataset, window_size=1.0)
    
    assert paired_dataset.window_manager.n_windows > 0
    assert len(paired_dataset) == paired_dataset.window_manager.n_windows
    
    # Test __getitem__
    x_sample, y_sample = paired_dataset[0]
    assert isinstance(x_sample, torch.Tensor)
    assert isinstance(y_sample, torch.Tensor)

def test_large_time_jumps(continuous_data):
    """Test handling of large time jumps in temporal data."""
    data, time = continuous_data
    time[50:] += 100  # Create a large jump in the middle
    
    wm = WindowManager(window_size=10, t_start=0, t_end=200)
    dataset = ContinuousWindowDataset(data, time, window_manager=wm)
    
    
    dataset.move_data_to_windows()
    # Check that windows in the gap are empty (or have some fill value)
    # The validation logic should handle this.
    valid_mask = dataset.validate_window_coverage()
    # Windows covering the jump (e.g., from t=90 to t=150) should be invalid
    jump_windows = (wm.window_times >= 90) & (wm.window_times < 150)

    assert not np.any(valid_mask[jump_windows])

# StaticDataset Tests
def test_static_dataset():
    """Test StaticDataset with various input shapes."""
    data_2d = np.random.randn(100, 2).astype(np.float32)
    dataset_2d = StaticDataset(data_2d)
    assert dataset_2d.data.shape == (100, 2, 1)
    
    data_3d = np.random.randn(100, 2, 5).astype(np.float32)
    dataset_3d = StaticDataset(data_3d)
    assert dataset_3d.data.shape == (100, 2, 5)

# PairedDataset Tests
def test_paired_static_dataset():
    """Test PairedDataset for static data."""
    x_data = np.random.randn(100, 2).astype(np.float32)
    y_data = np.random.randn(100, 3).astype(np.float32)
    
    x_dataset = StaticDataset(x_data)
    y_dataset = StaticDataset(y_data)
    
    paired_dataset = PairedDataset(x_dataset, y_dataset)
    assert len(paired_dataset) == 100
    
    x_sample, y_sample = paired_dataset[0]
    assert x_sample.shape == (2, 1)
    assert y_sample.shape == (3, 1)


# Time Shift Tests
def test_a_spike_plan_moves_every_stream_and_keeps_its_rows():
    """The rows of a spike plan that shifts keep their count at every offset, and their content moves:
    each stream windowed again at the rows' starts plus the offset (neural_mi/data/plan.py)."""
    from collections import OrderedDict
    from neural_mi.data.plan import RowPlan, resolve_stream
    rng = np.random.default_rng(1)
    x_data = [np.sort(rng.random(400) * 150.0)]
    y_data = [np.sort(rng.random(350) * 150.0)]
    plan = RowPlan(OrderedDict(x=resolve_stream(x_data, None, 'spike', {'window_size': 10.0,
                                                                        'drop_empty_windows': False}),
                               y=resolve_stream(y_data, None, 'spike', {'drop_empty_windows': False})),
                   shift=True)
    rows = plan.rows()
    shifter, base = rows['shifter'], rows['windows']
    for offset in (0.0, 2.5, 5.0, 7.5, 9.9):
        moved = shifter.windows_at(offset)
        assert all(w.shape[0] == len(plan) for w in moved.values())
        if offset:
            assert not torch.equal(moved['x'], base['x'])


def test_continuous_noise_application(continuous_data):
    """Test that noise corrupts continuous data."""
    data, time = continuous_data
    wm = WindowManager(window_size=10, t_start=0, t_end=100)
    dataset = ContinuousWindowDataset(data, time, window_manager=wm)
    dataset.move_data_to_windows()
    
    # Store original
    original_data = dataset.data.clone()
    # Apply noise
    noise_amplitude = 0.5
    dataset.apply_noise(noise_amplitude)

    # Data should be different
    assert not torch.allclose(dataset.data, original_data)
    
    # But should be close (within reasonable bounds)
    diff = torch.abs(dataset.data - original_data)
    assert torch.all(diff < noise_amplitude * 5)  # Within ~5 sigma


def test_continuous_noise_reset(continuous_data):
    """Test that reset removes noise and returns to original data."""
    data, time = continuous_data
    wm = WindowManager(window_size=10, t_start=0, t_end=100)
    dataset = ContinuousWindowDataset(data, time, window_manager=wm)
    dataset.move_data_to_windows()
    # Store original
    original_data = dataset.data.clone()
    # Apply noise
    dataset.apply_noise(0.5)

    # Verify data changed
    assert not torch.allclose(dataset.data, original_data)
    # Reset
    dataset.reset()
    # Should match original exactly
    assert torch.allclose(dataset.data, original_data)


def test_spike_noise_application(spike_data):
    """Test that noise corrupts spike data."""
    wm = WindowManager(window_size=1.0, t_start=0, t_end=100)
    dataset = SpikeWindowDataset(spike_data, window_manager=wm)
    dataset.move_data_to_windows()
    # Store original
    original_data = dataset.data.clone()
    # Apply temporal jitter
    jitter_amplitude = 0.1
    dataset.apply_noise(jitter_amplitude)

    # Data should be different (at spike locations)
    assert not torch.allclose(dataset.data, original_data)
    # Differences should be bounded by jitter amplitude
    diff = torch.abs(dataset.data - original_data)
    non_zero_mask = original_data != dataset.no_spike_value
    assert torch.all(diff[non_zero_mask] <= jitter_amplitude / 2 * 1.01)  # Small tolerance for rounding


def test_spike_noise_reset(spike_data):
    """Test that reset removes noise from spike data."""
    wm = WindowManager(window_size=1.0, t_start=0, t_end=100)
    dataset = SpikeWindowDataset(spike_data, window_manager=wm)
    dataset.move_data_to_windows()
    # Store original
    original_data = dataset.data.clone()
    # Apply jitter
    dataset.apply_noise(0.1)

    # Verify data changed
    assert not torch.allclose(dataset.data, original_data)
    # Reset
    dataset.reset()
    # Should match original exactly
    assert torch.allclose(dataset.data, original_data)


def test_paired_noise_both_datasets(continuous_data, spike_data):
    """Test noise application to both datasets in a pair."""
    c_data, c_time = continuous_data
    s_data = spike_data
    
    x_dataset = ContinuousWindowDataset(c_data, c_time)
    y_dataset = SpikeWindowDataset(s_data)
    paired_dataset = PairedTemporalDataset(x_dataset, y_dataset, window_size=1.0)
    
    # Store original
    original_x = paired_dataset.x_dataset.data.clone()
    original_y = paired_dataset.y_dataset.data.clone()
    # Apply noise to both
    # paired_dataset.add_noise(amplitude_x=0.5, amplitude_y=0.1)
    # FIX: Method is apply_noise, not add_noise
    paired_dataset.apply_noise(amplitude_x=0.5, amplitude_y=0.1)

    # Both should be different
    assert not torch.allclose(paired_dataset.x_dataset.data, original_x)
    assert not torch.allclose(paired_dataset.y_dataset.data, original_y)


def test_paired_noise_selective(continuous_data, spike_data):
    """Test noise application to only one dataset in a pair."""
    c_data, c_time = continuous_data
    s_data = spike_data
    
    x_dataset = ContinuousWindowDataset(c_data, c_time)
    y_dataset = SpikeWindowDataset(s_data)
    paired_dataset = PairedTemporalDataset(x_dataset, y_dataset, window_size=1.0)
    
    # Store original
    original_x = paired_dataset.x_dataset.data.clone()
    original_y = paired_dataset.y_dataset.data.clone()
    # Apply noise only to X
    # paired_dataset.add_noise(amplitude_x=0.5, amplitude_y=0)
    # FIX: Method is apply_noise
    paired_dataset.apply_noise(amplitude_x=0.5, amplitude_y=0)

    # Only X should be different
    assert not torch.allclose(paired_dataset.x_dataset.data, original_x)
    assert torch.allclose(paired_dataset.y_dataset.data, original_y)


def test_multiple_noise_applications(continuous_data):
    """Test applying noise multiple times with resets."""
    data, time = continuous_data
    wm = WindowManager(window_size=10, t_start=0, t_end=100)
    dataset = ContinuousWindowDataset(data, time, window_manager=wm)
    dataset.move_data_to_windows()
    
    # Store original
    original_data = dataset.data.clone()
    # Apply noise, reset, apply again
    dataset.apply_noise(0.3)
    noisy_data_1 = dataset.data.clone()
    dataset.reset()
    dataset.apply_noise(0.3)
    noisy_data_2 = dataset.data.clone()

    # After reset, original should be restored
    dataset.reset()
    assert torch.allclose(dataset.data, original_data)
    # Two different noise applications should produce different results
    assert not torch.allclose(noisy_data_1, noisy_data_2)


def test_precision_continuous(continuous_data):
    """Test precision/rounding on continuous data."""
    data, time = continuous_data
    wm = WindowManager(window_size=10, t_start=0, t_end=100)
    dataset = ContinuousWindowDataset(data, time, window_manager=wm)
    dataset.move_data_to_windows()
    
    # Apply precision
    precision = 0.1
    held = dataset.data_master != 0
    dataset.apply_precision(precision)
    # Every value that held one sits at the centre of a bin of width precision.
    values = dataset.data[held] / precision - 0.5
    assert torch.allclose(values, torch.round(values), atol=1e-4, rtol=1e-5)
    assert torch.all(dataset.data[~held] == 0)


def test_precision_spike(spike_data):
    """Test precision/rounding on spike data."""
    wm = WindowManager(window_size=1.0, t_start=0, t_end=100)
    dataset = SpikeWindowDataset(spike_data, window_manager=wm)
    dataset.move_data_to_windows()

    # Apply precision
    precision = 0.05
    held = dataset.data_master != dataset.no_spike_value
    dataset.apply_precision(precision)

    # Every spike time sits at the centre of a bin of width precision, the
    # unused slots are untouched, and no spike lands on the unused value.
    values = dataset.data[held] / precision - 0.5
    assert torch.allclose(values, torch.round(values), atol=1e-4, rtol=1e-5)
    assert torch.all(dataset.data[~held] == dataset.no_spike_value)
    assert torch.all(dataset.data[held] != dataset.no_spike_value)


# --- Data Splitting Tests ---

import neural_mi as nmi
from neural_mi import Model, Training, Split

_MODEL_SPLIT = Model(embedding_dim=4, hidden_dim=16, n_layers=2)
_TRAINING_SPLIT = Training(n_epochs=2, learning_rate=1e-4, batch_size=32, patience=1)


@pytest.fixture
def iid_3d_data():
    """Pre-processed 3D IID Gaussian data: (n_samples, 1, channels)."""
    x, y = nmi.generators.generate_correlated_gaussians(n_samples=100, dim=2, mi=1.0)
    return x.unsqueeze(1), y.unsqueeze(1)


def test_random_split_mode(iid_3d_data):
    """Random split mode runs without error and returns a float MI estimate."""
    x, y = iid_3d_data
    results = nmi.run(
        x, y, mode='estimate',
        model=_MODEL_SPLIT, training=_TRAINING_SPLIT,
        split=Split(mode='random'), verbose=False
    )
    assert results.mi_estimate is not None
    assert not np.isnan(results.mi_estimate)


def test_custom_indices_split(iid_3d_data):
    """Providing explicit train/test indices bypasses automatic splitting."""
    x, y = iid_3d_data
    n = x.shape[0]
    idx = np.random.permutation(n)
    results = nmi.run(
        x, y, mode='estimate',
        model=_MODEL_SPLIT, training=_TRAINING_SPLIT,
        split=Split(train_indices=idx[:80], test_indices=idx[80:]), verbose=False
    )
    assert results.mi_estimate is not None
    assert not np.isnan(results.mi_estimate)


def test_default_blocked_split(iid_3d_data):
    """Default blocked split mode runs correctly."""
    x, y = iid_3d_data
    results = nmi.run(
        x, y, mode='estimate',
        model=_MODEL_SPLIT, training=_TRAINING_SPLIT,
        split=Split(mode='blocked'), verbose=False
    )
    assert results.mi_estimate is not None
    assert not np.isnan(results.mi_estimate)


# --- Mixed-Modality Alignment Tests ---


def test_continuous_and_spike_alignment():
    """Aligned windows from a continuous stream and a spike stream have equal sample counts."""
    time_cont = np.arange(1000) / 100.0
    x_cont = np.random.randn(1000, 2)
    y_spike, _, _ = nmi.generators.generate_spike_pair(
            n_neurons=10, n_windows=100, window_size=0.1, seed=0)

    dataset = create_dataset(
        x_data=x_cont, y_data=y_spike,
        x_time=time_cont,
        processor_type_x='continuous', processor_params_x={'window_size': 0.1},
        processor_type_y='spike', processor_params_y={'window_size': 0.1}
    )
    assert dataset.x_data.shape[0] == dataset.y_data.shape[0]
    # 10 s / 0.1 s = 100 windows expected (±10 tolerance)
    assert 90 <= dataset.x_data.shape[0] <= 110


def test_different_continuous_params_alignment():
    """Two continuous streams with different lengths are aligned to the shorter one."""
    x_data = np.random.randn(100, 1)
    y_data = np.random.randn(120, 1)

    dataset = create_dataset(
        x_data=x_data, y_data=y_data,
        processor_type_x='continuous', processor_params_x={'window_size': 10},
        processor_type_y='continuous', processor_params_y={'window_size': 10}
    )
    assert dataset.x_data.shape[0] == dataset.y_data.shape[0]
    assert dataset.x_data.shape[0] >= 9


def test_window_size_falls_back_to_y_when_only_y_specifies_it():
    """When both X and Y use a real windowed processor but only
    processor_params_y specifies window_size, create_dataset must fall back to
    Y's value instead of always taking (missing) processor_params_x['window_size']
    and silently ending up with window_size=None."""
    x_data = np.random.randn(1000, 1).astype(np.float32)
    y_data = np.random.randn(1000, 1).astype(np.float32)
    dataset = create_dataset(
        x_data=x_data, y_data=y_data,
        processor_type_x='continuous', processor_params_x={'sample_rate': 100},
        processor_type_y='continuous', processor_params_y={'window_size': 0.5, 'sample_rate': 100},
    )
    assert dataset.x_data.shape[0] == dataset.y_data.shape[0]


def test_static_x_with_windowed_y_raises_clear_error():
    """Pairing a genuinely pre-processed (Static) X with a windowed Y can never
    work -- StaticDataset has no temporal extent to align windows against.
    Must raise an actionable ValueError, not an internal AttributeError from
    PairedTemporalDataset expecting get_temporal_extent() on both sides.
    (The reverse direction -- Y forced static while X is windowed -- isn't
    reachable via the public API: an unset processor_type_y always inherits
    processor_type_x rather than defaulting to None/static.)"""
    x_data = np.random.randn(1000, 1, 1).astype(np.float32)  # already pre-processed
    y_data = np.random.randn(1000, 1).astype(np.float32)     # raw, needs windowing
    with pytest.raises(ValueError, match="cannot share a call with a windowed one"):
        create_dataset(
            x_data=x_data, y_data=y_data,
            processor_type_x=None,
            processor_type_y='continuous', processor_params_y={'window_size': 0.5, 'sample_rate': 100},
        )


# ---------------------------------------------------------------------------
# dataset_device tests
# ---------------------------------------------------------------------------

class TestDatasetDevice:
    """Verify the dataset_device parameter correctly controls tensor placement."""

    def test_static_dataset_defaults_to_cpu(self):
        """StaticDataset should store data on CPU by default."""
        data = np.random.randn(50, 4)
        ds = StaticDataset(data)
        assert ds.data.device.type == 'cpu'
        assert ds.data_device == torch.device('cpu')

    def test_static_dataset_explicit_cpu(self):
        """Explicit data_device='cpu' keeps data on CPU."""
        data = np.random.randn(50, 4)
        ds = StaticDataset(data, data_device='cpu')
        assert ds.data.device.type == 'cpu'

    def test_static_dataset_auto_uses_compute_device(self):
        """data_device='auto' should place data on the compute device."""
        from neural_mi.utils import get_device
        compute_dev = get_device()
        data = np.random.randn(50, 4)
        ds = StaticDataset(data, data_device='auto')
        assert ds.data.device.type == compute_dev.type

    def test_create_dataset_cpu_default(self):
        """create_dataset default keeps both x and y data on CPU."""
        x = np.random.randn(60, 3)
        y = np.random.randn(60, 3)
        dataset = create_dataset(x, y)
        assert dataset.x_data.device.type == 'cpu'
        assert dataset.y_data.device.type == 'cpu'

    def test_create_dataset_explicit_cpu(self):
        """Explicit data_device='cpu' in create_dataset keeps data on CPU."""
        x = np.random.randn(60, 3)
        y = np.random.randn(60, 3)
        dataset = create_dataset(x, y, data_device='cpu')
        assert dataset.x_data.device.type == 'cpu'
        assert dataset.y_data.device.type == 'cpu'

    def test_create_dataset_auto(self):
        """data_device='auto' in create_dataset uses the compute device."""
        from neural_mi.utils import get_device
        compute_dev = get_device()
        x = np.random.randn(60, 3)
        y = np.random.randn(60, 3)
        dataset = create_dataset(x, y, data_device='auto')
        assert dataset.x_data.device.type == compute_dev.type
        assert dataset.y_data.device.type == compute_dev.type

    def test_temporal_dataset_defaults_to_cpu(self):
        """ContinuousWindowDataset should store windowed data on CPU by default."""
        data = np.random.randn(100, 2)
        time = np.arange(100, dtype=float)
        wm = WindowManager(window_size=10, t_start=0, t_end=100)
        ds = ContinuousWindowDataset(data, time, window_manager=wm)
        ds.move_data_to_windows()
        assert ds.data.device.type == 'cpu'
        assert ds.data_master.device.type == 'cpu'

    def test_temporal_dataset_auto(self):
        """ContinuousWindowDataset with data_device='auto' uses compute device."""
        from neural_mi.utils import get_device
        compute_dev = get_device()
        data = np.random.randn(100, 2)
        time = np.arange(100, dtype=float)
        wm = WindowManager(window_size=10, t_start=0, t_end=100)
        ds = ContinuousWindowDataset(data, time, window_manager=wm, data_device='auto')
        ds.move_data_to_windows()
        assert ds.data.device.type == compute_dev.type

    def test_noise_stays_on_the_data_device(self):
        """apply_noise leaves the corrupted data on the device the data was on."""
        data = np.random.randn(100, 2)
        time = np.arange(100, dtype=float)
        wm = WindowManager(window_size=10, t_start=0, t_end=100)
        ds = ContinuousWindowDataset(data, time, window_manager=wm)
        ds.move_data_to_windows()
        device = ds.data.device
        ds.apply_noise(0.01)
        assert ds.data.device == device

    def test_dataset_device_propagates_through_run(self):
        """run() with Training(dataset_device='cpu') completes without error."""
        import neural_mi as nmi
        x = np.random.randn(80, 4, 1)
        y = np.random.randn(80, 4, 1)
        result = nmi.run(
            x, y,
            model=Model(embedding_dim=4, hidden_dim=16, n_layers=1),
            training=Training(n_epochs=1, batch_size=32, patience=1, dataset_device='cpu'),
            n_workers=1)
        assert hasattr(result, 'mi_estimate')

    def test_dataset_device_auto_in_run(self):
        """run() with Training(dataset_device='auto') completes without error."""
        import neural_mi as nmi
        x = np.random.randn(80, 4, 1)
        y = np.random.randn(80, 4, 1)
        result = nmi.run(
            x, y,
            model=Model(embedding_dim=4, hidden_dim=16, n_layers=1),
            training=Training(n_epochs=1, batch_size=32, patience=1, dataset_device='auto'),
            n_workers=1)
        assert hasattr(result, 'mi_estimate')


# ---------------------------------------------------------------------------
# Correctness invariants
# ---------------------------------------------------------------------------

class TestPipelineInvariants:
    """Correctness invariants across the data pipeline."""

    # --- SubsetView: device-agnostic indexing ---

    def test_subset_view_getitem_returns_tensors(self):
        """SubsetView.__getitem__ with an integer idx returns tensors."""
        from neural_mi.data.views import SubsetView
        x = np.random.randn(40, 3)
        y = np.random.randn(40, 3)
        ds = create_dataset(x, y, data_device='cpu')
        view = SubsetView(ds, indices=np.arange(20))
        x_item, y_item = view[0]
        assert isinstance(x_item, torch.Tensor)
        assert isinstance(y_item, torch.Tensor)

    def test_subset_view_index_is_cpu_long(self):
        """SubsetView index tensor is always a CPU LongTensor."""
        from neural_mi.data.views import SubsetView
        ds = create_dataset(np.random.randn(40, 3), np.random.randn(40, 3))
        view = SubsetView(ds, indices=np.arange(20))
        assert view.indices.device.type == 'cpu'
        assert view.indices.dtype == torch.long

    def test_subset_view_all_indices_accessible(self):
        """Every index in the subset is reachable via __getitem__."""
        from neural_mi.data.views import SubsetView
        ds = create_dataset(np.random.randn(40, 3), np.random.randn(40, 3))
        view = SubsetView(ds, indices=list(range(20)))
        for i in range(len(view)):
            xi, yi = view[i]
            assert xi.shape[0] == 3

    # --- SpikeWindowDataset.apply_precision: always reads data_master ---

    def test_spike_apply_precision_idempotent(self, spike_data):
        """apply_precision is idempotent: calling it twice at the same level
        gives the same result as calling it once."""
        wm = WindowManager(window_size=1.0, t_start=0, t_end=100)
        ds = SpikeWindowDataset(spike_data, window_manager=wm)
        ds.move_data_to_windows()
        ds.apply_precision(0.05)
        result_first = ds.data.clone()
        ds.apply_precision(0.05)
        assert torch.allclose(ds.data, result_first)

    def test_spike_apply_precision_independent_of_call_order(self, spike_data):
        """Applying precision A then B equals applying B alone: data_master is
                always the reference, never already-rounded data.
        """
        wm = WindowManager(window_size=1.0, t_start=0, t_end=100)

        ds_ab = SpikeWindowDataset(spike_data, window_manager=wm)
        ds_ab.move_data_to_windows()
        ds_ab.apply_precision(0.1)
        ds_ab.apply_precision(0.05)

        ds_b = SpikeWindowDataset(spike_data, window_manager=wm)
        ds_b.move_data_to_windows()
        ds_b.apply_precision(0.05)

        assert torch.allclose(ds_ab.data, ds_b.data)

    # --- PairedDataset._align_datasets: effective truncation ---

    def test_align_datasets_refuses_rows_that_do_not_line_up(self):
        """Rows built already come one per row of the other stream, as in every call: mismatched X/Y
        lengths are refused rather than cut to the shorter."""
        x_data = np.random.randn(100, 3).astype(np.float32)
        y_data = np.random.randn(80, 3).astype(np.float32)
        with pytest.raises(ValueError, match="rows do not line up"):
            PairedDataset(StaticDataset(x_data), StaticDataset(y_data))

    def test_align_datasets_no_op_when_equal(self):
        """Equal-length datasets are unchanged by _align_datasets."""
        x_data = np.random.randn(100, 3).astype(np.float32)
        y_data = np.random.randn(100, 3).astype(np.float32)
        paired = PairedDataset(StaticDataset(x_data), StaticDataset(y_data))
        assert len(paired) == 100

    # --- CategoricalWindowDataset: data_master consistency ---

    def test_categorical_full_trajectory_data_master_equals_data(self):
        """data_master matches data immediately after move_data_to_windows."""
        data = np.random.randint(0, 3, size=(100, 2))
        time = np.arange(100, dtype=float)
        wm = WindowManager(window_size=10, t_start=0, t_end=100)
        ds = CategoricalWindowDataset(data, time, window_manager=wm,
                                      encoding='full_trajectory')
        ds.move_data_to_windows()
        assert hasattr(ds, 'data_master')
        assert torch.equal(ds.data, ds.data_master)

    def test_categorical_full_trajectory_reset_restores_data(self):
        """reset() restores data to data_master after in-place modification."""
        data = np.random.randint(0, 3, size=(100, 2))
        time = np.arange(100, dtype=float)
        wm = WindowManager(window_size=10, t_start=0, t_end=100)
        ds = CategoricalWindowDataset(data, time, window_manager=wm,
                                      encoding='full_trajectory')
        ds.move_data_to_windows()
        saved = ds.data_master.clone()
        ds.data = torch.zeros_like(ds.data)
        ds.reset()
        assert torch.equal(ds.data, saved)

    # --- CategoricalWindowDataset: 1-D input (mirrors ContinuousWindowDataset) ---

    def test_categorical_window_dataset_1d_integer_input(self):
        """A 1-D array of integer category labels (single channel) is expanded
                to (N, 1) and windowed.
        """
        data = np.random.randint(0, 3, size=50)
        time = np.arange(50, dtype=float)
        wm = WindowManager(window_size=5.0, t_start=0.0, t_end=50.0)
        ds = CategoricalWindowDataset(data, time, window_manager=wm)
        ds.move_data_to_windows()
        assert ds.data_orig.shape == (50, 1)
        assert ds.data.shape[1] == 1  # single channel

    def test_categorical_window_dataset_1d_float_input_relabeled(self):
        """1-D non-integer labels are expanded to (N, 1) and relabeled in place,
        not flattened by np.unique's return_inverse."""
        data = np.array([1.5, 2.5, 2.5, 1.5])
        time = np.arange(4, dtype=float)
        ds = CategoricalWindowDataset(data, time)
        assert ds.data_orig.shape == (4, 1)

    def test_categorical_window_dataset_2d_non_integer_relabel_preserves_shape(self):
        """Relabeling non-integer 2-D (multi-channel) labels must preserve the
        (n_timepoints, n_channels) shape -- np.unique(..., return_inverse=True)
        always returns a flattened array, so a missing reshape silently
        collapsed multi-channel string/float labels to 1-D."""
        data = np.array([['a', 'b'], ['b', 'a'], ['a', 'a'], ['b', 'b']])
        time = np.arange(4, dtype=float)
        ds = CategoricalWindowDataset(data, time)
        assert ds.data_orig.shape == (4, 2)

    # --- BinnedSpikeDataset: bin-width normalization and device-safe coverage ---

    def test_binned_spike_normalizes_by_actual_bin_width(self):
        """When window_size isn't an exact multiple of bin_size, normalization
        must use the actual bin width (window_size / n_bins), not the
        requested bin_size -- otherwise spikes/second is misreported."""
        from neural_mi.data.temporal import BinnedSpikeDataset
        # window_size=10, bin_size=3 -> n_bins=ceil(10/3)=4 -> actual bin width=2.5
        window_size, bin_size = 10.0, 3.0
        n_bins = int(np.ceil(window_size / bin_size))
        actual_bin_width = window_size / n_bins
        # One spike per bin's start, well inside a single window at t=0.
        spikes = np.array([0.1])
        wm = WindowManager(window_size=window_size, t_start=0.0, t_end=window_size)
        ds = BinnedSpikeDataset([spikes], bin_size=bin_size, window_manager=wm, normalize=True)
        # A count of 1 spike normalized should equal 1/actual_bin_width, not 1/bin_size.
        expected = 1.0 / actual_bin_width
        actual = ds.data[0, 0, :].max().item()
        assert actual == pytest.approx(expected, rel=1e-5)
        assert actual != pytest.approx(1.0 / bin_size, rel=1e-5)

    def test_binned_spike_validate_window_coverage_works_on_mps(self):
        """validate_window_coverage() must work when data lives on an
        accelerator -- .numpy() requires a CPU tensor first."""
        if not torch.backends.mps.is_available():
            pytest.skip("MPS not available on this machine")
        from neural_mi.data.temporal import BinnedSpikeDataset
        spikes = [np.sort(np.random.rand(20) * 50)]
        wm = WindowManager(window_size=5.0, t_start=0.0, t_end=50.0)
        ds = BinnedSpikeDataset(spikes, bin_size=1.0, window_manager=wm, data_device='mps')
        valid = ds.validate_window_coverage()
        assert isinstance(valid, np.ndarray)
        assert valid.dtype == bool

class TestCreateDatasetDiagnostics:
    """create_dataset's positional trap and the built window width."""

    @staticmethod
    def _continuous_pair(window_size=5):
        return create_dataset(
            np.random.randn(200, 3), np.random.randn(200, 3),
            processor_type_x='continuous',
            processor_params_x={'window_size': window_size, 'step_size': window_size},
            processor_type_y='continuous',
            processor_params_y={'window_size': window_size, 'step_size': window_size})

    @staticmethod
    def _mixed_pair():
        spikes = [np.sort(np.random.uniform(0, 50, 40)) for _ in range(4)]
        return create_dataset(
            spikes, np.random.randn(50, 2),
            processor_type_x='spike',
            processor_params_x={'window_size': 1.0, 'step_size': 1.0, 'n_seconds': 50},
            processor_type_y='continuous',
            processor_params_y={'window_size': 1.0, 'step_size': 1.0, 'sample_rate': 1.0})

    def test_processor_type_passed_positionally_names_the_parameter(self):
        # create_dataset(x, 'continuous', {...}) lands the processor type in
        # y_data. The message must name y_data and give the keyword form,
        # rather than reporting an anonymous bad type from deeper down.
        with pytest.raises(ValueError) as exc:
            create_dataset(np.random.randn(100, 2), 'continuous', {'window_size': 1})
        msg = str(exc.value)
        assert 'y_data' in msg
        assert 'processor_type_x' in msg

    def test_string_x_data_is_caught_too(self):
        with pytest.raises(ValueError, match='x_data'):
            create_dataset('continuous', np.random.randn(100, 2))

    def test_legitimate_calls_are_unaffected(self):
        # A list is valid data (spike times arrive as one), so the guard must
        # reject strings only.
        assert self._continuous_pair().x_data.shape[0] > 0
        assert self._mixed_pair().x_data.shape[0] > 0

    def test_continuous_window_width_is_the_window_size(self):
        """A window covers [t, t+w), so it holds w slots and windows tile,
                as the spike and categorical processors and the shift-based builder
                agree.
        """
        ds = self._continuous_pair(window_size=5)
        assert ds.x_window_width == 5
        assert ds.y_window_width == 5
        assert ds.x_window_width == ds.x_data.shape[-1]

    def test_consecutive_continuous_windows_do_not_share_a_sample(self):
        ramp = np.arange(31, dtype=np.float32)[:, None]
        ds = create_dataset(ramp, processor_type_x='continuous',
                            processor_params_x={'window_size': 5, 'step_size': 5})
        first, second = ds.x_data[0, 0].tolist(), ds.x_data[1, 0].tolist()
        assert first == [0.0, 1.0, 2.0, 3.0, 4.0]
        assert second == [5.0, 6.0, 7.0, 8.0, 9.0]
        assert not set(first) & set(second)

    def test_the_two_sides_can_differ_in_a_mixed_pair(self):
        # A spike side counts spike slots and a continuous side counts time
        # slots, so one number for the pair would be wrong here. This is the
        # case the per-side properties exist for.
        ds = self._mixed_pair()
        assert ds.x_window_width != ds.y_window_width
        assert ds.y_window_width == 1  # window_size=1.0 -> 1 time slot

    def test_width_on_a_preprocessed_pair(self):
        ds = create_dataset(np.random.randn(100, 2, 7), np.random.randn(100, 2, 7))
        assert isinstance(ds, PairedDataset)
        assert ds.x_window_width == 7
        assert ds.y_window_width == 7

    def test_width_is_none_when_y_is_absent(self):
        ds = create_dataset(np.random.randn(100, 2, 7))
        assert ds.x_window_width == 7
        assert ds.y_window_width is None


class TestAmbiguousStepSize:
    """``step_size`` below 1 is a fraction, which is a trap once windows are seconds."""

    @staticmethod
    def _spikes():
        return [np.arange(0.05, 10.0, 0.13)]

    def _build(self, window_size, step_size):
        reset_retention_warnings()
        return create_dataset(
            self._spikes(), processor_type_x='spike',
            processor_params_x={'window_size': window_size, 'step_size': step_size})

    def test_fraction_rule_is_what_actually_happens(self):
        """window 0.5 with step 0.5 gives a 0.25 step, so windows overlap by half."""
        wm = WindowManager(window_size=0.5, step_size=0.5)
        assert wm.resolve_step() == pytest.approx(0.25)
        wm = WindowManager(window_size=0.5, step_size=0.125)
        assert wm.resolve_step() == pytest.approx(0.0625)

    def test_warns_when_both_readings_are_plausible(self):
        with pytest.warns(UserWarning, match="taken as a fraction of window_size"):
            self._build(0.5, 0.125)

    def test_warning_names_the_applied_step_and_the_overlap(self):
        reset_retention_warnings()
        with pytest.warns(UserWarning) as record:
            WindowManager(window_size=0.5, step_size=0.125)
        message = str(record[0].message)
        assert "step of 0.0625 time units" in message
        assert "87.5% overlap" in message

    @pytest.mark.parametrize("step, expected", [
        (0.125, "pass step_size=0.25"),                      # reachable as a fraction
        (0.5, "pass step_size=None"),                        # exactly one window
        (0.75, "a 0.75 step cannot be expressed"),    # wider than the window
    ])
    def test_remedy_covers_all_three_cases(self, step, expected):
        reset_retention_warnings()
        with pytest.warns(UserWarning) as record:
            WindowManager(window_size=0.5, step_size=step)
        assert expected in str(record[0].message)

    @pytest.mark.parametrize("window_size, step_size", [
        (0.5, 1.0),     # >= 1 is absolute, so there is nothing to confuse
        (0.5, None),    # the default is a full window
        (1.0, 0.5),     # window at 1, where a sub-1 step cannot be a duration
        (2.0, 0.5),     # window above 1, same
    ])
    def test_silent_when_only_one_reading_is_plausible(self, window_size, step_size):
        reset_retention_warnings()
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            WindowManager(window_size=window_size, step_size=step_size)
        assert not [w for w in record if "taken as a fraction" in str(w.message)]

    def test_warns_once_per_pair(self):
        reset_retention_warnings()
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            for _ in range(4):
                WindowManager(window_size=0.5, step_size=0.25)
        assert len([w for w in record if "taken as a fraction" in str(w.message)]) == 1

    def test_update_parameters_warns_too(self):
        reset_retention_warnings()
        wm = WindowManager(window_size=2.0, step_size=1.0)
        with pytest.warns(UserWarning, match="taken as a fraction of window_size"):
            wm.update_parameters(window_size=0.4, step_size=0.2)


class TestSlotsInWindow:
    """The slot count has to survive a measured period's float error.

    A real 30 Hz time vector's median gap is 0.03333333333333144, so
    window_size / period is 30.000000000001705 and a bare ceil asked for a 31st
    slot the window does not contain, which put the boundary sample back into
    two windows at step_size = window_size.
    """

    def test_a_measured_period_does_not_gain_a_slot(self):
        from neural_mi.data.temporal import slots_in_window
        t = np.arange(0, 300, 1 / 30.)
        period = float(np.median(np.diff(t)))
        assert period != 1 / 30.                      # the float error is real
        assert slots_in_window(1.0, period) == 30
        assert slots_in_window(2.0, period) == 60

    def test_a_genuine_fraction_still_rounds_up(self):
        from neural_mi.data.temporal import slots_in_window
        assert slots_in_window(0.5, 1 / 25.) == 13    # 12.5 samples needs 13 slots
        assert slots_in_window(0.35, 0.1) == 4
        assert slots_in_window(0.05, 0.1) == 1        # never fewer than one

    def test_windows_tile_on_a_measured_clock(self):
        t = np.arange(0, 60, 1 / 30.)
        ramp = np.arange(len(t), dtype=np.float32)[:, None]
        ds = create_dataset(ramp, x_time=t, processor_type_x='continuous',
                            processor_params_x={'window_size': 1.0, 'step_size': 1.0})
        assert ds.x_window_width == 30
        first = {round(v) for v in ds.x_data[0, 0].tolist()}
        second = {round(v) for v in ds.x_data[1, 0].tolist()}
        assert not first & second


# Unsorted spike times with bin_size
def _shuffled_and_sorted(seed=0, n_neurons=3, duration=20.0, n=400):
    rng = np.random.default_rng(seed)
    sorted_ = [np.sort(rng.uniform(0, duration, n)) for _ in range(n_neurons)]
    shuffled = [rng.permutation(s) for s in sorted_]
    return shuffled, sorted_


def test_binned_spikes_unsorted_equal_sorted_through_create_dataset():
    """With bin_size, shuffled spike times give the tensors that sorted ones give."""
    shuffled, sorted_ = _shuffled_and_sorted()
    params = {'window_size': 1.0, 'step_size': 1.0, 'bin_size': 0.1}
    built = [create_dataset(x, y, processor_type_x='spike', processor_params_x=params,
                            processor_type_y='spike', processor_params_y=params)
             for x, y in ((shuffled, shuffled[::-1]), (sorted_, sorted_[::-1]))]
    assert built[0].x_data.shape[0] == 20
    assert torch.equal(built[0].x_data, built[1].x_data)
    assert torch.equal(built[0].y_data, built[1].y_data)


def test_binned_spikes_unsorted_equal_sorted_through_run():
    """The same holds for run(): the estimate of a shuffled stream is the one of a sorted stream."""
    import neural_mi as nmi
    shuffled, sorted_ = _shuffled_and_sorted(n=300)
    estimates = []
    for x in (shuffled, sorted_):
        r = nmi.run(x, x[::-1], mode='estimate',
                    processing=nmi.Processing(x='spike', x_params={'window_size': 1.0, 'bin_size': 0.1},
                                              y='spike', y_params={'window_size': 1.0, 'bin_size': 0.1}),
                    model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                    training=nmi.Training(n_epochs=1, patience=1),
                    n_workers=1, seed=0, show_progress=False)
        estimates.append(r.mi_estimate)
    assert estimates[0] == estimates[1]


def test_spike_stream_sample_rate_is_an_unknown_setting(spike_data):
    """A spike stream has no sample_rate, so it is reported as every other unknown processor setting."""
    import neural_mi as nmi
    with pytest.raises(ValueError, match="Unknown parameters.*sample_rate"):
        nmi.run(spike_data, spike_data, mode='estimate',
                processing=nmi.Processing(x='spike', x_params={'window_size': 1.0, 'sample_rate': 1000.0}),
                model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                training=nmi.Training(n_epochs=1, patience=1),
                n_workers=1, show_progress=False)


def _spikes_ending_early(seed=0, n_neurons=3, duration=20.0):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.uniform(0, duration * 0.8, 200)) for _ in range(n_neurons)]


def test_binned_spikes_read_n_seconds_like_the_padded_form():
    """With drop_empty_windows=False and n_seconds past the last spike, both forms build the same windows,
    and the windows after the last spike hold zero counts."""
    x, y = _spikes_ending_early(0), _spikes_ending_early(1)
    base = {'window_size': 1.0, 'step_size': 1.0, 'drop_empty_windows': False}
    built = {}
    for form, extra in (('padded', {}), ('binned', {'bin_size': 0.1})):
        p = {**base, **extra, 'n_seconds': 20.0}
        built[form] = create_dataset(x, y, processor_type_x='spike', processor_params_x=p,
                                     processor_type_y='spike', processor_params_y=p)
    assert built['padded'].x_data.shape[0] == 20
    assert built['binned'].x_data.shape[0] == 20
    assert float(built['binned'].x_data[-2:].sum()) == 0.0


def test_binned_spikes_without_n_seconds_end_at_the_last_spike():
    """Without n_seconds the extent is still the last spike, as in the padded form."""
    x, y = _spikes_ending_early(0), _spikes_ending_early(1)
    base = {'window_size': 1.0, 'step_size': 1.0, 'drop_empty_windows': False}
    n = {}
    for form, extra in (('padded', {}), ('binned', {'bin_size': 0.1})):
        p = {**base, **extra}
        n[form] = create_dataset(x, y, processor_type_x='spike', processor_params_x=p,
                                 processor_type_y='spike', processor_params_y=p).x_data.shape[0]
    assert n['binned'] == n['padded'] < 20


# A spike setting that the chosen form does not read
_SPIKE_FORM_SETTINGS = [
    ('max_spikes_per_window', 5, 'bin_size', 0.1),
    ('no_spike_value', -1.0, 'bin_size', 0.1),
    ('exclude_bursty_neurons', True, 'bin_size', 0.1),
    ('burst_threshold_multiplier', 2.0, 'bin_size', 0.1),
    ('normalize_bins', True, None, None),
]
_SETTING_NOT_READ = "Spike processor settings given but not used"


def _setting_warnings(caught):
    return [w for w in caught if _SETTING_NOT_READ in str(w.message)]


def _spike_params(extra, form_key=None, form_value=None):
    p = {'window_size': 1.0, **extra}
    if form_key is not None:
        p['bin_size'] = form_value
    return p


def _create_with(params):
    reset_retention_warnings()
    rng = np.random.default_rng(0)
    x = [np.sort(rng.uniform(0, 20, 100)) for _ in range(3)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        create_dataset(x, x[::-1], processor_type_x='spike', processor_params_x=params,
                       processor_type_y='spike', processor_params_y=params)
    return _setting_warnings(caught)


def _run_with(params):
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = [np.sort(rng.uniform(0, 20, 100)) for _ in range(3)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.run(x, x[::-1], mode='estimate',
                processing=nmi.Processing(x='spike', x_params=params, y='spike', y_params=params),
                model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                training=nmi.Training(n_epochs=1, patience=1),
                n_workers=1, seed=0, show_progress=False)
    return _setting_warnings(caught)


@pytest.mark.parametrize('route', [_create_with, _run_with], ids=['create_dataset', 'run'])
@pytest.mark.parametrize('name,value,reader_key,reader_value', _SPIKE_FORM_SETTINGS,
                         ids=[s[0] for s in _SPIKE_FORM_SETTINGS])
def test_spike_setting_of_the_other_form_is_reported(route, name, value, reader_key, reader_value):
    other_form = {'window_size': 1.0, name: value}
    if name == 'normalize_bins':
        other_form_params = other_form
        reading_params = {**other_form, 'bin_size': 0.1}
    else:
        other_form_params = {**other_form, 'bin_size': 0.1}
        reading_params = other_form
    # Set together with the form that does not read it: reported once, naming the setting and its form.
    got = route(other_form_params)
    assert len(got) == 1
    assert name in str(got[0].message)
    assert ('read only with bin_size' if name == 'normalize_bins' else 'read only without bin_size') in str(got[0].message)
    # Set together with the form that reads it, or not set at all: no warning.
    assert route(reading_params) == []
    assert route({'window_size': 1.0}) == []
    assert route({'window_size': 1.0, 'bin_size': 0.1}) == []
