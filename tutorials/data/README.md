# The data of tutorial 04

Tutorial 04 loads two sessions recorded in the hippocampus of one rat, `hippocampus_linear.npz` and `hippocampus_circular.npz`. Both are a subset of the data set hc-11 of CRCNS (https://crcns.org/data-sets/hc/hc-11), recorded by Grosmark and Buzsáki (2016). In each session the rat runs on a maze while silicon probes record its neurons and a camera tracks its position.

## Loading a session

Each file is a NumPy archive that loads without pickle. The spike times of all neurons are stored one after another, together with the number of spikes of each neuron. The loader of tutorial 04 rebuilds one array of spike times per neuron:

```python
import numpy as np

def load_session(path):
    with np.load(path, allow_pickle=False) as f:
        d = {key: f[key].item() if f[key].ndim == 0 else f[key] for key in f.files}
    for kind in ('spikes_real', 'spikes_reindexed'):
        d[kind] = np.split(d.pop(f'{kind}_times'), np.cumsum(d.pop(f'{kind}_counts'))[:-1])
    return d

session = load_session('hippocampus_linear.npz')
```

| Key | What it holds |
|---|---|
| `spikes_real` | The spike times of each neuron in seconds from the start of the maze epoch |
| `spikes_reindexed` | The same spikes on an axis that leaves out the stretches without tracking (see below) |
| `pos_1d` | The linearised position in metres at each tracked frame |
| `directions` | The direction of running at each tracked frame: 0 for rightward and 1 for leftward |
| `pos_times_real`, `pos_times_reindexed` | The time of each tracked frame on the two axes |
| `maze_duration`, `n_seconds_reindexed` | The length of the two axes in seconds |
| `median_dt` | The median interval between two tracked frames in seconds |
| `neuron_ids`, `n_neurons`, `n_valid_frames` | The IDs of the neurons in hc-11, their number and the number of tracked frames |

## The sessions

| File | Session of hc-11 | Maze | Neurons | Maze epoch | Tracked frames |
|---|---|---|---|---|---|
| `hippocampus_linear.npz` | `Achilles_10252013` | a linear track of 1.6 m | 120 | 2067.5 s | 10,336 |
| `hippocampus_circular.npz` | `Achilles_11012013` | a circular track | 92 | 2674.1 s | 61,061 |

## How the subset was made

A loader of the authors read the file `<session>_sessInfo.mat` of each session and kept the following.

1. The maze epoch. The spikes and the frames of the tracker between the start and the end of `MazeEpoch` are kept, with their times counted from the start. The epochs before and after the maze (PRE and POST in hc-11) are left out.
2. The pyramidal cells. A neuron is kept when its ID is in `PyrIDs`. The neurons are in the order of their IDs.
3. The tracked frames. A frame is kept when the tracker gave a position (`OneDLocation` is no NaN). No threshold of speed was applied.
4. The direction of running. It is the sign of the velocity of the position, smoothed with a Gaussian with a standard deviation of 2 frames.
5. The second time axis. The kept frames are placed one after another at intervals of `median_dt`. A spike moves with its nearest kept frame and keeps its offset from it. A spike more than half an interval from every kept frame is left out of `spikes_reindexed`.

## How to cite the data

A publication that uses these data cites the paper and the data set, as CRCNS asks.

- Grosmark, A.D., and Buzsáki, G. (2016). Diversity in neural firing dynamics supports both rigid and learned hippocampal sequences. Science 351, 1440–1443. https://doi.org/10.1126/science.aad1935
- Grosmark, A.D., Long J. and Buzsáki, G. (2016); Recordings from hippocampal area CA1, PRE, during and POST novel spatial learning. CRCNS.org. http://dx.doi.org/10.6080/K0862DC5
