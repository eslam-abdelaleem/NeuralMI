# The baseline of the test suite

This file records how the test suite ran on the machine of the implementation before the first change of Part 2. Step S-01 of `1_safety_fixes_deletions.md` asks for it. A later step compares its own run with these counts and times.

## The commit, the machine and the versions

Both runs used commit `4b3446f` of the branch `streamlined`. That commit adds the branch to the test workflow and changes no file of the package. The package is therefore the one of commit `1b49b14` (B-25), the last commit that changed it.

| Item | Value |
|---|---|
| Machine | Apple M3 Pro with 12 cores and 36 GB of memory, macOS 27.2.1 |
| Python | 3.13.18 |
| torch | 2.15.0 |
| numpy | 2.5.3 |
| Other packages | The versions of `constraints.txt`, installed with `pip install -c plan/part2/constraints.txt -e ".[test]"`. torchvision 0.29.2 is one of them |
| Environment | `.venv` in the root of the repository. Its Python comes from a conda environment named `py313` that contains Python 3.13.18 and nothing else |

## The two runs

pytest runs the tests on all 12 cores, because `pytest.ini` sets `-n auto`.

| Command | Passed | Skipped | Failed | Time that pytest gives | Time on the clock |
|---|---|---|---|---|---|
| `python -m pytest -q` | 2831 | 2 | 0 | 232 s | 233 s |
| `python -m pytest -m "not slow" -q` | 2809 | 2 | 0 | 210 s | 212 s |

The fast part leaves out the 22 tests that are marked `slow`. The first run of the whole suite in the new environment took longer. It took 334 s by the time of pytest and 647 s on the clock. The two runs of the table came after it.

## The skipped tests

| Test | Why it skips |
|---|---|
| `tests/test_utils.py::test_get_device[cuda]` | The machine has no CUDA device |
| `tests/test_safety.py::test_shift_windows_reaches_every_processor_in_every_mode[mixed-pairwise]` | `mode='pairwise'` pairs the channels of streams of one kind, so the case of streams of mixed kinds does not exist |

## Compared with the machine of the planning

The planning ran the same 2833 tests on 7 Dec 2026, on a cloud machine with four cores and no GPU (`HANDOVER.md`, "What the planning measured"). There 2821 tests passed and 12 were skipped. Ten of those 12 run on this machine. Eight of them test the torchvision encoder. The machine of the planning had no torchvision. The other two test the MPS device of Apple silicon. They are `tests/test_utils.py::test_get_device[mps]` and `tests/test_data_processors.py::TestPipelineInvariants::test_binned_spike_validate_window_coverage_works_on_mps`. This machine has the device. A machine without it skips the two tests. The two remaining skips of the planning are the two tests of the table above.
