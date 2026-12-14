# Contributing to NeuralMI

Bug reports, feature requests and pull requests are all welcome. The [code of conduct](https://github.com/eslam-abdelaleem/NeuralMI/blob/main/CODE_OF_CONDUCT.md) applies to everyone who takes part.

## Reporting a problem

Open an issue on the [issue tracker](https://github.com/eslam-abdelaleem/NeuralMI/issues). In the bug form, give the function, the call, the data shapes, and `result.summary()` with `result.repeats`. Report a security problem privately, as [`SECURITY.md`](https://github.com/eslam-abdelaleem/NeuralMI/blob/main/SECURITY.md) explains.

## Development setup

Fork and clone the repository and work on a branch in a virtual environment:

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -e ".[dev]"
```

The dev extra installs the optional parts: the test tools, the plotting, vision and tutorial packages, and the docs toolchain. Building the docs also needs pandoc from your system's package manager. Source changes take effect without reinstalling.

## Before a pull request

Run the whole suite with `pytest`. [`TESTING.md`](https://github.com/eslam-abdelaleem/NeuralMI/blob/main/reference/TESTING.md) lists the faster and serial variants, maps every test file to what it covers, and shows where to look when something breaks.


## Code style

Follow PEP 8, use descriptive names, comment the parts that are genuinely subtle, and keep functions small enough to test one at a time. Public functions have type hints and NumPy-format docstrings. A warning passes `stacklevel=user_stacklevel()` from `neural_mi.messages` so that it names the line in the caller's code that led to it. `tests/test_end_to_end.py` fails on a hardcoded level.

## Pull request process

1. Branch: `git checkout -b feature/my-new-feature`
2. Make the change with tests and commit it with a clear message.
3. Check that `pytest` passes and that `pytest --cov=neural_mi` shows no lower total.
4. Push to your fork: `git push origin feature/my-new-feature`
5. Open a pull request against `dev`, describing what changed and linking any related issue.

## Notes

A change to a setting, a default or a warning also needs a change to the reference pages. [`PARAMETERS.md`](https://github.com/eslam-abdelaleem/NeuralMI/blob/main/reference/PARAMETERS.md) lists every setting. [`MESSAGES.md`](https://github.com/eslam-abdelaleem/NeuralMI/blob/main/reference/MESSAGES.md) lists every warning. `tests/test_docs_drift.py` fails until both match the code. [`INTERNALS.md`](https://github.com/eslam-abdelaleem/NeuralMI/blob/main/reference/INTERNALS.md) has the map of the code and the steps for adding a quantity, an estimator, an encoder, a processor or a measurement.

The docs site has no text of its own for the reference pages or the README's install steps and quickstart. Edit the originals that the stubs in `docs/source/` include. The figures in the README and on the site come from `docs/figures/readme_figures.ipynb`. The notebook also runs the README quickstart and the code in `reference/ANATOMY.md` and fails when either has drifted. Rerun it after a change that could move a figure or a printed number.
