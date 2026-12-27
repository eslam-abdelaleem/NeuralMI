# neural_mi/exceptions.py
"""The library's own exceptions and its two warning categories."""

class NeuralMIError(Exception):
    """Base class for all custom exceptions in the neural_mi library."""
    pass

class DataShapeError(NeuralMIError, ValueError):
    """Exception raised when the shape of a signal cannot be read.

    The array can have a wrong number of dimensions, for example. The signals
    can also differ in their number of samples, or a signal can have another
    number of samples than of time stamps.
    """
    pass

class InsufficientDataError(NeuralMIError, ValueError):
    """Exception raised when there is too little data for the request.

    The signals leave the call too few samples, windows or rows. A recording
    can be shorter than one window, for example, or have fewer rows than the
    estimator needs. The rigorous correction leaves a chunk with too few rows
    out of its fit. It raises the exception when no rung of its ladder has a
    value.
    """
    pass

class TrainingError(NeuralMIError):
    """Exception raised for critical errors that occur during model training.

    The training of a network cannot continue, for example because its held-out
    MI was NaN for ``Training(max_nan_epochs=...)`` epochs in a row.
    """
    pass


class TrainingFailedWarning(UserWarning):
    """A network of the call failed to train, and the call went on with its other networks.

    The result records the network as failed: its ``train_mi`` is NaN and ``training_error`` gives the message of
    the error. Each warning names one network by the labels that tell it apart within the call. Every such warning
    is therefore shown, also when two differ only in the numbers of their labels (neural_mi/repeats.py). Filter it
    with ``warnings.filterwarnings('ignore', category=nmi.TrainingFailedWarning)``.
    """
    # The grouping of repeated warnings shows every warning of this category (neural_mi/repeats.py).
    each_shown = True


class DifferenceWarning(UserWarning):
    """A quantity combined from several MI estimates cannot be read as it stands.

    Raised for a conditional MI or transfer entropy that came out negative, for
    interaction information whose components are in an impossible order, for a
    combined value with a large error-amplification factor, for repeats that are
    left out because a term has no value and for a term that learned
    nothing and enters as 0. Filter it with
    ``warnings.filterwarnings('ignore', category=nmi.DifferenceWarning)``.
    """
