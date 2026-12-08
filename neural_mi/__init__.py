# Expose the main run function and other key components at the top level
__version__ = "1.0.0"

# Silence tqdm's "IProgress not found" warning, which a notebook without
# ipywidgets raises when tqdm.auto is imported. tqdm then falls back to its text
# bar, which works. The warning is tqdm's own category, not a UserWarning.
import warnings as _warnings
from tqdm import TqdmWarning as _TqdmWarning
_warnings.filterwarnings("ignore", message="IProgress not found", category=_TqdmWarning)

from .engine import run
from .config import (
    Model, Training, Split, Estimator, Output, Processing, Preprocessing,
    Rigorous, Permutation, Precision, Lag, Transfer, Dimensionality, Conditional,
    Interaction, Pairwise,
)
from neural_mi.messages import logger, set_verbosity
from neural_mi.repeats import grouped_warnings
from .results import Results
from .exceptions import (NeuralMIError, DataShapeError, InsufficientDataError, TrainingError,
                         TrainingFailedWarning, CombinationWarning)
from .models.io import extract_embeddings
from .quantities import (
    mi, conditional_mi, active_information_storage, predictive_information, instantaneous_mi,
    cross_predictive_information, block_mi, transfer_entropy,
    conditional_transfer_entropy,
    interaction_information, mi_rate, instantaneous_exchange,
    directed_information_rate, offset_quantity,
)
from . import data
from . import generators
from . import preprocessing
from . import estimators
from . import models
from . import results
from . import validation
from . import visualize


__all__ = [
    'run',
    'Model', 'Training', 'Split', 'Estimator', 'Output', 'Processing', 'Preprocessing',
    'Rigorous', 'Permutation', 'Precision', 'Lag', 'Transfer', 'Dimensionality', 'Conditional',
    'Interaction', 'Pairwise',
    'Results',
    'logger',
    'set_verbosity',
    'grouped_warnings',
    'NeuralMIError',
    'DataShapeError',
    'InsufficientDataError',
    'TrainingError',
    'TrainingFailedWarning',
    'CombinationWarning',
    'extract_embeddings',
    'mi', 'conditional_mi', 'active_information_storage', 'predictive_information', 'instantaneous_mi',
    'cross_predictive_information', 'block_mi', 'transfer_entropy',
    'conditional_transfer_entropy',
    'interaction_information', 'mi_rate', 'instantaneous_exchange',
    'directed_information_rate', 'offset_quantity',
    'data',
    'generators',
    'preprocessing',
    'estimators',
    'models',
    'results',
    'validation',
    'visualize',
]