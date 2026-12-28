"""What a call does with the labels of a categorical signal of each kind.

A signal of 600 labels has three states. The labels name the states by integers, by words, by dates and by other values.
The script gives each kind of labels to nmi.mi with the Gaussian estimator and to create_dataset. It prints the estimate
in bits and the shape of the rows, or the error of the call.

Run it from the root of the repository:
    python plan/part2/established/audit_before_release_probes/labels_that_are_words.py

OUTPUT BEFORE THE STEP F-108
integers 0, 1, 2
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
an array of words
   nmi.mi: TypeError: `x` must contain numeric data and holds type <U5.
   create_dataset: (600, 1, 3)
words as objects
   nmi.mi: TypeError: `x` must contain numeric data and holds type object.
   create_dataset: (600, 1, 3)
a list of words
   nmi.mi: TypeError: `x` must contain numeric data and holds type <U5.
   create_dataset: (600, 1, 3)
a series of words
   nmi.mi: TypeError: `x` must contain numeric data and holds type object.
   create_dataset: (600, 1, 3)
a series of categories
   nmi.mi: TypeError: `x` must contain numeric data and holds type object.
   create_dataset: (600, 1, 3)
bytes
   nmi.mi: TypeError: `x` must contain numeric data and holds type |S5.
   create_dataset: (600, 1, 3)
words that spell numbers
   nmi.mi: TypeError: `x` must contain numeric data and holds type <U2.
   create_dataset: (600, 1, 3)
dates
   nmi.mi: TypeError: `x` must contain numeric data and holds type datetime64[D].
   create_dataset: (600, 1, 3)
dates of Python
   nmi.mi: TypeError: `x` must contain numeric data and holds type object.
   create_dataset: (600, 1, 3)
durations
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
floats
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
complex numbers
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
words and None
   nmi.mi: TypeError: `x` must contain numeric data and holds type object.
   create_dataset: TypeError: `x` must contain numeric data and holds type object.
a series with a missing word
   nmi.mi: TypeError: `x` must contain numeric data and holds type object.
   create_dataset: TypeError: `x` must contain numeric data and holds type object.
floats and NaN
   nmi.mi: ValueError: `x` holds 189 values that are NaN or infinite, in channel 0
   create_dataset: ValueError: `x` holds 189 values that are NaN or infinite, in channel 0
dates and NaT
   nmi.mi: TypeError: `x` must contain numeric data and holds type datetime64[D].
   create_dataset: (600, 1, 3)
words and a number
   nmi.mi: TypeError: `x` must contain numeric data and holds type object.
   create_dataset: TypeError: `x` must contain numeric data and holds type object.
numbers and text
   nmi.mi: TypeError: `x` must contain numeric data and holds type object.
   create_dataset: TypeError: '<' not supported between instances of 'str' and 'float'
dicts
   nmi.mi: TypeError: `x` must contain numeric data and holds type object.
   create_dataset: TypeError: `x` must contain numeric data and holds type object.
OUTPUT AFTER THE STEP F-108
integers 0, 1, 2
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
an array of words
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
words as objects
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
a list of words
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
a series of words
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
a series of categories
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
bytes
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
words that spell numbers
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
dates
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
dates of Python
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
durations
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
floats
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
complex numbers
   nmi.mi: 0.6100
   create_dataset: (600, 1, 3)
words and None
   nmi.mi: ValueError: `x` holds 189 values that are NaN or infinite, in channel 0
   create_dataset: ValueError: `x` holds 189 values that are NaN or infinite, in channel 0
a series with a missing word
   nmi.mi: ValueError: `x` holds 189 values that are NaN or infinite, in channel 0
   create_dataset: ValueError: `x` holds 189 values that are NaN or infinite, in channel 0
floats and NaN
   nmi.mi: ValueError: `x` holds 189 values that are NaN or infinite, in channel 0
   create_dataset: ValueError: `x` holds 189 values that are NaN or infinite, in channel 0
dates and NaT
   nmi.mi: ValueError: `x` holds 189 values that are NaN or infinite, in channel 0
   create_dataset: ValueError: `x` holds 189 values that are NaN or infinite, in channel 0
words and a number
   nmi.mi: TypeError: The labels of `x` cannot be sorted. The library numbers labels that are no integers in sorted order, so they must all be numbers, all be words or all be dates. They are of the types int and str.
   create_dataset: TypeError: The labels of `x` cannot be sorted. The library numbers labels that are no integers in sorted order, so they must all be numbers, all be words or all be dates. They are of the types int and str.
numbers and text
   nmi.mi: TypeError: The labels of `x` cannot be sorted. The library numbers labels that are no integers in sorted order, so they must all be numbers, all be words or all be dates. They are of the types float, int and str.
   create_dataset: TypeError: The labels of `x` cannot be sorted. The library numbers labels that are no integers in sorted order, so they must all be numbers, all be words or all be dates. They are of the types float, int and str.
dicts
   nmi.mi: TypeError: The labels of `x` cannot be sorted. The library numbers labels that are no integers in sorted order, so they must all be numbers, all be words or all be dates. They are of the type dict.
   create_dataset: TypeError: The labels of `x` cannot be sorted. The library numbers labels that are no integers in sorted order, so they must all be numbers, all be words or all be dates. They are of the type dict.
"""
import datetime
import warnings

import numpy as np
import pandas as pd

import neural_mi as nmi

warnings.simplefilter('ignore')
nmi.set_verbosity('error')
N = 600
RNG = np.random.default_rng(0)
STATE = RNG.integers(0, 3, N)
RESPONSE = np.array([0.0, 1.0, 2.5])[STATE][:, None] + RNG.normal(size=(N, 1))
WORDS = np.array(['groom', 'rest', 'run'])[STATE]


def objects(*values):
    return np.array(values, dtype=object)[STATE]


LABELS = {
    'integers 0, 1, 2': STATE,
    'an array of words': WORDS,
    'words as objects': WORDS.astype(object),
    'a list of words': WORDS.tolist(),
    'a series of words': pd.Series(WORDS),
    'a series of categories': pd.Series(WORDS, dtype='category'),
    'bytes': WORDS.astype(bytes),
    'words that spell numbers': np.array(['1', '2', '10'])[STATE],
    'dates': np.datetime64('2026-01-01') + STATE.astype('timedelta64[D]'),
    'dates of Python': objects(*(datetime.date(2026, 1, day) for day in (1, 2, 3))),
    'durations': STATE.astype('timedelta64[s]'),
    'floats': STATE.astype(float),
    'complex numbers': STATE + 1j,
    'words and None': objects('groom', None, 'run'),
    'a series with a missing word': pd.Series(WORDS).where(STATE != 1),
    'floats and NaN': np.array([0.0, np.nan, 2.0])[STATE],
    'dates and NaT': np.array(['2026-01-01', 'NaT', '2026-01-03'], dtype='datetime64[D]')[STATE],
    'words and a number': objects('groom', 'rest', 3),
    'numbers and text': objects(0, '1', 2.0),
    'dicts': objects({'a': 1}, {'a': 2}, {'a': 3}),
}


def said(call):
    try:
        return str(call())
    except Exception as error:
        return f'{type(error).__name__}: {str(error).split(". Remove")[0]}'


if __name__ == '__main__':
    for name, labels in LABELS.items():
        estimate = said(lambda: f'''{nmi.mi(nmi.Categorical(labels), nmi.Continuous(RESPONSE), window_size=1, seed=0,
                                            estimator=nmi.Estimator('gaussian'), show_progress=False).estimate:.4f}''')
        rows = said(lambda: tuple(nmi.data.create_dataset(nmi.Categorical(labels), window_size=1).x_data.shape))
        print(f'{name}\n   nmi.mi: {estimate}\n   create_dataset: {rows}')
