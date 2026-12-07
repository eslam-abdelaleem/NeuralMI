"""Whether a named direction works for the quantities that need one, and how large the change is.

Run it with `python plan/part2/established/named_direction.py`. It takes a few seconds and trains
nothing.

The script is behind point 10 of `plan/part2/README.md` ("The eighteenth answer"). On 7 Dec 2026 the
owner asked to see whether a direction that the call names works, and how large the change is. The
precedent is the decision of 3 Dec 2026 on `given=`. A signal whose role differs from the role of
the others is passed by a required keyword, so that the order of the arrays cannot be mixed up.

The script does three things.

1. It lists the functions of two signals with their definition, and says for each whether its value
   changes when the two signals change places. The definitions are the ones of the docstrings in
   `neural_mi/quantities.py`. It also checks how a lag depends on the order of the two signals.
2. It builds the form with the two required keywords `source` and `target` for the four functions
   whose value depends on the order, and binds every kind of call that the plan has decided: two
   signals, both directions, a conditioning signal, one recording with `pairwise`, a list of pairs,
   and a description that travels with the signal. It also checks that each wrong call stops with a
   message that shows the form to write.
3. It counts what the change touches in the tests, the tutorials and the pages of today.

Since the rewrite of `call_forms.py` on 7 Dec 2026 that file contains the form with the two roles.
`both` binds each call of part 2 here and there. The two files accept the same calls and write the
same messages.

The output of the run of 7 Dec 2026, at commit fd39886:

1. The functions of two signals.
  mi                             I(X; Y)                                        the same in both orders
  conditional_mi                 I(X; Y | W)                                    the same in both orders
  instantaneous_exchange         I(X_0; Y_0 | X_past, Y_past)                   the same in both orders
  interaction_information        I(X, W; Y) - I(X; Y) - I(W; Y)                 the same in every order
  transfer_entropy               I(Y_0; X_past | Y_past)                        depends on the order
  conditional_transfer_entropy   I(Y_0; X_past | Y_past, W_past)                depends on the order
  directed_information_rate      I(X_past, X_0; Y_0 | Y_past)                   depends on the order
  cross_predictive_information   I(X_past; Y_fut)                               depends on the order
  mi_rate                        I(X_all; Y_0 | Y_past)                         two unequal windows, no direction
  4 functions need a direction.
  a lag has a sign: mi(x, y, lag=5) and mi(y, x, lag=-5) read the same pairs of rows
2. The form with `source` and `target`.
  18 calls bind as intended, and 9 wrong calls stop with a message.
  transfer_entropy(a, b, history_window=5)
      TypeError: transfer_entropy() takes its two signals by name, because its value depends on their order. Write transfer_entropy(source=..., target=..., history_window=...).
  transfer_entropy(a, history_window=5)
      TypeError: transfer_entropy() needs `source` and `target`. With one recording, pairwise=True estimates every pair of its channels.
  transfer_entropy(source=a, history_window=5)
      TypeError: transfer_entropy() needs `source` and `target`. It got `source` alone.
  directed_information_rate(a, b, history_window=5)
      TypeError: directed_information_rate() takes its two signals by name, because its value depends on their order. Write directed_information_rate(source=..., target=..., history_window=...).
3. The size in the tests, the tutorials and the pages of today.
  calls of the four functions: 63 (transfer_entropy 36, conditional_transfer_entropy 8, directed_information_rate 9, cross_predictive_information 10)
  calls of run(..., mode='transfer'), the same quantity: 31
  all 94 calls pass their signals by position, so each gets the two names
  64 of the 94 calls change in phase A without a named direction as well (a mode, a third signal, a window by position or a renamed keyword)
  settings of nmi.Model or nmi.Training with a side (`_x`, `_y`) that these calls set: none
  keys of a result that carry the side of a signal: 7 after the renaming of phase N
  lines of neural_mi/ that print or describe a direction as X to Y: 29 in 5 files
  the code of today already names the two roles: te_spec(..., source='x', target='y') in analysis/transfer.py
"""
import ast
import collections
import contextlib
import inspect
import io
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
with contextlib.redirect_stdout(io.StringIO()):
    import call_forms as cf

# ----------------------------------------------------------------------------------------------
# 1. Which functions need a direction
# ----------------------------------------------------------------------------------------------

# The definition of each function of two signals, from its docstring in neural_mi/quantities.py, and
# whether the value changes when the two signals change places.
TWO_SIGNALS = [
    ('mi', 'I(X; Y)', 'the same in both orders'),
    ('conditional_mi', 'I(X; Y | W)', 'the same in both orders'),
    ('instantaneous_exchange', 'I(X_0; Y_0 | X_past, Y_past)', 'the same in both orders'),
    ('interaction_information', 'I(X, W; Y) - I(X; Y) - I(W; Y)', 'the same in every order'),
    ('transfer_entropy', 'I(Y_0; X_past | Y_past)', 'depends on the order'),
    ('conditional_transfer_entropy', 'I(Y_0; X_past | Y_past, W_past)', 'depends on the order'),
    ('directed_information_rate', 'I(X_past, X_0; Y_0 | Y_past)', 'depends on the order'),
    ('cross_predictive_information', 'I(X_past; Y_fut)', 'depends on the order'),
    ('mi_rate', 'I(X_all; Y_0 | Y_past)', 'two unequal windows, no direction'),
]
DIRECTED = tuple(name for name, _, order in TWO_SIGNALS if order == 'depends on the order')


def lag_and_order() -> bool:
    """Whether a lag of 5 for (x, y) and a lag of -5 for (y, x) read the same pairs of rows.

    `mi` and `conditional_mi` take a lag. With a lag their value changes when the two signals change
    places. The sign of the lag carries this direction, so the call needs no name for it."""
    import warnings

    import numpy as np

    sys.path.insert(0, str(ROOT))
    from neural_mi.utils import _shift_data

    t = np.arange(100, dtype=float)[:, None]
    x, y = t.copy(), 1000 + t
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')        # the units of a lag without a sample rate
        x_a, y_a = _shift_data(x, y, 5, 'continuous', 'continuous')
        y_b, x_b = _shift_data(y, x, -5, 'continuous', 'continuous')
    assert (x_a[0, 0], y_a[0, 0]) == (0.0, 1005.0), (x_a[0, 0], y_a[0, 0])   # X with the future of Y
    return bool(np.array_equal(x_a, x_b) and np.array_equal(y_a, y_b))

# ----------------------------------------------------------------------------------------------
# 2. The form with `source` and `target`
# ----------------------------------------------------------------------------------------------

# The arguments of each function after the two roles. They are the ones of `OWN` in call_forms.py
# without the signals. One recording is passed alone, as in `mi(x, pairwise=True)`.
REST = {
    'transfer_entropy': "history_window, future_window=1, both_directions=False, stride=1, lag=0, "
                        "pairwise=False",
    'conditional_transfer_entropy': "given, history_window, future_window=1, both_directions=False, "
                                    "stride=1, lag=0, pairwise=False",
    'directed_information_rate': "history_window, stride=1",
    'cross_predictive_information': "history_window, future_window=None, stride=1",
}
for _name in DIRECTED:      # the arguments beside the signals are the decided ones
    _decided = [p for p in cf.SIGNATURES[_name].parameters if p not in ('x', 'source', 'target')]
    _own = [p.strip().split('=')[0] for p in REST[_name].split(',')]
    assert _decided[:len(_own)] == _own, (_name, _own, _decided[:len(_own)])


def bind(name: str, *signals, source=None, target=None, **rest) -> dict:
    """What a call of a function with a direction measures, or the error of a wrong call."""
    inspect.signature(eval(f"lambda *, {REST[name]}: None")).bind(**rest)
    pairwise = rest.get('pairwise', False)
    takes_pairwise = 'pairwise' in REST[name]
    required = [p.strip() for p in REST[name].split(',') if '=' not in p]
    written = f"Write {name}(source=..., target=..., {', '.join(f'{p}=...' for p in required)})."
    if len(signals) >= 2:
        raise TypeError(f"{name}() takes its two signals by name, because its value depends on their "
                        f"order. {written}")
    if signals and (source is not None or target is not None):
        raise TypeError(f"{name}() takes two signals as `source` and `target`, or one recording alone "
                        f"with pairwise. It got both forms.")
    if signals:
        if not takes_pairwise:
            raise TypeError(f"{name}() takes its two signals by name. {written}")
        if pairwise is False:
            raise TypeError(f"{name}() needs `source` and `target`. With one recording, pairwise=True "
                            f"estimates every pair of its channels.")
        pairs = 'each pair once, from the lower channel to the higher' if pairwise is True else \
            f"the pairs {pairwise}, each from its first channel to its second"
        return {'signals': 'one recording', 'pairs': pairs, 'both': rest.get('both_directions', False)}
    if source is None or target is None:
        got = 'neither' if source is None and target is None else \
            '`source` alone' if target is None else '`target` alone'
        raise TypeError(f"{name}() needs `source` and `target`. It got {got}.")
    return {'signals': 'source and target', 'source': source, 'target': target,
            'pairs': None if not pairwise else 'every channel of the source to every channel of the target',
            'both': rest.get('both_directions', False)}


class Signal:
    """A stand-in for a described signal of shape C, as in nmi.Spikes(spike_times, bin_size=0.01)."""
    def __init__(self, kind, data, **settings):
        self.kind, self.data, self.settings = kind, data, settings


def both(name: str, *signals, **rest) -> dict:
    """Bind a call here and with `call` of call_forms.py. Since 7 Dec 2026 that file contains the
    form with the two roles, so the two must accept the same calls and write the same messages."""
    try:
        cf.call(name, *signals, **rest)
        theirs = None
    except TypeError as error:
        theirs = str(error)
    try:
        ours = bind(name, *signals, **rest)
    except TypeError as error:
        # Python words a missing argument itself, so only the messages of the two files are compared.
        assert theirs is not None and (theirs == str(error) or 'missing' in str(error)), (theirs, str(error))
        raise
    assert theirs is None, theirs
    return ours


def test_forms() -> tuple:
    a, b, w, rec = 'a', 'b', 'w', 'recording'
    te = lambda *s, **k: both('transfer_entropy', *s, **k)
    cte = lambda *s, **k: both('conditional_transfer_entropy', *s, **k)
    dirate = lambda *s, **k: both('directed_information_rate', *s, **k)
    cpi = lambda *s, **k: both('cross_predictive_information', *s, **k)
    spikes_a, spikes_b = Signal('spikes', a, bin_size=0.01), Signal('spikes', b, bin_size=0.01)

    good = [
        # two signals
        (te(source=a, target=b, history_window=5), dict(source=a, target=b, both=False)),
        (te(target=b, source=a, history_window=5), dict(source=a, target=b)),
        (te(source=b, target=a, history_window=5), dict(source=b, target=a)),
        (te(source=a, target=b, history_window=5, future_window=2, stride=2, lag=3), dict(source=a)),
        (te(source=a, target=b, history_window=[2, 5, 10]), dict(source=a, target=b)),
        # both directions
        (te(source=a, target=b, history_window=5, both_directions=True), dict(both=True)),
        # a conditioning signal
        (cte(source=a, target=b, given=w, history_window=5), dict(source=a, target=b)),
        (cte(source=a, target=b, given=w, history_window=5, both_directions=True), dict(both=True)),
        # one recording with pairwise, as decided in the fourteenth answer
        (te(rec, history_window=5, pairwise=True),
         dict(signals='one recording', pairs='each pair once, from the lower channel to the higher')),
        (te(rec, history_window=5, pairwise=True, both_directions=True), dict(both=True)),
        (te(rec, history_window=5, pairwise=[(3, 0)]),
         dict(pairs='the pairs [(3, 0)], each from its first channel to its second')),
        (cte(rec, given=w, history_window=5, pairwise=True), dict(signals='one recording')),
        # pairs between the channels of two signals
        (te(source=a, target=b, history_window=5, pairwise=True),
         dict(pairs='every channel of the source to every channel of the target')),
        # the other two functions
        (dirate(source=a, target=b, history_window=5), dict(source=a, target=b)),
        (dirate(source=a, target=b, history_window=[2, 5]), dict(source=a)),
        (cpi(source=a, target=b, history_window=5), dict(source=a, target=b)),
        (cpi(source=a, target=b, history_window=5, future_window=3), dict(target=b)),
        # the description travels with the signal (shape C)
        (te(source=spikes_a, target=spikes_b, history_window=5), dict(source=spikes_a, target=spikes_b)),
    ]
    for got, expected in good:
        for key, value in expected.items():
            assert got[key] == value, (got, key, value)

    wrong = [
        ("transfer_entropy(a, b, history_window=5)", lambda: te(a, b, history_window=5)),
        ("transfer_entropy(a, history_window=5)", lambda: te(a, history_window=5)),
        ("transfer_entropy(source=a, history_window=5)", lambda: te(source=a, history_window=5)),
        ("transfer_entropy(target=b, history_window=5)", lambda: te(target=b, history_window=5)),
        ("transfer_entropy(history_window=5)", lambda: te(history_window=5)),
        ("transfer_entropy(rec, source=a, target=b, history_window=5, pairwise=True)",
         lambda: te(rec, source=a, target=b, history_window=5, pairwise=True)),
        ("conditional_transfer_entropy(a, b, w, history_window=5)", lambda: cte(a, b, w, history_window=5)),
        ("directed_information_rate(a, b, history_window=5)", lambda: dirate(a, b, history_window=5)),
        ("cross_predictive_information(rec, history_window=5)", lambda: cpi(rec, history_window=5)),
    ]
    messages = []
    for text, call in wrong:
        try:
            call()
        except TypeError as error:
            messages.append((text, str(error)))
        else:
            raise AssertionError(f"{text} did not stop")
    return len(good), messages


# ----------------------------------------------------------------------------------------------
# 3. The size
# ----------------------------------------------------------------------------------------------

SIDED_TODAY = ('embedding_model_y', 'embedding_dim_y', 'hidden_dim_y', 'n_layers_y', 'custom_embedding_cls_y',
               'decoder_lambda_x', 'decoder_lambda_y', 'decoder_output_activation_x',
               'decoder_output_activation_y', 'augmentation_params_x', 'augmentation_params_y')
# The keys of a result of transfer entropy that carry the side of a signal, as `names.md` writes them
# after the renaming ("Keys of a quantity that combines several terms"), with the key of today.
SIDED_KEYS = {'estimate_yx': 'te_yx', 'estimate_yx_raw': 'te_yx_raw',
              'error_amplification_yx': 'amplification_factor_yx',
              'mi_xypast_yfuture': 'i_xypast_yfuture', 'mi_ypast_yfuture': 'i_ypast_yfuture',
              'mi_yxpast_xfuture': 'i_yxpast_xfuture', 'mi_xpast_xfuture': 'i_xpast_xfuture'}
# The keywords of today that phase A renames in a call of these functions.
RENAMED_BY_PHASE_A = ('k', 'h', 'future_k', 'prediction_horizon', 'bidirectional', 'w_data')


def size() -> dict:
    calls, transfer_mode, by_position, rewritten, sided = collections.Counter(), 0, 0, 0, collections.Counter()
    for path, text in cf._sources():
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        names = cf._assigned_once(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = cf._called(node)
            is_mode = name == 'run' and any(
                k.arg == 'mode' and isinstance(k.value, ast.Constant) and k.value.value == 'transfer'
                for k in node.keywords)
            if name not in DIRECTED and not is_mode:
                continue
            if is_mode:
                transfer_mode += 1
            else:
                calls[name] += 1
            keywords = {k.arg for k in node.keywords}
            if node.args and not keywords & {'x_data', 'y_data'}:
                by_position += 1
            # What phase A changes in the call without a named direction: a mode becomes a function, a
            # third signal becomes `given=`, a window that is passed by position is written by name, and
            # a keyword is renamed. A call that only moves settings into a group is not counted here.
            if is_mode or len(node.args) > 2 or keywords & set(RENAMED_BY_PHASE_A):
                rewritten += 1
            whole = [ast.unparse(node)]
            for k in node.keywords:
                if isinstance(k.value, ast.Name) and k.value.id in names:
                    whole.append(ast.unparse(names[k.value.id]))
            for s in SIDED_TODAY:
                if any(s in part for part in whole):
                    sided[s] += 1
    package = sorted((ROOT / 'neural_mi').rglob('*.py'))
    arrow = re.compile(r"X\s*(→|->)\s*Y|Y\s*(→|->)\s*X")
    lines = {p: sum(bool(arrow.search(line)) for line in p.read_text().splitlines()) for p in package}
    code = ' '.join(p.read_text() for p in package)
    for key in SIDED_KEYS.values():
        assert f"'{key}'" in code, key
    te_spec = (ROOT / 'neural_mi/analysis/transfer.py').read_text()
    assert "source: str = 'x'" in te_spec and "target: str = 'y'" in te_spec
    return dict(calls=calls, transfer_mode=transfer_mode, by_position=by_position, rewritten=rewritten,
                sided=sided, arrow_lines=sum(lines.values()), arrow_files=sum(n > 0 for n in lines.values()))


def main():
    print("1. The functions of two signals.")
    for name, definition, order in TWO_SIGNALS:
        print(f"  {name:<30} {definition:<46} {order}")
    print(f"  {len(DIRECTED)} functions need a direction.")
    assert lag_and_order()
    print("  a lag has a sign: mi(x, y, lag=5) and mi(y, x, lag=-5) read the same pairs of rows")

    print("2. The form with `source` and `target`.")
    n_good, messages = test_forms()
    print(f"  {n_good} calls bind as intended, and {len(messages)} wrong calls stop with a message.")
    for text, message in messages:
        if text in ("transfer_entropy(a, b, history_window=5)", "transfer_entropy(a, history_window=5)",
                    "transfer_entropy(source=a, history_window=5)",
                    "directed_information_rate(a, b, history_window=5)"):
            print(f"  {text}\n      TypeError: {message}")

    print("3. The size in the tests, the tutorials and the pages of today.")
    s = size()
    n = sum(s['calls'].values())
    total = n + s['transfer_mode']
    print(f"  calls of the four functions: {n} ({', '.join(f'{k} {s['calls'][k]}' for k in DIRECTED)})")
    print(f"  calls of run(..., mode='transfer'), the same quantity: {s['transfer_mode']}")
    assert s['by_position'] == total
    print(f"  all {total} calls pass their signals by position, so each gets the two names")
    print(f"  {s['rewritten']} of the {total} calls change in phase A without a named direction as well "
          f"(a mode, a third signal, a window by position or a renamed keyword)")
    print(f"  settings of nmi.Model or nmi.Training with a side (`_x`, `_y`) that these calls set: "
          f"{dict(s['sided']) or 'none'}")
    print(f"  keys of a result that carry the side of a signal: {len(SIDED_KEYS)} after the renaming of phase N")
    print(f"  lines of neural_mi/ that print or describe a direction as X to Y: {s['arrow_lines']} "
          f"in {s['arrow_files']} files")
    print("  the code of today already names the two roles: te_spec(..., source='x', target='y') "
          "in analysis/transfer.py")


if __name__ == '__main__':
    main()
