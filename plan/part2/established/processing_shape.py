"""How the `Processing` objects of the tests, the tutorials and the pages describe their streams.

Every stream of one call is put on one grid, with one window and one step (`one_grid`,
data/handler.py:715-750). `window_size` and `step_size` are still keys of the settings of each
stream (`x_params`, `y_params`, `w_params`). This script counts how the objects of today write
them. It reads the sources with the parser of `plan/part2/call_forms.py` and runs no call.

Result on 4 Dec 2026 (commit 146f6e7):

    Processing objects: 128 (tests 120, reference pages 5, tutorials 3)
      the parser reads the stream settings of 111 and cannot read 17
      streams that name window_size: x and y 57, x only 33, x and w 10, x, y and w 7, none 4
      two or more streams name it in 74 objects: 73 times with one value, once with two
      the settings of y or w beside the settings of x: a copy of them 76 times, another dict 10 times
      objects whose streams set only window_size and step_size: 82
      objects with another stream setting: 29
        sample_rate 24, bin_size 12, drop_empty_windows 6, encoding 3, n_seconds 2, nonsense 1,
        no_spike_value 1, invalid_param 1

The one object with two values of `window_size` is the test that such a call is refused
(tests/test_known_answers.py:134-141). So the window and the step are written once for each
stream and are one setting of the call.
"""
import ast
import collections
import contextlib
import io
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
with contextlib.redirect_stdout(io.StringIO()):
    import call_forms as cf

GRID = ('window_size', 'step_size')


def text_of(node) -> str:
    return ast.unparse(node)


def main() -> None:
    where, named, values, copies, others = (collections.Counter() for _ in range(5))
    n_objects = unread = only_grid = with_other = 0
    for label, text in cf._sources():
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        names = cf._assigned_once(tree)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and cf._called(node) == 'Processing'):
                continue
            n_objects += 1
            place = label.split('/')[0].split(' ')[0]
            where[{'tests': 'tests', 'tutorials': 'tutorials'}.get(place, 'reference pages')] += 1
            keywords = {k.arg: k.value for k in node.keywords if k.arg}
            params = {s: cf._mapping(keywords[f'{s}_params'], names) for s in 'xyw' if f'{s}_params' in keywords}
            if any(m is None for m in params.values()):
                unread += 1
                continue
            streams = tuple(s for s in 'xyw' if 'window_size' in params.get(s, {}))
            named[streams] += 1
            if len(streams) > 1:
                values[len({text_of(params[s]['window_size']) for s in streams})] += 1
            extra = [key for m in params.values() for key in m if key not in GRID]
            others.update(extra)
            only_grid += not extra
            with_other += bool(extra)
            for s in 'yw':
                if s in params and 'x' in params:
                    same = ({k: text_of(v) for k, v in params['x'].items()}
                            == {k: text_of(v) for k, v in params[s].items()})
                    copies['a copy of them' if same else 'another dict'] += 1

    def streams_text(streams):
        if not streams:
            return 'none'
        if len(streams) == 1:
            return f"{streams[0]} only"
        return ', '.join(streams[:-1]) + ' and ' + streams[-1]

    print(f"Processing objects: {n_objects} ({', '.join(f'{k} {v}' for k, v in where.most_common())})")
    print(f"  the parser reads the stream settings of {n_objects - unread} and cannot read {unread}")
    print("  streams that name window_size: " + ', '.join(f"{streams_text(k)} {v}" for k, v in named.most_common()))
    print(f"  two or more streams name it in {sum(values.values())} objects: {values[1]} times with one "
          f"value, {'once' if values[2] == 1 else str(values[2]) + ' times'} with two")
    print("  the settings of y or w beside the settings of x: "
          + ', '.join(f"{k} {v} times" for k, v in copies.most_common()))
    print(f"  objects whose streams set only window_size and step_size: {only_grid}")
    print(f"  objects with another stream setting: {with_other}")
    print("    " + ', '.join(f"{k} {v}" for k, v in others.most_common()))


if __name__ == '__main__':
    main()
