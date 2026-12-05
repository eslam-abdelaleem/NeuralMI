"""Two facts behind the plan's record of the fourteenth answer of the owner (4 Dec 2026).

Run it with `python plan/part2/established/fourteenth_answer_facts.py`. It takes about a minute.

Part 1 is behind item 6 of step R-01. A list in `hidden_dim` sets the number of hidden layers by its
length. The part shows what an empty list does in each of the three settings that take a width,
beside the depth 0 that B-22 and B-23 of Part 1 settled.

Part 2 is behind the comparison "The settings of `nmi.dimensionality`" in `plan/part2/README.md`. It
counts which fields of the class `Dimensionality` the calls of the tests and of the notebooks set by
name, and which fields the pages write inside `Dimensionality(...)`.

The output of the run of 4 Dec 2026, at the commit after B-23:

1. An empty list of widths, and the depth 0 beside it.
  mlp, hidden_dim=[]                             IndexError: list index out of range
  cnn, hidden_dim=[]                             IndexError: list index out of range
  tcn, hidden_dim=[]                             IndexError: list index out of range
  mlp, hidden_dim=[32], hidden_dim_y=[]          runs. Warnings that name the setting: none
  mlp, hybrid critic, hidden_dim_head=[]         runs. Warnings that name the setting: none
  mlp, n_layers=2, hidden_dim=[32]               runs. Warnings that name the setting: ['hidden_dim is a list of length 1 and sets the number of hidden layers. n_layers=']
  mlp, n_layers=0                                runs. Warnings that name the setting: none
  cnn, n_layers=0                                ValueError: n_layers=0 builds a linear encoder, which only the MLP can be. embedding_model='cnn' needs at l
  hidden_dim=[32], hidden_dim_y=[]: the output sizes of the linear layers are {'embedding_net_x': [32, 4, 4], 'embedding_net_y': [32, 4, 4]}
  hidden_dim=[32], hidden_dim_y unset: the output sizes of the linear layers are {'embedding_net_x': [32, 4, 4], 'embedding_net_y': [32, 4, 4]}
  hidden_dim=[32], hidden_dim_y=[8]: the output sizes of the linear layers are {'embedding_net_x': [32, 4, 4], 'embedding_net_y': [8, 4, 4]}
2. Which fields of `Dimensionality` the tests, the notebooks and the pages set.
  the class has 18 fields
  `Dimensionality(...)` is written 12 times in the tests and 0 times in the notebooks. 2 of these calls pass a dict of settings with `**`.
    n_restarts           9
    embedding_dims       9
    reference_dim        8
    n_splits             4
    split_method         1
    lag                  1
    confirm_steps        1
  fields that no such call sets by name: ['saturation_ratio', 'channel_indices_x', 'ceiling_mi_fraction', 'grid_reach', 'grid_small', 'grid_medium', 'grid_points', 'reference_fill', 'refit_reach', 'restart_spread', 'held_out_gap']
  the pages write `Dimensionality(...)` 7 times, with these fields: {'confirm_steps': 3, 'grid_reach': 2, 'n_splits': 1, 'embedding_dims': 1}

B-24 of Part 1 (5 Dec 2026) gave an empty list of widths the meaning of no hidden layer, so part 1
prints other lines since then. Part 2 prints the same lines. The output of part 1 at the commit of
B-24:

1. An empty list of widths, and the depth 0 beside it.
  mlp, hidden_dim=[]                             runs. Warnings that name the setting: none
  cnn, hidden_dim=[]                             ValueError: hidden_dim=[] builds a linear encoder, which only the MLP can be. embedding_model='cnn' needs a
  tcn, hidden_dim=[]                             ValueError: hidden_dim=[] builds a linear encoder, which only the MLP can be. embedding_model='tcn' needs a
  mlp, hidden_dim=[32], hidden_dim_y=[]          runs. Warnings that name the setting: none
  mlp, hybrid critic, hidden_dim_head=[]         ValueError: hidden_dim_head=[] asks for a head without a hidden layer. The head of critic_type='hybrid' nee
  mlp, n_layers=2, hidden_dim=[32]               runs. Warnings that name the setting: ['hidden_dim is a list of length 1 and sets the number of hidden layers. n_layers=']
  mlp, n_layers=0                                runs. Warnings that name the setting: none
  cnn, n_layers=0                                ValueError: n_layers=0 builds a linear encoder, which only the MLP can be. embedding_model='cnn' needs at l
  hidden_dim=[32], hidden_dim_y=[]: the output sizes of the linear layers are {'embedding_net_x': [32, 4, 4], 'embedding_net_y': [4]}
  hidden_dim=[32], hidden_dim_y unset: the output sizes of the linear layers are {'embedding_net_x': [32, 4, 4], 'embedding_net_y': [32, 4, 4]}
  hidden_dim=[32], hidden_dim_y=[8]: the output sizes of the linear layers are {'embedding_net_x': [32, 4, 4], 'embedding_net_y': [8, 4, 4]}
"""
import ast
import collections
import dataclasses
import json
import pathlib
import re
import warnings

import numpy as np
import torch

import neural_mi as nmi

ROOT = pathlib.Path(__file__).resolve().parents[3]


def attempt(label, data, **model):
    """Run a small call with the model settings and say what happened."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            nmi.run(*data, model=nmi.Model(**model), training=nmi.Training(n_epochs=2), seed=0,
                    show_progress=False, verbose=False)
        except Exception as error:                     # the fact that this part reports
            print(f"  {label:<46} {type(error).__name__}: {str(error)[:95]}")
            return
    named = [str(w.message)[:80] for w in caught if 'hidden_dim' in str(w.message) or 'n_layers' in str(w.message)]
    print(f"  {label:<46} runs. Warnings that name the setting: {named if named else 'none'}")


def part_1():
    print("1. An empty list of widths, and the depth 0 beside it.")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 6)).astype('float32')
    y = (x[:, :3] + 0.5 * rng.normal(size=(300, 3))).astype('float32')
    xt = rng.normal(size=(300, 4, 12)).astype('float32')
    yt = (xt + 0.5 * rng.normal(size=xt.shape)).astype('float32')
    attempt("mlp, hidden_dim=[]", (x, y), hidden_dim=[])
    attempt("cnn, hidden_dim=[]", (xt, yt), embedding_model='cnn', hidden_dim=[])
    attempt("tcn, hidden_dim=[]", (xt, yt), embedding_model='tcn', hidden_dim=[])
    attempt("mlp, hidden_dim=[32], hidden_dim_y=[]", (x, y), hidden_dim=[32], hidden_dim_y=[])
    attempt("mlp, hybrid critic, hidden_dim_head=[]", (x, y), hidden_dim=32, critic_type='hybrid',
            hidden_dim_head=[])
    attempt("mlp, n_layers=2, hidden_dim=[32]", (x, y), n_layers=2, hidden_dim=[32])
    attempt("mlp, n_layers=0", (x, y), n_layers=0)
    attempt("cnn, n_layers=0", (xt, yt), embedding_model='cnn', n_layers=0, hidden_dim=16)
    # What the call with `hidden_dim_y=[]` builds, beside the same call without the setting.
    from neural_mi.utils import build_critic
    sizes = dict(input_dim_x=6, input_dim_y=3, n_channels_x=6, n_channels_y=3, window_size_x=1, window_size_y=1,
                 embedding_model='mlp', embedding_dim=4, hidden_dim=[32])
    for label, settings in (("hidden_dim_y=[]", dict(hidden_dim_y=[])), ("hidden_dim_y unset", dict()),
                            ("hidden_dim_y=[8]", dict(hidden_dim_y=[8]))):
        critic = build_critic('separable', {**sizes, **settings})
        layers = {name: [m.out_features for m in module.modules() if isinstance(m, torch.nn.Linear)]
                  for name, module in critic.named_children()}
        print(f"  hidden_dim=[32], {label}: the output sizes of the linear layers are {layers}")


def part_2():
    print("2. Which fields of `Dimensionality` the tests, the notebooks and the pages set.")
    fields = [f.name for f in dataclasses.fields(nmi.Dimensionality)]
    by_name, calls, unpacked = collections.Counter(), collections.Counter(), 0

    def scan(source, kind):
        nonlocal unpacked
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', None)
                if name == 'Dimensionality':
                    calls[kind] += 1
                    for keyword in node.keywords:
                        if keyword.arg is None:
                            unpacked += 1
                        else:
                            by_name[keyword.arg] += 1

    for path in sorted((ROOT / 'tests').rglob('*.py')):
        scan(path.read_text(), 'tests')
    for path in sorted(list((ROOT / 'tutorials').rglob('*.ipynb')) + list((ROOT / 'docs').rglob('*.ipynb'))):
        for cell in json.loads(path.read_text()).get('cells', []):
            if cell.get('cell_type') == 'code':
                lines = ''.join(cell['source']).splitlines()
                scan('\n'.join(l for l in lines if not l.lstrip().startswith(('%', '!'))), 'notebooks')
    print(f"  the class has {len(fields)} fields")
    print(f"  `Dimensionality(...)` is written {calls['tests']} times in the tests and {calls['notebooks']} "
          f"times in the notebooks. {unpacked} of these calls pass a dict of settings with `**`.")
    for name, count in by_name.most_common():
        print(f"    {name:<20} {count}")
    print(f"  fields that no such call sets by name: {[f for f in fields if f not in by_name]}")
    pages, written = collections.Counter(), 0
    for path in sorted(list((ROOT / 'reference').rglob('*.md')) + [ROOT / 'README.md']
                       + list((ROOT / 'docs').rglob('*.md'))):
        for match in re.finditer(r'Dimensionality\(([^)]*)\)', path.read_text()):
            written += 1
            for name in re.findall(r'(\w+)\s*=', match.group(1)):
                pages[name] += 1
    print(f"  the pages write `Dimensionality(...)` {written} times, with these fields: {dict(pages)}")


if __name__ == '__main__':
    part_1()
    part_2()
