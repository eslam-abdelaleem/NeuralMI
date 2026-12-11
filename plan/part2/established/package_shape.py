"""Three counts on the package as a whole: its size, its repeated blocks and the lines that show a history.

The owner asked on 11 Dec 2026 whether the library is what was planned once the steps of `6_audit_fixes.md` are
done, and whether it reads as if it was written in one go. The steps come from reading and from running calls.
This script adds counts that cover every file of `neural_mi/` in the same way.

Part 1 gives the size of the package and its longest functions. The lines of a function are counted without its
docstring. A branch point is an `if`, a loop, a `try`, a `with`, a condition inside an expression or a
comprehension.

Part 2 lists the runs of five identical lines of code that stand in more than one place. Comments, docstrings
and blank lines are left out, and a run counts only when its five lines have 125 characters or more.

Part 3 counts the lines that name the plan, a phase or a step, the lines with a mark of open work, and the lines
with a word for an earlier form. The third search is wide, so most of its lines are no finding: "no longer" in a
sentence on statistics, or `mode='nearest'` in a call of scipy. The part prints the lines of the package.

Run it with `python plan/part2/established/package_shape.py`. The lines below are its output of 11 Dec 2026 on
commit f2a49a2.

Part 1 | the size of the package
71 modules | 25521 lines | 999 functions and methods
lines of code of a function: median 7, nine of ten have at most 33
functions with more than 60 lines of code: 29 | with more than 100: 10 | with more than 40 branch points: 8 | with more than 10 parameters: 18
the longest functions | lines of code | branch points | parameters
   neural_mi/models/factory.py:219 _library_critic | 320 | 95 | 3
   neural_mi/visualize/animate.py:33 animate_training | 282 | 81 | 14
   neural_mi/analysis/dimensionality.py:462 run_dimensionality_analysis | 179 | 52 | 16
   neural_mi/engine.py:1079 _estimate | 177 | 58 | 2
   neural_mi/training/epochs.py:357 diagnose | 173 | 40 | 6
   neural_mi/training/trainer.py:429 train | 173 | 34 | 3
   neural_mi/engine.py:858 resolve_call | 170 | 68 | 27
   neural_mi/analysis/precision.py:59 run_precision_analysis | 158 | 23 | 8
   neural_mi/visualize/plot.py:483 plot_embeddings | 142 | 33 | 7
   neural_mi/analysis/dimensionality.py:179 _halves | 108 | 32 | 8
   neural_mi/validation.py:446 _unread_model_settings | 99 | 60 | 4
   neural_mi/data/check.py:109 check_streams | 98 | 27 | 7
Part 2 | runs of 5 identical lines of code that stand in more than one place
19 blocks | models/decoders.py: 14 ; data/processors/binned.py and data/processors/categorical.py and data/processors/continuous.py and data/processors/spikes.py: 1 ; data/processors/binned.py and data/processors/categorical.py: 1 ; models/critics.py: 1 ; models/embeddings.py: 1 ; visualize/animate.py: 1
   data/processors/binned.py:37 == data/processors/categorical.py:150 == data/processors/continuous.py:195 == data/processors/spikes.py:104
   data/processors/binned.py:38 == data/processors/categorical.py:151
   models/critics.py:292 == models/critics.py:338
   models/decoders.py:113 == models/decoders.py:208 == models/decoders.py:244 == models/decoders.py:285
   models/decoders.py:117 == models/decoders.py:156 == models/decoders.py:329
   models/decoders.py:118 == models/decoders.py:157 == models/decoders.py:330 == models/decoders.py:407
   models/decoders.py:152 == models/decoders.py:325
   models/decoders.py:154 == models/decoders.py:327 == models/decoders.py:460
   models/decoders.py:159 == models/decoders.py:332
   models/decoders.py:168 == models/decoders.py:338
   models/decoders.py:182 == models/decoders.py:490
   models/decoders.py:187 == models/decoders.py:368
   models/decoders.py:209 == models/decoders.py:245
   models/decoders.py:210 == models/decoders.py:246
   models/decoders.py:214 == models/decoders.py:250 == models/decoders.py:292
   models/decoders.py:221 == models/decoders.py:257
   models/decoders.py:226 == models/decoders.py:262 == models/decoders.py:299
   models/embeddings.py:420 == models/embeddings.py:972
   visualize/animate.py:292 == visualize/animate.py:302
Part 3 | lines that show a history
the package, 71 files | 5 lines name the plan, a phase or a step ; 0 lines mark open work ; 21 lines have a word for an earlier form
   neural_mi/analysis/estimate.py:228 (names.md) # The count of the repeats whose reverse direction of transfer entropy has no value (names.md: a count names i
   neural_mi/analysis/precision.py:151 (The owner) # does, so the value at tau = 0 is the reported estimate. The owner chose these rows on 8 Dec 2026.
   neural_mi/defaults.py:360 (The owner) # The settings of the permutation test (config.Permutation, analysis/permutation.py). The owner chose the two
   neural_mi/engine.py:384 (E-10) the keys that the grid gives, as the values of a list of lags are (E-10). The window keeps the first value, so
   neural_mi/models/critics.py:203 (plan/) chunks save no memory there (plan/part2/established/chunking_in_training.py).
the reference pages, README.md and CONTRIBUTING.md, 9 files | 4 lines name the plan, a phase or a step ; 0 lines mark open work ; 10 lines have a word for an earlier form
the tests, 96 files | 45 lines name the plan, a phase or a step ; 1 lines mark open work ; 52 lines have a word for an earlier form
"""
import ast
import io
import re
import statistics
import tokenize
from collections import defaultdict
from pathlib import Path

PACKAGE = sorted(Path('neural_mi').rglob('*.py'))
BRANCH = (ast.If, ast.For, ast.While, ast.Try, ast.With, ast.BoolOp, ast.IfExp, ast.comprehension, ast.ExceptHandler)


def part_1():
    print("Part 1 | the size of the package")
    modules, functions = [], []
    for f in PACKAGE:
        text = f.read_text()
        modules.append((text.count('\n') + 1, str(f)))
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node)
                code = node.end_lineno - node.lineno + 1 - (len(doc.splitlines()) if doc else 0)
                branches = sum(isinstance(n, BRANCH) for n in ast.walk(node))
                functions.append((code, branches, len(node.args.args) + len(node.args.kwonlyargs), f"{f}:{node.lineno} {node.name}"))
    lengths = sorted(code for code, *_ in functions)
    print(f"{len(modules)} modules | {sum(n for n, _ in modules)} lines | {len(functions)} functions and methods")
    print(f"lines of code of a function: median {statistics.median(lengths):g}, nine of ten have at most {lengths[int(0.9 * len(lengths))]}")
    print(f"functions with more than 60 lines of code: {sum(1 for n in lengths if n > 60)} | with more than 100: {sum(1 for n in lengths if n > 100)} | "
          f"with more than 40 branch points: {sum(1 for _, b, _, _ in functions if b > 40)} | with more than 10 parameters: {sum(1 for _, _, p, _ in functions if p > 10)}")
    print("the longest functions | lines of code | branch points | parameters")
    for code, branches, parameters, name in sorted(functions, reverse=True)[:12]:
        print(f"   {name} | {code} | {branches} | {parameters}")


def code_lines(path):
    """The lines of code of a file without comments, docstrings and blank lines, each with its line number."""
    text = path.read_text()
    skip = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = getattr(node, 'body', [])
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], 'value', None), ast.Constant) and isinstance(body[0].value.value, str):
                skip.update(range(body[0].lineno, body[0].end_lineno + 1))
    comments = {tok.start[0]: tok.start[1] for tok in tokenize.generate_tokens(io.StringIO(text).readline) if tok.type == tokenize.COMMENT}
    out = []
    for number, line in enumerate(text.splitlines(), 1):
        if number in skip:
            continue
        if number in comments:
            line = line[:comments[number]]
        packed = ''.join(line.split())
        if len(packed) > 3 and packed not in (')', '),', '})', ']', '],', 'else:', 'try:', 'pass', 'continue', 'return', 'break'):
            out.append((number, packed))
    return out


def part_2(run=5):
    print(f"Part 2 | runs of {run} identical lines of code that stand in more than one place")
    places = defaultdict(list)
    for f in PACKAGE:
        lines = code_lines(f)
        for k in range(len(lines) - run + 1):
            key = tuple(text for _, text in lines[k:k + run])
            if sum(len(text) for text in key) >= 25 * run:
                places[key].append((str(f), lines[k][0]))
    seen, blocks = set(), []
    for found in sorted((v for v in places.values() if len(v) > 1), key=lambda v: v[0]):
        key = tuple(sorted((f, n // (3 * run)) for f, n in found))
        if key not in seen:
            seen.add(key)
            blocks.append(found)
    by_file = defaultdict(int)
    for found in blocks:
        by_file[' and '.join(sorted({f.replace('neural_mi/', '') for f, _ in found}))] += 1
    print(f"{len(blocks)} blocks | " + ' ; '.join(f"{name}: {count}" for name, count in sorted(by_file.items(), key=lambda item: -item[1])))
    for found in blocks:
        print('   ' + ' == '.join(f"{f.replace('neural_mi/', '')}:{n}" for f, n in found[:4]))


SEARCHES = (
    ('name the plan, a phase or a step', r"\bplan/|\bPart [12]\b|\bphase [A-Z]\b|\b(?:S|N|M|E|W|T|A|P|F|G|L)-\d\d\b|\bHANDOVER\b|\bnames\.md\b|\bThe owner\b", 0),
    ('mark open work', r"\bTODO\b|\bFIXME\b|\bXXX\b|\bHACK\b|\bfor now\b|\btemporar(?:y|ily)\b|\bworkaround\b|\bplaceholder\b", re.I),
    ('have a word for an earlier form', r"\blegacy\b|\bdeprecat|\bbackwards?[- ]compat|\bformerly\b|\bpreviously\b|\bused to\b|\bno longer\b|\banymore\b|\brenamed\b|\bwas (?:called|named)\b|\bearlier form\b|\bnmi\.run\b|\bmode=|\bnmi\.Processing\b|\brefactor|\brewrit|\bmigrat", re.I),
)


def part_3():
    print("Part 3 | lines that show a history")
    groups = (('the package', PACKAGE),
              ('the reference pages, README.md and CONTRIBUTING.md', sorted(Path('reference').glob('*.md')) + [Path('README.md'), Path('CONTRIBUTING.md')]),
              ('the tests', sorted(Path('tests').rglob('*.py'))))
    for name, paths in groups:
        counts, shown = defaultdict(int), []
        for f in paths:
            for number, line in enumerate(f.read_text().splitlines(), 1):
                for kind, pattern, flags in SEARCHES:
                    found = re.search(pattern, line, flags)
                    if found:
                        counts[kind] += 1
                        if name == 'the package' and kind != 'have a word for an earlier form':
                            shown.append(f"   {f}:{number} ({found.group(0)}) {line.strip()[:110]}")
                        break
        print(f"{name}, {len(paths)} files | " + ' ; '.join(f"{counts[kind]} lines {kind}" for kind, _, _ in SEARCHES))
        for line in shown:
            print(line)


if __name__ == '__main__':
    part_1()
    part_2()
    part_3()
