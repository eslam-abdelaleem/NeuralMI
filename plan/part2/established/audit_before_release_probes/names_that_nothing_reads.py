"""The names that a Python file imports or sets and never reads (the step F-94).

The script reads the files that git lists under the folders of its arguments and changes nothing. For the module and for
each function it lists the imported names that the scope does not read and the names that it imports twice. For each
function it also lists the local variables that the function sets and never reads. A name that stands in a string of a
module counts as read. A name that starts with an underscore is left out.

    python plan/part2/established/audit_before_release_probes/names_that_nothing_reads.py tests neural_mi

OUTPUT_BEFORE (commit 37ce55a, before the step F-94)

neural_mi/visualize/plot.py:16: the module imports patches and does not read it
tests/test_conditional.py:654: test_every_stream_reports_the_same_window_count imports OrderedDict and does not read it
tests/test_hidden_dim_list.py:5: the module imports torch and does not read it
tests/test_ladder_fit.py:4: the module imports torch and does not read it
tests/test_layers.py:15: the module imports re and does not read it
tests/test_layers.py:18: the module imports pytest and does not read it
tests/test_oracle.py:20: the module imports quantities and does not read it
tests/test_precision.py:341: test_run_precision_analysis_corruption_sweep_uses_frozen_snapshot_not_live_shift_state imports RowPlan and does not read it
tests/test_random_window_offset.py:339: test_shift_zero_matches_the_grid imports create_dataset and does not read it
tests/test_recorded_samples.py:18: the module imports create_single_dataset and does not read it
tests/test_rigorous_diagnostics.py:600: test_rigorous_with_a_random_window_offset_runs_the_expected_tasks sets caught and does not read it
tests/test_rigorous_diagnostics.py:624: test_rigorous_shifting_spikes_no_crash_and_expected_task_count sets caught and does not read it
tests/test_rows.py:360: test_rows_of_a_plan_carry_the_plans_identity imports RowPlan and does not read it
tests/test_safety.py:4: the module imports OrderedDict and does not read it
tests/test_safety.py:462: test_the_rows_of_every_processor_move imports RowPlan and does not read it
tests/test_schema_defaults.py:11: the module imports re and does not read it

OUTPUT_AFTER (after the step F-94)

neural_mi/visualize/plot.py:16: the module imports patches and does not read it
"""
import ast
import subprocess
import sys

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def files_of(folders):
    listed = subprocess.run(['git', 'ls-files', *folders], capture_output=True, text=True, check=True).stdout
    # The __init__ of a package imports names for its users.
    return [name for name in listed.split('\n') if name.endswith('.py') and not name.endswith('__init__.py')]


def own_nodes(scope):
    """The nodes of a scope, without those inside the functions that it contains."""
    waiting, found = list(ast.iter_child_nodes(scope)), []
    while waiting:
        node = waiting.pop()
        found.append(node)
        if not isinstance(node, (*FUNCTIONS, ast.Lambda)):
            waiting += list(ast.iter_child_nodes(node))
    return sorted(found, key=lambda node: getattr(node, 'lineno', 0))


def names_read(scope, with_strings):
    read = {node.id for node in ast.walk(scope) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    if with_strings:
        read |= {node.value for node in ast.walk(scope) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    return read


def names_set(node):
    """The names that a statement of a function sets, with their line."""
    if isinstance(node, ast.Assign):
        return [(target.id, node.lineno) for target in node.targets if isinstance(target, ast.Name)]
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return [(item.optional_vars.id, node.lineno) for item in node.items if isinstance(item.optional_vars, ast.Name)]
    if isinstance(node, ast.ExceptHandler) and node.name:
        return [(node.name, node.lineno)]
    return []


def unread(path):
    tree = ast.parse(open(path).read())
    for scope in [tree, *(node for node in ast.walk(tree) if isinstance(node, FUNCTIONS))]:
        where = getattr(scope, 'name', 'the module')
        read, imported = names_read(scope, with_strings=scope is tree), set()
        elsewhere = {name for node in ast.walk(scope) if isinstance(node, (ast.Global, ast.Nonlocal)) for name in node.names}
        in_a_class = {id(node) for body in ast.walk(scope) if isinstance(body, ast.ClassDef) for node in body.body}
        for node in own_nodes(scope):
            if isinstance(node, (ast.Import, ast.ImportFrom)) and getattr(node, 'module', None) != '__future__':
                for alias in node.names:
                    name = (alias.asname or alias.name).split('.')[0]
                    if name not in read:
                        yield f'{path}:{node.lineno}: {where} imports {name} and does not read it'
                    if (alias.asname or alias.name) in imported:
                        yield f'{path}:{node.lineno}: {where} imports {alias.asname or alias.name} twice'
                    imported.add(alias.asname or alias.name)
            elif scope is not tree and id(node) not in in_a_class:
                for name, line in names_set(node):
                    if name not in read | elsewhere and not name.startswith('_'):
                        yield f'{path}:{line}: {where} sets {name} and does not read it'


if __name__ == '__main__':
    lines = [line for path in files_of(sys.argv[1:]) for line in unread(path)]
    print('\n'.join(lines) or 'every name is read')
