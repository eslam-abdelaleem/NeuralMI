"""The rules of the names of the settings, as a test over all of them.

Run it with `python plan/part2/names_grammar.py`. It reads `names_readings.jsonl`, the record of
every setting with its name of today (`today`) and its name after the renaming (`final`). A
setting that goes has no `final`, and a setting that is new has no `id` and no `today`.
The field `open` of a setting says what the owner has not decided yet, a name or a move.
It tests each rule on the settings that the rule covers, with the names of today and with the
suggested names, and it prints the two counts side by side. It stops with an error when a
suggested name breaks a rule that covers it, when a suggested name has no part that the rules
know, or when two settings would share a name by accident.

A name has up to four parts in one order: role, thing, unit, side.
    warn_ + bridged     + _fraction + _above       warn_bridged_fraction_above
    max_  + eval        + _rows                    max_eval_rows
            reconstruction + _weight + _x          reconstruction_weight_x
"""
import json
from pathlib import Path

HERE = Path(__file__).parent

# ---------------------------------------------------------------------------------------------
# The closed lists
# ---------------------------------------------------------------------------------------------
# The first word says what kind of setting it is.
ROLES = {
    'n_': 'how many of a thing the call makes or has',
    'min_': 'a limit that the call enforces, so a change of it changes the result',
    'max_': 'a limit that the call enforces, so a change of it changes the result',
    'warn_': 'a threshold that only makes the library speak, always with _above or _below at the end',
    'use_': 'a switch that turns a part of the model or of the training on',
    'drop_': 'a switch that removes data',
    'return_': 'a switch that adds something to the result',
    'track_': 'a switch that records something at every epoch',
    'show_': 'a switch that prints',
    'save_': 'something that is written to disk',
    'custom_': 'an object of the user that replaces a part',
}
# A switch whose action has a verb of its own keeps that verb.
OWN_VERBS = ('gaussianize', 'rotate_', 'convert_', 'freeze_', 'equalize_')
# The signal, or the part of the network, that the setting belongs to comes last.
SIDES = ('_x', '_y', '_w', '_head')
# The last word before the side says what kind of value it is.
UNITS = ('_fraction', '_factor', '_size', '_dim', '_dims', '_window', '_rate', '_weight', '_level', '_levels',
         '_method', '_transform', '_params', '_path', '_device', '_indices', '_names', '_channels', '_value',
         '_epochs', '_rows', '_points', '_steps', '_noise', '_se', '_t', '_lag', '_norm', '_activation',
         '_grid', '_sigma', '_at_once', '_per_window', '_above', '_below')
# A name without a role and without a unit: the value is the thing itself, a part chosen by its
# name or a term that every user of the field knows.
BARE = {'given', 'source', 'target', 'lag', 'pairwise', 'both_directions', 'rigorous', 'permutation', 'seed',
        'device', 'verbose', 'stride', 'encoder', 'critic', 'optimizer', 'scheduler', 'activation', 'norm_layer',
        'backbone', 'dropout', 'patience', 'clip', 'units', 'duration', 'timestamps', 'corrupted_signal',
        'first_side_channels', 'name'}

# ---------------------------------------------------------------------------------------------
# The rules. `ids` are the settings that a rule covers, chosen by what the setting does, and `ok`
# tests a name.
# ---------------------------------------------------------------------------------------------
RULES = {
    'switch': dict(
        text='A switch starts with a verb',
        ids=[17, 71, 75, 76, 103, 108, 109, 110, 112, 113, 114, 120, 121, 123, 161, 165, 166, 183, 187, 189,
             190, 191, 192, 193],
        ok=lambda n: n.startswith(('use_', 'drop_', 'return_', 'track_', 'show_')) or n.startswith(OWN_VERBS)),
    'count': dict(
        text='A number of things that the call makes or has starts with n_',
        ids=[13, 18, 22, 31, 35, 51, 93, 97, 100, 104, 175, 182],
        ok=lambda n: n.startswith('n_')),
    'limit': dict(
        text='A limit that the call enforces starts with min_ or max_',
        ids=[20, 23, 24, 28, 64, 72, 115, 129, 133, 154, 160, 162],
        ok=lambda n: n.startswith(('min_', 'max_'))),
    'warn': dict(
        text='A threshold that only warns is warn_..._above or warn_..._below',
        ids=[21, 26, 27, 46, 47, 66, 69, 79, 82, 83, 86, 87, 88, 89, 107, 148, 150, 151, 152, 153, 170, 185],
        ok=lambda n: n.startswith('warn_') and n.endswith(('_above', '_below'))),
    'fraction': dict(
        text='A share between 0 and 1 ends in _fraction',
        ids=[20, 28, 32, 52, 64, 133, 137, 143, 149, 174, 176],
        ok=lambda n: strip_side(n).endswith('_fraction')),
    'factor': dict(
        text='"This many times something" ends in _factor',
        ids=[68, 77, 159],
        ok=lambda n: strip_side(n).endswith('_factor')),
    'method': dict(
        text='A choice of how a step is done ends in _method or _transform',
        ids=[19, 29, 34, 50, 78, 80, 81, 102, 136, 173, 188],
        ok=lambda n: n.endswith(('_method', '_transform'))),
    'side': dict(
        text='The signal or the part that a setting belongs to comes last',
        ids=[4, 94, 95, 96, 97, 99, 100, 118, 125, 126, 127, 128, 159, 168, 169],
        ok=lambda n: n.endswith(SIDES)),
    'output': dict(
        text='A request for more output starts with return_, track_ or save_',
        ids=[165, 171, 187, 189, 190, 191, 193],
        ok=lambda n: n.startswith(('return_', 'track_', 'save_'))),
    'params': dict(
        text='A dict that is passed on to a part ends in _params',
        ids=[156, 158, 167, 168, 169],
        ok=lambda n: strip_side(n).endswith('_params')),
    'custom': dict(
        text='An object of the user that replaces a part starts with custom_',
        ids=[116, 117, 118],
        ok=lambda n: n.startswith('custom_')),
}
# Settings of today that become one setting. Today each stream of a call writes its window, its clock
# and its channel names. Since 7 Dec 2026 a call has one `window_size`, and `timestamps` and
# `channel_names` are settings of the signal, written without a side (`signals.md`).
SHARED_ON_PURPOSE = {'window_size', 'timestamps', 'channel_names'}


def strip_side(name):
    for side in SIDES:
        if name.endswith(side):
            return name[:-len(side)]
    return name


def parse(name):
    """(role, unit, side) of a name. None where the name has no such part."""
    side = next((s for s in SIDES if name.endswith(s)), None)
    core = strip_side(name)
    role = next((r for r in ROLES if core.startswith(r)), None)
    if role is None and core.startswith(OWN_VERBS):
        role = 'verb'
    unit = next((u for u in sorted(UNITS, key=len, reverse=True) if core.endswith(u)), None)
    return role, unit, side


def known(name):
    """True when a name has a role or a unit, or is one of the plain things."""
    role, unit, _ = parse(name)
    return bool(role or unit) or strip_side(name) in BARE


def load():
    rows = [json.loads(line) for line in open(HERE / 'names_readings.jsonl') if line.strip()]
    return [r for r in rows if r['id'] is not None], [r for r in rows if r['id'] is None]


def main():
    rows, new = load()
    by_id = {r['id']: r for r in rows}
    after = {i: r['final'] for i, r in by_id.items() if r['final'] is not None}
    names_after = {r['final'] for r in rows + new if r['final']}
    print(f"{len(rows)} settings today. {sum(r['final'] not in (None, r['today']) for r in rows)} change their "
          f"name, {sum(r['final'] == r['today'] for r in rows)} keep it, {sum(r['final'] is None for r in rows)} "
          f"go, and {len(new)} are new. {len(after) + len(new)} lines of the record have a name after, and "
          f"they contain {len(names_after)} different names.\n")

    print(f"{'rule':<66}{'covers':>7}{'today':>7}{'after':>7}")
    broken = []
    for key, rule in RULES.items():
        today = [i for i in rule['ids'] if rule['ok'](by_id[i]['today'])]
        final = [i for i in rule['ids'] if rule['ok'](after[i])]
        broken += [(key, after[i]) for i in rule['ids'] if i not in final]
        broken += [(key, r['final']) for r in new if key in r['rules'] and not rule['ok'](r['final'])]
        print(f"{rule['text']:<66}{len(rule['ids']):>7}{len(today):>7}{len(final):>7}")
    covered = sorted({i for rule in RULES.values() for i in rule['ids']})

    def follows(names, i):
        return all(rule['ok'](names[i]) for rule in RULES.values() if i in rule['ids'])

    today_names = {i: r['today'] for i, r in by_id.items()}
    print(f"\n{len(covered)} of {len(rows)} settings fall under at least one rule. "
          f"{sum(follows(today_names, i) for i in covered)} of them follow every rule that covers them today, "
          f"and {sum(follows(after, i) for i in covered)} after.")

    def last_words(key):
        return sorted({strip_side(by_id[i]['today']).split('_')[-1] for i in RULES[key]['ids']})

    print('\nThe last word of today, by idea:')
    for key in ('fraction', 'factor', 'method'):
        print(f"   {key:<9}{', '.join(last_words(key))}")
    print('The first word of a switch today:',
          ', '.join(sorted({by_id[i]['today'].split('_')[0] for i in RULES['switch']['ids']})))
    print('The first word of a switch after:',
          ', '.join(sorted({after[i].split('_')[0] for i in RULES['switch']['ids']}
                           | {r['final'].split('_')[0] for r in new if 'switch' in r['rules']})))
    print('min_ or max_ today on a setting that only warns:',
          ', '.join(by_id[i]['today'] for i in RULES['warn']['ids'] if by_id[i]['today'].startswith(('min_', 'max_'))))
    print('n_ today on a setting that is no such number:',
          ', '.join(r['today'] for r in rows if r['today'].startswith('n_') and r['id'] not in RULES['count']['ids']))

    unknown_today = [r['today'] for r in rows if not known(r['today'])]
    unknown_after = [n for n in list(after.values()) + [r['final'] for r in new] if not known(n)]
    print(f"\nNames without a role, without a unit and not a plain thing: {len(unknown_today)} today, "
          f"{len(unknown_after)} after.")

    shared = {}
    for i, name in after.items():
        shared.setdefault(name, []).append(i)
    by_accident = {n: ids for n, ids in shared.items() if len(ids) > 1 and n not in SHARED_ON_PURPOSE}
    longest = max(list(after.values()) + [r['final'] for r in new], key=len)
    print(f"The longest name after: {longest} ({len(longest)} characters).")

    all_after = list(dict.fromkeys(list(after.values()) + [r['final'] for r in new]))
    roles = [parse(n)[0] for n in all_after]
    print(f"Of the {len(all_after)} different names after, {sum(r is not None for r in roles)} start with a role, "
          f"{sum(parse(n)[1] is not None for n in all_after)} end in a unit, "
          f"{sum(parse(n)[2] is not None for n in all_after)} end in a side, and "
          f"{sum(parse(n)[0] is None and parse(n)[1] is None for n in all_after)} are a plain thing.")
    print('   by role: ' + ', '.join(f"{role} {sum(r == role for r in roles)}" for role in list(ROLES) + ['verb']))

    unread = list(dict.fromkeys(
        r['final'] for r in rows + new
        if r['final'] and r['final'] not in (r['shown_in_reading_3'], r.get('shown_in_reading_4'))))
    print(f"\nNames after the renaming that no blind reader saw: {', '.join(unread) if unread else 'none'}.")

    still_open = [(r['today'], r['final'], r['open']) for r in rows + new if r.get('open')]
    if still_open:
        print('\nNot decided by the owner yet (today -> suggested, what is open):')
        for today, final, what in still_open:
            print(f"   {today or 'new'} -> {final}: the {what}")

    assert not broken, f"suggested names that break a rule: {broken}"
    assert not unknown_after, f"suggested names that the rules do not know: {unknown_after}"
    assert not by_accident, f"two settings share a name: {by_accident}"
    print('\nEvery suggested name follows the rules that cover it.')


if __name__ == '__main__':
    main()
