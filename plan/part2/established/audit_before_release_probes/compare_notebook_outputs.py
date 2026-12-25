"""Compare the stored outputs of a notebook with the outputs of a fresh run (a scratch tool of the audit). It
leaves out the progress bars, the times and the number of the kernel, and prints for each code cell the lines of
text that only one side has.

    python compare2.py STORED.ipynb FRESH.ipynb
"""
import json, re, sys
from collections import Counter

def text_of(cell):
    out = []
    for o in cell.get('outputs', []):
        if o.get('output_type') == 'stream':
            out.append(''.join(o.get('text', '')))
        elif o.get('output_type') in ('execute_result', 'display_data'):
            out.append(''.join(o.get('data', {}).get('text/plain', '')))
        elif o.get('output_type') == 'error':
            out.append('ERROR ' + o.get('ename', '') + ': ' + o.get('evalue', ''))
    return '\n'.join(out)

def lines(t):
    t = re.sub(r'\x1b\[[0-9;]*m', '', t)
    t = t.replace('\r', '\n')
    out = []
    for l in t.split('\n'):
        l = re.sub(r'ipykernel_\d+', 'ipykernel', l)
        l = re.sub(r'0x[0-9a-f]+', '0x', l)
        if re.search(r'\d+%\|', l) or 'it/s' in l or 's/it' in l or not l.strip():
            continue
        l = re.sub(r'\b\d+(\.\d+)?\s*(s|ms|min)\b', 'T', l)
        out.append(l.strip())
    return out

stored, fresh = (json.load(open(p)) for p in sys.argv[1:3])
cs = [c for c in stored['cells'] if c['cell_type'] == 'code']
cf = [c for c in fresh['cells'] if c['cell_type'] == 'code']
print(f"{sys.argv[1].split('/')[-1]}: {len(cs)} code cells stored, {len(cf)} fresh")
same = 0; differing = []
for i, (a, b) in enumerate(zip(cs, cf)):
    if ''.join(a['source']) != ''.join(b['source']):
        print(f"  cell {i}: the source differs"); continue
    ca, cb = Counter(lines(text_of(a))), Counter(lines(text_of(b)))
    ia = sum('image/png' in o.get('data', {}) for o in a.get('outputs', []))
    ib = sum('image/png' in o.get('data', {}) for o in b.get('outputs', []))
    only_a, only_b = list((ca - cb).elements()), list((cb - ca).elements())
    if not only_a and not only_b and ia == ib:
        same += 1; continue
    differing.append(i)
    print(f"  cell {i} ({''.join(a['source']).strip().splitlines()[0][:70] if ''.join(a['source']).strip() else ''}): {len(only_a)} lines only stored, {len(only_b)} only fresh, images {ia} stored and {ib} fresh")
    for l in only_a[:4]: print(f"      stored: {l[:230]}")
    for l in only_b[:4]: print(f"      fresh:  {l[:230]}")
print(f"  {same} cells with the same lines of text, {len(differing)} that differ: {differing}")
errors = [i for i, c in enumerate(cf) for o in c.get('outputs', []) if o.get('output_type') == 'error']
print(f"  cells with an error in the fresh run: {errors}")
