"""P-13, item 6: join the lines of every paragraph and list item of the pages and of the Markdown cells of the
tutorials, in place.

Run it with `python plan/part2/established/join_line_breaks.py` from the root of the repository. It is the
counterpart of `forced_line_breaks.py`, which counts the lines that it leaves. A code block, a display formula,
a table, a heading, an admonition fence, a line of HTML, the first line of a list item, a quotation and a line
after a hard break keep their line breaks. A line that continues a paragraph or a list item joins the line
before it with one space.

The run of 9 Dec 2026 joined the pages of reference/, README.md, CONTRIBUTING.md, the five tutorials and
docs/figures/readme_figures.ipynb. markdown-it, with the plugins of the documentation for formulas and fences,
rendered every page and every Markdown cell before and after the run. The HTML was the same once runs of
whitespace were made one space. forced_line_breaks.py then gave 0 for every page and every tutorial.
"""
import glob
import json
import re
import sys

BLOCK = ('|', '#', '- ', '* ', '>', '```', '$$', ':::', '<')
# A line that no line continues: a row of a table, a heading, a fence, a line of HTML.
CLOSED = ('|', '#', '```', '$$', ':::', '<')


def starts_block(line):
    s = line.lstrip()
    return s.startswith(BLOCK) or re.match(r'\d+\.\s', s) is not None


def join(text):
    out, fence = [], None          # fence: '```' or '$$' while inside such a block
    for line in text.split('\n'):
        s = line.strip()
        if fence is not None:
            out.append(line)
            if (fence == '```' and s.startswith('```')) or (fence == '$$' and s.endswith('$$')):
                fence = None
            continue
        if s.startswith('```'):
            fence = '```'
            out.append(line)
            continue
        if s.startswith('$$'):
            if not (len(s) > 2 and s.endswith('$$')):
                fence = '$$'
            out.append(line)
            continue
        before = out[-1] if out else ''
        if (s and before.strip() and not starts_block(line) and not before.lstrip().startswith(CLOSED)
                and not before.endswith('  ') and not before.endswith('\\')):
            out[-1] = before.rstrip() + ' ' + s
        else:
            out.append(line)
    return '\n'.join(out)


if __name__ == '__main__':
    pages = sorted(glob.glob('reference/*.md')) + ['README.md', 'CONTRIBUTING.md']
    notebooks = sorted(glob.glob('tutorials/*.ipynb')) + ['docs/figures/readme_figures.ipynb']
    for path in pages:
        text = open(path).read()
        open(path, 'w').write(join(text))
    for path in notebooks:
        raw = open(path).read()
        nb = json.loads(raw)
        for cell in nb['cells']:
            if cell['cell_type'] == 'markdown':
                lines = join(''.join(cell['source'])).split('\n')
                cell['source'] = [l + '\n' for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
        indent = 1 if raw.startswith('{\n "') else 2
        open(path, 'w').write(json.dumps(nb, indent=indent, ensure_ascii=False) + '\n')
    print('joined', len(pages), 'pages and', len(notebooks), 'notebooks')
