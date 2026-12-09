"""How many lines of the pages and of the tutorials continue a paragraph or a list item.

Run it with `python plan/part2/established/forced_line_breaks.py` from the root of the repository.
It takes less than a second.

The script is behind rule 9 of `plan/part2/README.md` ("How to use this plan"). On 7 Dec 2026 the
owner decided that a text of Part 2 has no forced line break inside a paragraph or a list item, in
a Markdown file and in a Markdown cell of a tutorial (the twenty-first answer). The script counts
the lines that continue a paragraph or a list item of the line before. A line of a code block, a
line of a display formula between `$$` lines, a row of a table, a heading, a fence `:::` of an
admonition, a line of HTML, the first line of a list item, a quotation and a line after two spaces
at the end of a line are not counted. The display formulas, the fences and the lines of HTML are
no paragraphs. The session that joined the lines on 9 Dec 2026 added them to the list. Step P-13 is done for this rule when every count of a page
and of a tutorial is 0. The older entries of `CHANGELOG.md` keep their line breaks.

The output of the run of 7 Dec 2026, at commit 1b49b14 for the pages and the tutorials:

reference/ANATOMY.md: 241 lines, 52 continue a paragraph or a list item
reference/INTERNALS.md: 405 lines, 262 continue a paragraph or a list item
reference/MESSAGES.md: 1042 lines, 694 continue a paragraph or a list item
reference/PARAMETERS.md: 383 lines, 29 continue a paragraph or a list item
reference/TESTING.md: 236 lines, 19 continue a paragraph or a list item
reference/THEORY.md: 1268 lines, 776 continue a paragraph or a list item
reference/USING.md: 1783 lines, 822 continue a paragraph or a list item
README.md: 140 lines, 10 continue a paragraph or a list item
CONTRIBUTING.md: 69 lines, 27 continue a paragraph or a list item
tutorials/01_Why_Information.ipynb: 19 Markdown cells, 134 lines continue a paragraph or a list item
tutorials/02_Your_First_Number.ipynb: 24 Markdown cells, 236 lines continue a paragraph or a list item
tutorials/03_Which_Quantity.ipynb: 19 Markdown cells, 167 lines continue a paragraph or a list item
tutorials/04_Preparing_Your_Data.ipynb: 30 Markdown cells, 125 lines continue a paragraph or a list item
tutorials/05_Estimator_And_Architecture.ipynb: 15 Markdown cells, 115 lines continue a paragraph or a list item
docs/figures/readme_figures.ipynb: 8 Markdown cells, 24 lines continue a paragraph or a list item

The output of the run of 9 Dec 2026, after item 6 of P-13 joined the lines: every page and every tutorial
gives 0.
"""
import glob
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[3]     # the root of the repository
PAGES = sorted(glob.glob('reference/*.md', root_dir=ROOT)) + ['README.md', 'CONTRIBUTING.md']
NOTEBOOKS = sorted(glob.glob('tutorials/*.ipynb', root_dir=ROOT)) + ['docs/figures/readme_figures.ipynb']
STARTS_A_BLOCK = ('|', '#', '- ', '* ', '>', ':::', '<', '$$')
# A line that no line continues: a row of a table, a heading, a fence and a line of HTML.
CLOSED = ('|', '#', '```', ':::', '<', '$$')


def continued_lines(text: str) -> int:
    """The number of lines of `text` that continue a paragraph or a list item."""
    lines = text.split('\n')
    in_code = in_formula = False
    count = 0
    for before, line in zip(lines, lines[1:]):
        if line.strip().startswith('```'):
            in_code = not in_code
            continue
        # A display formula runs from a line that starts with $$ to the line that ends with $$.
        if in_formula:
            in_formula = not line.strip().endswith('$$')
            continue
        if line.strip().startswith('$$'):
            in_formula = not (len(line.strip()) > 2 and line.strip().endswith('$$'))
            continue
        if in_code or not line.strip() or not before.strip():
            continue
        if line.lstrip().startswith(STARTS_A_BLOCK) or re.match(r'\s*\d+\.\s', line):
            continue
        if before.lstrip().startswith(CLOSED) or before.endswith('  '):
            continue
        count += 1
    return count


if __name__ == '__main__':
    for path in PAGES:
        text = (ROOT / path).read_text()
        print(f"{path}: {len(text.splitlines())} lines, {continued_lines(text)} continue a paragraph or a "
              f"list item")
    for path in NOTEBOOKS:
        cells = [cell for cell in json.loads((ROOT / path).read_text())['cells']
                 if cell['cell_type'] == 'markdown']
        count = sum(continued_lines(''.join(cell['source'])) for cell in cells)
        print(f"{path}: {len(cells)} Markdown cells, {count} lines continue a paragraph or a list item")
