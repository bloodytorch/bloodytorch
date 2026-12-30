#!/usr/bin/env python3
"""Checks that the Blood examples in the docs, and optionally on the website, still compile.

    python3 tools/snippets/check.py                                # the Markdown files
    python3 tools/snippets/check.py --site ../bloodytorch.github.io  # and the website

Most examples are fragments that use names they don't define, such as `params` or `rng`. Each
one is copied into a function of a `*.blood.in` file next to this script, between the lines

    // >>> torch/nn/README.md#2
    ...the example, exactly as the page shows it...
    // <<<

whose parameters give those names their types. `#2` counts the Blood examples of that page from 1.
One block can name several examples that read the same. An example that is a whole program, one
that starts with `///` or `namespace`, needs no copy: it is built as it is. Manifest fragments
(`Dep {`, `Package {`) and the website's PyTorch examples are skipped.

The script fails if an example has no copy, if a copy no longer reads like its example, or if
`blood check` or `blood build` fails. It works on a copy of the working tree in a temporary folder,
so nothing in the checkout changes. The `.blood.in` files go into `torch/examples` and
`torch/cuda/examples` there, by the namespace they declare; `torch/cuda/examples` needs no GPU to
build.
"""
import argparse
import html
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FENCE = re.compile(r'^```blood\n(.*?)^```', re.S | re.M)
PRE = re.compile(r'<pre class="code"[^>]*>(.*?)</pre>', re.S)
BLOCK = re.compile(r'^( *)// >>> ([^\n]+)\n(.*?)^\1// <<<$', re.S | re.M)


def markdown_examples():
    out = {}
    for path in sorted(subprocess.run(['git', 'ls-files', '*.md'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()):
        for n, text in enumerate(FENCE.findall((ROOT / path).read_text()), 1):
            out[f'{path}#{n}'] = text.rstrip('\n')
    return out


def site_examples(site):
    out = {}
    for page in sorted(site.glob('*.html')):
        s, n = page.read_text(), 0
        for m in PRE.finditer(s):
            text = html.unescape(re.sub(r'<[^>]+>', '', m.group(1))).rstrip('\n')
            # The PyTorch side of a comparison follows a "PyTorch" tag.
            if not text or s[:m.start()].rstrip().endswith('PyTorch</span>'):
                continue
            n += 1
            out[f'site:{page.name}#{n}'] = text
    return out


def copies():
    out = {}
    for path in sorted(HERE.glob('*.blood.in')):
        for m in BLOCK.finditer(path.read_text()):
            indent, names, body = m.group(1), m.group(2).split(), m.group(3)
            lines = [l[len(indent):] if l.startswith(indent) else l.lstrip() for l in body.rstrip('\n').split('\n')]
            for name in names:
                out[name] = (path.name, '\n'.join(lines))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--site', type=pathlib.Path, help='a checkout of bloodytorch.github.io')
    args = ap.parse_args()
    examples = markdown_examples()
    if args.site:
        examples.update(site_examples(args.site))
    have = copies()
    problems, programs, skipped = [], [], []
    for name, text in examples.items():
        if text.startswith(('Dep {', 'Package {')):
            skipped.append(name)
        elif text.startswith(('///', 'namespace')):
            programs.append((name, text))
        elif name not in have:
            problems.append(f'{name}: no copy in tools/snippets/*.blood.in:\n{text}')
        elif have[name][1] != text:
            problems.append(f'{name}: the copy in {have[name][0]} no longer reads like it')
    if args.site is None:
        have = {k: v for k, v in have.items() if not k.startswith('site:')}
    for name in sorted(set(have) - set(examples)):
        problems.append(f'{name}: copied in {have[name][0]}, but no such example exists')
    if problems:
        print('\n\n'.join(problems))
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        tree = pathlib.Path(tmp) / 'tree'
        files = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split('\n')
        for f in filter(None, files):
            if (ROOT / f).is_file():
                (tree / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / f, tree / f)
        entries = []
        for path in sorted(HERE.glob('*.blood.in')):
            text = path.read_text()
            space = re.search(r'^namespace (\S+)', text, re.M).group(1)
            folder = 'torch/cuda/examples' if space.startswith('torch.cuda.examples.') else 'torch/examples'
            (tree / folder / path.name.replace('.blood.in', '_snippets.blood')).write_text(text)
            if re.search(r'^pub fn main\(', text, re.M):
                entries.append(f'{space}.main')
        for n, (name, text) in enumerate(programs, 1):
            space = f'torch.examples.snippet_program_{n}'
            text = re.sub(r'^namespace \S+', f'namespace {space}', text, count=1, flags=re.M)
            (tree / 'torch/examples' / f'snippet_program_{n}.blood').write_text(f'// {name}\n{text}\n')
            entries.append(f'{space}.main')
        failed = False
        for folder in ['torch/examples', 'torch/cuda/examples']:
            r = subprocess.run(['blood', 'check', folder], cwd=tree, capture_output=True, text=True)
            print(f'blood check {folder}: {"ok" if r.returncode == 0 else "FAILED"}')
            if r.returncode != 0:
                print(r.stdout + r.stderr)
                failed = True
        for entry in entries:
            r = subprocess.run(['blood', 'build', entry, '-o', str(pathlib.Path(tmp) / entry)], cwd=tree, capture_output=True, text=True)
            print(f'blood build {entry}: {"ok" if r.returncode == 0 else "FAILED"}')
            if r.returncode != 0:
                print(r.stdout + r.stderr)
                failed = True
    print(f'{len(examples)} examples: {len(examples) - len(programs) - len(skipped)} fragments, {len(programs)} programs, {len(skipped)} skipped ({", ".join(skipped) or "none"})')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
