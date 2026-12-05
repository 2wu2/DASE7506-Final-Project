"""Pinned, evaluation-only public benchmark backup. Never execute upstream code.

This module is separate from training data generation. OptiGuide explicitly
prohibits using repository contents for model training; preserve that boundary.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from .io import read_jsonl, write_json, write_jsonl

OPTIGUIDE = '3da334a48c68af9f82035d6dece9e952a46626a9'
ORLM = '33bc47d0a1d1710d24ab839118bdf4cb89b9e31b'
INDUSTRY = 'b00811923f167cdf4ae1677c33cd61d4eea78f48'


def download(root):
    import requests
    root = Path(root)
    if (root / 'manifest.json').exists():
        return verify(root)
    session = requests.Session()
    session.headers['User-Agent'] = 'DASE7506-academic-benchmark-backup'
    records = []

    def fetch(url, local, git_blob=None):
        response = session.get(url, timeout=60)
        response.raise_for_status()
        content = response.content
        if git_blob:
            actual = hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest()
            if actual != git_blob:
                raise ValueError(f'Git blob mismatch: {local}')
        path = root / local
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        records.append({'path': local, 'url': url, 'bytes': len(content),
                        'sha256': hashlib.sha256(content).hexdigest(), 'git_blob': git_blob})
        return content

    for repo, commit, directory in [('microsoft/OptiGuide', OPTIGUIDE, 'optiguide'),
                                    ('Cardinal-Operations/ORLM', ORLM, 'orlm_reference')]:
        tree_url = f'https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1'
        response = session.get(tree_url, timeout=60)
        response.raise_for_status()
        tree = response.json()
        if tree.get('truncated') or tree['sha'] != commit:
            raise ValueError('Incomplete or mismatched repository tree')
        for entry in tree['tree']:
            p = entry['path']
            if directory == 'optiguide':
                wanted = p in {'README.md', 'LICENSE', 'what-if/README.md',
                               'what-if/LICENSE', 'what-if/download.py',
                               'what-if/optiguide/optiguide.py',
                               'what-if/optiguide/__init__.py',
                               'what-if/optiguide/version.py'} or p.startswith('what-if/benchmark/')
            else:
                wanted = p in {'README.md', 'LICENSE', 'requirements.txt',
                               'eval/generate.py', 'eval/execute.py', 'scripts/eval.all.sh'}
            if wanted and entry['type'] == 'blob':
                fetch(f'https://raw.githubusercontent.com/{repo}/{commit}/{p}',
                      f'{directory}/upstream/{p}', entry['sha'])

    for p in ['IndustryOR.json', 'README.md']:
        fetch(f'https://huggingface.co/datasets/CardinalOperations/IndustryOR/resolve/{INDUSTRY}/{p}',
              f'industryor/upstream/{p}')

    opt_inputs, opt_refs, applications = [], [], {}
    for path in sorted((root / 'optiguide/upstream/what-if/benchmark/QAs').glob('*.json')):
        app = path.name.removesuffix('.benchmark.json')
        questions = json.loads(path.read_text(encoding='utf-8'))['questions']
        families = set()
        for i, question in enumerate(questions):
            identity = f'optiguide:{app}:{i:04d}'
            family = app + ':' + question['raw_question_hash']
            families.add(family)
            opt_inputs.append({'id': identity, 'application': app, 'family_id': family,
                               'question': question['QUESTION'], 'type': question.get('TYPE'),
                               'source_index': i, 'source_file': str(path.relative_to(root)).replace('\\', '/')})
            # Keep targets separate from the model-facing index.
            opt_refs.append({'id': identity, 'gt_execution_result': question.get('GT EXEC RESULT'),
                             'data_code': question.get('DATA CODE'),
                             'constraint_code': question.get('CONSTRAINT CODE')})
        applications[app] = {'questions': len(questions), 'macro_families': len(families),
                             'missing_type_labels': sum('TYPE' not in q for q in questions)}
    write_jsonl(root / 'optiguide/evaluation_inputs.jsonl', opt_inputs)
    write_jsonl(root / 'optiguide/references_DO_NOT_PROMPT.jsonl', opt_refs)

    industry = json.loads((root / 'industryor/upstream/IndustryOR.json').read_text(encoding='utf-8'))
    write_jsonl(root / 'industryor/evaluation_inputs.jsonl',
                [{'id': f'industryor:{x["id"]}', 'question': x['en_question'],
                  'difficulty': x['difficulty']} for x in industry])
    write_jsonl(root / 'industryor/references_DO_NOT_PROMPT.jsonl',
                [{'id': f'industryor:{x["id"]}', 'optimal_value': x['en_answer']} for x in industry])
    generated = []
    for p in sorted(root.glob('*/**/*.jsonl')):
        content = p.read_bytes()
        generated.append({'path': str(p.relative_to(root)).replace('\\', '/'),
                          'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)})
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'evaluation_only': True,
                'upstream_optiguide_commit': OPTIGUIDE, 'upstream_orlm_commit': ORLM,
                'upstream_industryor_revision': INDUSTRY, 'downloads': records,
                'derived_indexes': generated,
                'optiguide': {'applications': applications, 'questions': len(opt_inputs),
                             'families': len({x['family_id'] for x in opt_inputs}),
                             'answer_results_missing': sum(x['gt_execution_result'] is None for x in opt_refs)},
                'industryor': {'questions': len(industry),
                               'difficulty': dict(Counter(x['difficulty'] for x in industry))},
                'evaluation_executed': False,
                'terms': {'optiguide': 'MIT plus upstream evaluation-only/no-training prohibition; preserve README.',
                          'industryor': 'CC-BY-NC-4.0 (dataset), ORLM reference code Apache-2.0.'}}
    write_json(root / 'manifest.json', manifest)
    verify(root)
    return manifest


def verify(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    for entry in manifest['downloads'] + manifest['derived_indexes']:
        content = (root / entry['path']).read_bytes()
        if len(content) != entry['bytes'] or hashlib.sha256(content).hexdigest() != entry['sha256']:
            raise ValueError(f'Backup corrupted: {entry["path"]}')
    opt = read_jsonl(root / 'optiguide/evaluation_inputs.jsonl')
    ind = read_jsonl(root / 'industryor/evaluation_inputs.jsonl')
    assert len(opt) == manifest['optiguide']['questions']
    assert len(ind) == manifest['industryor']['questions'] == 100
    assert len({x['id'] for x in opt}) == len(opt)
    assert len({x['id'] for x in ind}) == len(ind)
    assert all(not ({'DATA CODE', 'CONSTRAINT CODE', 'GT EXEC RESULT', 'en_answer', 'optimal_value'} & x.keys()) for x in opt + ind)
    return {'verified': True, 'downloaded_files': len(manifest['downloads']),
            'optiguide': manifest['optiguide'], 'industryor': manifest['industryor'],
            'evaluation_executed': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--root', default='external_benchmarks')
    args = parser.parse_args()
    report = download(args.root) if args.download else verify(args.root)
    print(json.dumps({k: v for k, v in report.items() if k not in {'downloads', 'derived_indexes'}}, indent=2))


if __name__ == '__main__':
    main()
