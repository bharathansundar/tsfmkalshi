"""Run upstream scientific checks and category-aware presentation checks."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tomllib
import unittest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--deck', action='store_true')
    args = parser.parse_args()
    source, root = args.source.resolve(), args.root.resolve()
    sys.path.insert(0, str(source))
    import marketstudy
    marketstudy.ROOT = root
    marketstudy.CFG = tomllib.loads((root/'study.toml').read_text())
    marketstudy.DATA, marketstudy.RESULTS, marketstudy.FIGS = (root/name for name in ['data','results','figs'])
    spec = importlib.util.spec_from_file_location('upstream_tests', source/'tests/test_study.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite = unittest.TestSuite()
    for name in ['ClockTests', 'ScoreTests']:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(getattr(module, name)))
    for name in ['test_rank_and_temporal_split', 'test_selection_and_headline']:
        suite.addTest(module.PublishedRun(name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError('Upstream scientific verification failed')
    report = dict(category=marketstudy.CFG['category'], upstream_scientific_tests=result.testsRun,
                  upstream_scientific_tests_passed=True, deck_checked=False)
    if args.deck:
        import pymupdf
        with pymupdf.open(root/'slides/main-template.pdf') as template, pymupdf.open(root/'slides/presentation.pdf') as deck:
            assert len(deck) == len(template) == 24
            for page, (before, after) in enumerate(zip(template, deck)):
                expected = before.get_text().splitlines()[0]
                if page == 5:
                    expected = f"Data: Kalshi {marketstudy.CFG['category']} markets"
                actual = after.get_text().splitlines()[0]
                # Redacted/reinserted text may be later in PDF extraction order.
                if page == 5:
                    assert expected in after.get_text(), (page, expected)
                else:
                    assert actual == expected, (page, expected, actual)
                assert 'FIGURE TO PRODUCE' not in after.get_text()
                assert '[answer]' not in after.get_text()
            assert '19 / 19' in deck[-1].get_text()
        report.update(deck_checked=True, pages=24, order_preserved=True,
                      permitted_title_change='Data slide category label only')
    report['saved_files_sha256'] = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in ['data','results','slides'] for path in (root/folder).glob('*') if path.is_file()}
    (root/'logs').mkdir(exist_ok=True)
    (root/'logs/verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='saved_files_sha256'},indent=2))


if __name__ == '__main__':
    main()
