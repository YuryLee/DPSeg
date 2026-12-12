"""Repository checks using only committed artifacts and the Python standard library."""
import csv
import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit

from tools.publish_course_cumulative_tables import (
    accuracy_table, efficiency_table, update_translated_table,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'docs/results'


class PublicResultsTests(unittest.TestCase):
    def test_tables_match_frozen_metrics_in_both_languages(self):
        accuracy = json.loads((RESULTS / 'course_ablation_swinl_current.json').read_text())
        efficiency = json.loads((RESULTS / 'course_efficiency_swinl_current.json').read_text())
        self.assertEqual(accuracy['images'], 2112)
        self.assertEqual(efficiency['protocol']['merge_strategy'], 'global_guard_edge_consensus')
        zh, en = (ROOT / 'README.md').read_text(), (ROOT / 'README.en.md').read_text()
        for table, heading in ((accuracy_table(accuracy), '| Method | APₛ'),
                               (efficiency_table(efficiency['results']), '| Configuration | Parameters (M)')):
            self.assertIn(table, zh)
            self.assertEqual(update_translated_table(en, heading, table), en)
        with (ROOT / 'project-page/dist/results.csv').open() as f:
            download = list(csv.DictReader(f))
        self.assertEqual(len(download), 5)
        for i, row in enumerate(download):
            self.assertEqual(row['stage'], f'S{i}')
            for metric in ('mask_ap_small', 'mask_ar_small', 'mask_ap'):
                self.assertAlmostEqual(float(row[metric]), accuracy['results'][i]['metrics'][metric])
            self.assertAlmostEqual(float(row['ms_per_image']), efficiency['results'][i]['mean_ms'])
            self.assertAlmostEqual(float(row['fps']), efficiency['results'][i]['fps'])

    def test_large_release_matches_inference_config(self):
        release = json.loads((RESULTS / 'model_weights_large_upload.json').read_text())
        config = json.loads((ROOT / 'artifacts/protocols/dpseg_large.json').read_text())
        self.assertTrue(release['public'])
        remote = {row['filename']: row for row in release['assets']}
        self.assertEqual(set(config['weights']), {'rgb', 'base', 'heads'})
        for row in config['weights'].values():
            public = remote['swin-large/' + Path(row['path']).name]
            self.assertEqual(public['bytes'], row['bytes'])
            self.assertEqual(public['sha256'], row['sha256'])

    def test_internal_document_links(self):
        documents = [ROOT / 'README.md', ROOT / 'README.en.md', ROOT / 'tools/README.md',
                     *sorted((ROOT / 'docs').rglob('*.md')), *sorted((ROOT / 'project-page').rglob('*.md'))]
        for doc in documents:
            code = False
            for line_no, line in enumerate(doc.read_text().splitlines(), 1):
                if line.startswith(('```', '~~~')):
                    code = not code
                if code:
                    continue
                for target in re.findall(r'\]\(([^()\s]+)\)', line):
                    url = urlsplit(target)
                    if url.scheme or url.netloc:
                        continue
                    local = (doc.parent / unquote(url.path)).resolve() if url.path else doc
                    reason = f'{doc.relative_to(ROOT)}:{line_no} -> {target}'
                    self.assertTrue(local.is_relative_to(ROOT), reason)
                    self.assertNotIn(local.relative_to(ROOT).parts[0], {'reports', 'outputs', 'pretrained', 'deliverables'}, reason)
                    self.assertTrue(local.exists(), reason)
                    if url.fragment and local.suffix == '.md':
                        headings = re.findall(r'^#+ (.+)$', local.read_text(), flags=re.MULTILINE)
                        slugs = {re.sub(r'[^\w\s-]', '', h.lower()).replace(' ', '-') for h in headings}
                        self.assertIn(unquote(url.fragment), slugs, reason)


if __name__ == '__main__':
    unittest.main()
