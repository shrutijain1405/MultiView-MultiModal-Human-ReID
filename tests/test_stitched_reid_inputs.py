import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from stitched_reid import prepare_views
from stitched_reid.appearance_data import validate_score_coverage


class StitchedReidInputsTests(TestCase):
    def test_prepare_passes_all_size_filtered_tracklets_to_mapping(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tracklets = root / 'tracklets.jsonl'
            observations = ''.join(json.dumps({'tracklet_id': label}) + '\n' for label in ('low', 'high'))
            tracklets.write_text(observations)
            scores = root / 'scores.jsonl'
            values = {f'view-{view}:{label}': confidence for view in ('a', 'b')
                      for label, confidence in (('low', 0.0), ('high', 0.9))}
            scores.write_text(''.join(json.dumps({'request_id': key, 'score_yes': confidence}) + '\n'
                                      for key, confidence in values.items()))
            (root / 'summary.json').write_text('{}')
            videos = [root / name for name in ('a.mp4', 'b.mp4')]
            vocabulary = root / 'vocabulary.bin'
            for path in (*videos, vocabulary):
                path.touch()
            output = root / 'prepared'

            def prepare(*arguments):
                view = arguments[arguments.index('--output') + 1]
                source = arguments[arguments.index('--tracklets') + 1]
                target = view / 'tracklets'
                target.mkdir(parents=True)
                (target / 'observations.jsonl').write_bytes(source.read_bytes())
                (target / 'manifest.json').write_text(json.dumps({'audit': {'retained_tracklet_count': 2}}))

            with (patch.object(prepare_views, 'run_workflow', side_effect=prepare),
                  patch.object(prepare_views, 'invoke'),
                  patch.object(prepare_views, 'match_scores', return_value=values),
                  patch.object(prepare_views, 'reconstruct') as reconstruct):
                prepare_views.main([
                    '--video-a', str(videos[0]), '--video-b', str(videos[1]), '--vocab-tree', str(vocabulary),
                    '--output', str(output), '--tracklets-a', str(tracklets), '--tracklets-b', str(tracklets),
                    '--scores', str(scores),
                ])
            for view in ('view-a', 'view-b'):
                self.assertEqual((output / view / 'tracklets' / 'observations.jsonl').read_text(), observations)
            self.assertEqual(reconstruct.call_count, 2)
            self.assertEqual(json.loads((output / 'prepared-views.json').read_text())['retained_tracklets'],
                             {'view-a': 2, 'view-b': 2})

    def test_score_coverage_detects_legacy_filtered_mapping(self):
        scores = {('A', 'low'): {'score_yes': 0.02}, ('B', 'high'): {'score_yes': 0.91}}
        validate_score_coverage(set(scores), scores)
        with self.assertRaisesRegex(ValueError, r'Scored tracklets missing from the mapped-view inputs \(1\)'):
            validate_score_coverage({('B', 'high')}, scores)
