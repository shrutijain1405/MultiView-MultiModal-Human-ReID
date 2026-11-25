"""Numerical selection and approval gates, independent of scene appearance."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from thermal_mosaic.cli import approve_command, parser, select_preprocessing_variant


def summary(passes=(6,9,10), pairs=12):
    return {'config':{}, 'ordinary_pair_aggregates':[
        {'variant':v,'pairs':pairs,'diagnostic_passes':p}
        for v,p in zip(('raw','clahe','gaussian_clahe'),passes)]}


class AutomaticPreprocessingTests(unittest.TestCase):
    def test_simplest_competitive_enhancement_from_fixed_rule(self):
        variant, rule=select_preprocessing_variant(summary())
        self.assertEqual(variant,'clahe')
        self.assertTrue(rule['complies_with_automatic_selection_policy'])
        self.assertFalse(rule['uses_visual_review'])

    def test_tie_retains_raw(self):
        self.assertEqual(select_preprocessing_variant(summary((9,10,10)))[0],'raw')

    def test_scene_metadata_and_edited_recommendation_do_not_select_variant(self):
        a=summary(); b=summary()
        b.update(video={'path':'different_site.mp4','width':1920},
                 recommendation={'variant':'gaussian_clahe'},
                 timestamp_gap_aggregates=[{'variant':'raw','diagnostic_passes':999}])
        self.assertEqual(select_preprocessing_variant(a),select_preprocessing_variant(b))

    def test_insufficient_or_failed_evidence_remains_inconclusive(self):
        for s in (summary((1,2,3),pairs=4),summary((1,2,3),pairs=12)):
            with self.assertRaisesRegex(ValueError,'inconclusive'):
                select_preprocessing_variant(s)

    def test_explicit_override_is_not_mislabelled_as_automatic(self):
        variant,rule=select_preprocessing_variant(summary(),'gaussian_clahe')
        self.assertEqual(variant,'gaussian_clahe')
        self.assertFalse(rule['complies_with_automatic_selection_policy'])

    def test_cli_defaults_to_automatic_selection(self):
        args=parser().parse_args(['approve','--run','.','--stage','preprocessing'])
        self.assertEqual(args.variant,'auto')

    def test_approval_records_rule_and_inconclusive_approval_does_not_write(self):
        for counts, expect_success in (((6,9,10),True),((1,2,3),False)):
            with self.subTest(counts=counts), tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp); out=run/'reviews/preprocessing';out.mkdir(parents=True)
                state={'latest_review':'preprocessing','reviews':{'preprocessing':{
                    'status':'awaiting_approval','directory':'reviews/preprocessing'}}}
                (run/'workflow.json').write_text(json.dumps(state))
                before=(run/'workflow.json').read_bytes()
                (out/'summary.json').write_text(json.dumps(summary(counts)))
                args=SimpleNamespace(run=run,stage='preprocessing',review=None,variant='auto',note='User approval')
                with patch('thermal_mosaic.cli.read_state',return_value=state),contextlib.redirect_stdout(io.StringIO()):
                    if expect_success:
                        approve_command(args)
                        selection=json.loads((run/'selected_preprocessing.json').read_text())
                        self.assertEqual(selection['variant'],'clahe')
                        self.assertEqual(selection['selection_rule']['method'],'fixed_candidate_pass_count_v1')
                        self.assertEqual(len(selection['review_summary_sha256']),64)
                        self.assertFalse((run/'tracking').exists())
                    else:
                        with self.assertRaisesRegex(ValueError,'inconclusive'):approve_command(args)
                        self.assertEqual((run/'workflow.json').read_bytes(),before)
                        self.assertFalse((run/'selected_preprocessing.json').exists())
