"""Recipe boundary checks: campaign roots, clean source and non-overwriting entry points."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from analysis.postprocess.modes import _checked_output_path
from scripts.mva.bhive_slim_training_jobs import publish_recipe_paths, write_jobs
from scripts.mva.split_slim import prepare_split
from tests.test_slim_pipeline import SlimFixture, YEAR


class CampaignPaths(unittest.TestCase):
    def test_wrong_or_nested_campaign_root_is_refused(self):
        args = {'output_path': '/tmp/campaign/outputs/wf__train/2022postEE/tt'}
        self.assertEqual(_checked_output_path(args, '/tmp/campaign'), Path(args['output_path']))
        for root in ('/tmp/other', '/tmp', '/tmp/campaign/outputs'):
            with self.assertRaises(ValueError):
                _checked_output_path(args, root)

    def test_recipe_paths_never_replace_existing_artifacts(self):
        with tempfile.TemporaryDirectory() as t:
            split = Path(t); jobs = split / 'jobs'; jobs.mkdir()
            for name in ('folds.sub', 'export.sh', 'register.sh'):
                (jobs / name).write_text('prepared')
            publish_recipe_paths(split, jobs)
            for name in ('folds.sub', 'export.sh', 'register.sh'):
                self.assertEqual((split / name).resolve(), jobs / name)
            with self.assertRaises(FileExistsError):
                publish_recipe_paths(split, jobs)


class TrainingSourceGuard(SlimFixture):
    def test_dirty_source_stops_before_any_training(self):
        import json
        split = self.root / 'split_guard'
        info = prepare_split([self.source()], self.cfg, self.route, 'A', split, luminosities={YEAR: 100.})
        info.update(workflow='slim', input_manifest_sha256='input')
        (split / 'split_manifest.json').write_text(json.dumps(info))
        bhive = self.root / 'bhive'; bhive.mkdir()
        subprocess.run(['git', 'init', '-q', str(bhive)], check=True)
        (bhive / 'config.yml').write_text('clean')
        subprocess.run(['git', '-C', str(bhive), 'add', '.'], check=True)
        subprocess.run(['git', '-C', str(bhive), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                        '-c', 'commit.gpgsign=false', 'commit', '-qm', 'fixture'], check=True)
        commit = subprocess.check_output(['git', '-C', str(bhive), 'rev-parse', 'HEAD'], text=True).strip()
        jobs = self.root / 'jobs_guard'
        write_jobs(split, bhive, commit, self.root / 'data', jobs, self.root / 'analysis', 'slim')
        (bhive / 'config.yml').write_text('changed')
        proc = subprocess.run(['bash', str(jobs / 'fold_job.sh'), '0'], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn('dirty b-hive source', proc.stderr)
        self.assertFalse((self.root / 'data').exists())


class AnalysisFitGuard(unittest.TestCase):
    def test_stale_analysis_policy_is_refused_before_combine(self):
        import json
        from scripts.combine.run_expected_limits import check_input_card, InferenceError
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            shapes = t / 'templates.root'; shapes.write_bytes(b'not opened by this identity check')
            card = t / 'datacard.txt'
            card.write_text(f"""imax 1
jmax 1
kmax *
shapes * * {shapes} $CHANNEL_$PROCESS $CHANNEL_$PROCESS_$SYSTEMATIC
bin SR
observation 5
bin SR SR
process hplusc tt
process 0 1
rate 1 5
xsec_hplusc_3FS_4FS shape 1 -
rate_tt rateParam * tt 1 [0,5]
* autoMCStats 10
""")
            policy = t / 'template_policy.json'
            fresh = dict(signal_arm='A', diagnostic_model=False)
            policy.write_text(json.dumps(fresh))
            check_input_card('2022postEE', card, 'A', 'analysis', 'tt')
            policy.write_text(json.dumps(dict(fresh, stale_model='old tagged selection')))
            with self.assertRaisesRegex(InferenceError, 'stale model'):
                check_input_card('2022postEE', card, 'A', 'analysis', 'tt')
            # explicit opt-in (diagnostic STALE limits): accepted, and the stale label is kept in the record
            _, rec = check_input_card('2022postEE', card, 'A', 'analysis', 'tt', allow_stale=True)
            self.assertEqual(rec['template_policy']['stale_model'], 'old tagged selection')


if __name__ == '__main__':
    unittest.main()
