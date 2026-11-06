import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from maexp.core.config import load_config
from maexp.runners.simulation import run_simulation
from helpers import write_fixture
from maexp.__main__ import main


def events(directory):
    return [json.loads(line) for line in (directory / 'steps.jsonl').read_text().splitlines()]


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_each_physical_step_and_reset_have_a_frame(self):
        config = load_config(write_fixture(self.root))
        directory = run_simulation(config)
        frames = sorted(directory.rglob('step_*.png'))
        self.assertEqual([frame.name for frame in frames], ['step_000000.png', 'step_000001.png', 'step_000002.png', 'step_000003.png', 'step_000004.png'])
        log = events(directory)
        self.assertEqual(len(log), 5)
        self.assertTrue(log[-1]['terminated'])
        self.assertEqual(log[-1]['termination_reason'], 'max_steps')
        self.assertEqual(json.loads((directory / 'metadata.json').read_text())['map_name'], 'fixture')
        self.assertTrue((directory / 'config.original.yaml').is_file())
        self.assertTrue((directory / 'config.resolved.yaml').is_file())

    def test_video_contains_saved_frames_and_missing_encoder_leaves_no_run(self):
        config = load_config(write_fixture(self.root, steps=2))
        config['visualization']['video'] = {'enabled': True, 'fps': 10., 'ffmpeg': 'ffmpeg', 'open_on_finish': 'ask'}
        with patch('maexp.visualization.video.check_video_encoder', side_effect=ValueError('missing encoder')):
            with self.assertRaisesRegex(ValueError, 'missing encoder'):
                run_simulation(config)
        self.assertFalse((self.root / 'results').exists())
        from maexp.visualization.video import check_video_encoder
        try:
            check_video_encoder()
        except ValueError as error:
            self.skipTest(str(error))
        directory = run_simulation(config)
        summary = json.loads((directory / 'summary.json').read_text())
        self.assertTrue(Path(summary['video']).is_file())
        probe = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_frames', '-of', 'json', summary['video']], capture_output=True, text=True, check=True)
        self.assertEqual(int(json.loads(probe.stdout)['streams'][0]['nb_read_frames']), summary['frames'])

    def test_opening_video_requires_interactive_explicit_yes(self):
        config = load_config(write_fixture(self.root))
        config['visualization']['video']['enabled'] = True
        (self.root / 'summary.json').write_text(json.dumps({'video': str(self.root / 'exploration.mp4')}))
        for interactive, answer, expected in [(False, 'yes', False), (True, '', False), (True, 'yes', True)]:
            with self.subTest(interactive=interactive, answer=answer), \
                 patch('sys.argv', ['maexp', '--config', 'unused']), \
                 patch('maexp.__main__.load_config', return_value=config), \
                 patch('maexp.__main__.run_simulation', return_value=self.root), \
                 patch('maexp.__main__.sys.stdin.isatty', return_value=interactive), \
                 patch('builtins.input', return_value=answer) as prompt, \
                 patch('builtins.print'), patch('maexp.__main__.webbrowser.open', return_value=True) as opener:
                main()
                self.assertEqual(opener.called, expected)
                self.assertEqual(prompt.called, interactive)

    def test_terminal_frame_is_saved_even_between_save_intervals(self):
        config = load_config(write_fixture(self.root, steps=3))
        config['visualization']['save_every_n_steps'] = 2
        directory = run_simulation(config)
        self.assertEqual([path.name for path in sorted(directory.rglob('step_*.png'))], ['step_000000.png', 'step_000002.png', 'step_000003.png'])

    def test_visualization_does_not_change_trajectory_or_rewards(self):
        config = load_config(write_fixture(self.root))
        config['agents']['initial_states'] = None
        first = run_simulation(config)
        config['visualization']['enabled'] = False
        second = run_simulation(config)
        self.assertNotEqual(first, second)
        self.assertEqual(events(first), events(second))
        self.assertEqual(list(second.rglob('*.png')), [])

    def test_invalid_initialization_does_not_create_a_run_directory(self):
        config = load_config(write_fixture(self.root))
        config['agents']['initial_states'][0][:2] = [-10., -10.]
        with self.assertRaises(ValueError):
            run_simulation(config)
        self.assertFalse((self.root / 'results').exists())

    def test_cli_runs_from_an_unrelated_working_directory(self):
        path = write_fixture(self.root, steps=2, visualize=False)
        environment = dict(os.environ)
        environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[1] / 'src')
        completed = subprocess.run([sys.executable, '-m', 'maexp', '--config', str(path)],
                                   cwd=str(self.root.parent), env=environment, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result['physical_steps'], 2)
        self.assertTrue(Path(result['run_dir']).is_dir())
