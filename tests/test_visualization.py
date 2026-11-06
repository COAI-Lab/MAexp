import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from maexp.core.types import SceneSnapshot
from maexp.visualization.global_map import GlobalRenderer
from maexp.visualization import video


def snapshot():
    return SceneSnapshot(
        map_name='rectangle', bounds=(-0.5, 3.5, -0.5, 2.5), resolution=1.,
        freespace=np.array([[0., 0.], [1., 0.], [2., 0.], [0., 1.]]),
        obstacles=np.array([[3., 0.], [3., 1.], [3., 2.]]),
        explored=np.array([[0., 0.], [1., 0.]]), detected_obstacles=np.array([[3., 0.]]),
        states=np.array([[0., 0., 0., np.pi / 2]]),
        footprints=np.array([[[-.2, -.2], [.2, -.2], [.2, .2], [-.2, .2]]]),
        trajectories=(np.array([[0., 0.], [0., .3]]),),
        collisions=np.array([False]), rewards=np.array([.1]),
        goals=np.array([[2., 1.]]), step=1, episode=0, elapsed=.1, coverage=.5,
        terminated=False, termination_reason=None,
    )


class VisualizationTests(unittest.TestCase):
    def test_headless_render_saves_a_nonempty_fixed_size_png(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'nested' / 'frame.png'
            GlobalRenderer({'width': 6., 'height': 5., 'dpi': 80}).render(snapshot(), path)
            with Image.open(path) as picture:
                self.assertEqual(picture.size, (480, 400))
                self.assertGreater(np.asarray(picture.convert('RGB')).std(), 10)

    def test_render_is_read_only_and_optional_goals_change_the_image(self):
        scene = snapshot()
        states_before = scene.states.copy()
        explored_before = scene.explored.copy()
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / 'goals.png'
            second = Path(directory) / 'without_goals.png'
            GlobalRenderer({'show_goals': True}).render(scene, first)
            GlobalRenderer({'show_goals': False}).render(scene, second)
            self.assertNotEqual(first.read_bytes(), second.read_bytes())
        np.testing.assert_array_equal(scene.states, states_before)
        np.testing.assert_array_equal(scene.explored, explored_before)


class VideoExportTests(unittest.TestCase):
    def encoder_tools(self):
        ffmpeg = shutil.which('ffmpeg')
        ffprobe = shutil.which('ffprobe')
        if not ffmpeg or not ffprobe:
            self.skipTest('ffmpeg and ffprobe are required for video integration tests')
        return ffmpeg, ffprobe

    def test_exports_every_saved_frame_in_numeric_order_at_playback_fps(self):
        ffmpeg, ffprobe = self.encoder_tools()
        with tempfile.TemporaryDirectory(prefix="video's frames ") as directory:
            root = Path(directory)
            frames = root / 'frames'
            frames.mkdir()
            # Lexical ordering would place step_10 before step_2; gaps must not stop export.
            for name, color in [('step_10.png', 'green'), ('step_2.png', 'red'),
                                ('step_100.png', 'blue')]:
                Image.new('RGB', (17, 19), color).save(frames / name)
            Image.new('RGB', (17, 19), 'white').save(frames / 'preview.png')
            before = {p.name: p.read_bytes() for p in frames.iterdir()}
            output = root / 'movie.mp4'
            self.assertEqual(video.export_video(frames, output, 7.5, ffmpeg), output)
            result = subprocess.run(
                [ffprobe, '-v', 'error', '-select_streams', 'v:0',
                 '-show_entries', 'stream=codec_name,pix_fmt,width,height,nb_frames,r_frame_rate',
                 '-of', 'json', str(output)], check=True, capture_output=True, text=True,
            )
            stream = json.loads(result.stdout)['streams'][0]
            self.assertEqual(stream['codec_name'], 'h264')
            self.assertEqual(stream['pix_fmt'], 'yuv420p')
            self.assertEqual((stream['width'], stream['height']), (18, 20))
            self.assertEqual(stream['nb_frames'], '3')
            self.assertEqual(stream['r_frame_rate'], '15/2')
            decoded = subprocess.run(
                [ffmpeg, '-v', 'error', '-i', str(output), '-f', 'rawvideo',
                 '-pix_fmt', 'rgb24', '-threads', '2', '-'], check=True, capture_output=True,
            ).stdout
            pixels = np.frombuffer(decoded, dtype=np.uint8).reshape(3, 20, 18, 3)
            self.assertEqual(pixels[:, :19, :17].mean(axis=(1, 2)).argmax(axis=1).tolist(),
                             [0, 1, 2])
            self.assertEqual({p.name: p.read_bytes() for p in frames.iterdir()}, before)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['frames', 'movie.mp4'])

    def test_invalid_fps_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'movie.mp4'
            for fps in [0, -1, float('nan'), float('inf'), True, False, '10']:
                with self.subTest(fps=fps), self.assertRaisesRegex(ValueError, 'fps'):
                    video.export_video(root, output, fps)
                self.assertFalse(output.exists())

    def test_empty_frames_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'movie.mp4'
            with self.assertRaisesRegex(ValueError, 'frame|PNG'):
                video.export_video(root, output, 10)
            self.assertFalse(output.exists())

    def test_mismatched_dimensions_do_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new('RGB', (17, 19)).save(root / 'step_000001.png')
            Image.new('RGB', (19, 19)).save(root / 'step_000007.png')
            output = root / 'movie.mp4'
            with self.assertRaisesRegex(ValueError, 'dimension|size'):
                video.export_video(root, output, 10)
            self.assertFalse(output.exists())

    def test_missing_encoder_has_a_clear_preflight_error(self):
        with self.assertRaisesRegex(ValueError, 'ffmpeg|FFmpeg'):
            video.check_video_encoder('/missing/maexp-ffmpeg')

    def test_preflight_resolves_installed_h264_encoder(self):
        ffmpeg, _ = self.encoder_tools()
        self.assertEqual(Path(video.check_video_encoder(ffmpeg)).resolve(), Path(ffmpeg).resolve())

    def test_missing_h264_codec_has_a_clear_preflight_error(self):
        with tempfile.TemporaryDirectory() as directory:
            encoder = Path(directory) / 'ffmpeg'
            encoder.write_text('#!' + sys.executable + '\nprint(" V..... png PNG encoder")\n')
            encoder.chmod(0o755)
            with self.assertRaisesRegex(ValueError, 'libx264|H.264'):
                video.check_video_encoder(str(encoder))

    def test_encoder_failure_preserves_existing_output_and_cleans_temporary_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames = root / 'frames'
            frames.mkdir()
            Image.new('RGB', (17, 19)).save(frames / 'step_000003.png')
            encoder = root / 'ffmpeg'
            encoder.write_text(
                '#!' + sys.executable + '\n'
                'import pathlib, sys\n'
                'if "-encoders" in sys.argv:\n'
                '    print(" V..... libx264 H.264 encoder")\n'
                'else:\n'
                '    pathlib.Path(sys.argv[-1]).write_bytes(b"incomplete video")\n'
                '    print("test encoder failed", file=sys.stderr)\n'
                '    sys.exit(1)\n'
            )
            encoder.chmod(0o755)
            output = root / 'movie.mp4'
            output.write_bytes(b'previous video')
            with self.assertRaisesRegex(ValueError, 'encoder failed'):
                video.export_video(frames, output, 10, str(encoder))
            self.assertEqual(output.read_bytes(), b'previous video')
            self.assertEqual(sorted(p.name for p in root.iterdir()),
                             ['ffmpeg', 'frames', 'movie.mp4'])

    def test_corrupt_frame_fails_without_publishing_a_partial_video(self):
        ffmpeg, _ = self.encoder_tools()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            broken = root / 'step_000001.png'
            Image.new('RGB', (17, 19), 'red').save(broken)
            broken.write_bytes(broken.read_bytes()[:50])
            Image.new('RGB', (17, 19), 'blue').save(root / 'step_000009.png')
            output = root / 'movie.mp4'
            with self.assertRaisesRegex(ValueError, 'frame|encoder'):
                video.export_video(root, output, 10, ffmpeg)
            self.assertFalse(output.exists())
            self.assertEqual(sorted(p.name for p in root.iterdir()),
                             ['step_000001.png', 'step_000009.png'])
