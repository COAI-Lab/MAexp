"""Export retained PNG frames at a saved-image playback rate."""

import math
from numbers import Real
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from PIL import Image


def check_video_encoder(ffmpeg='ffmpeg') -> str:
    """Resolve ffmpeg and verify that its encoder list includes libx264."""
    binary = shutil.which(str(ffmpeg))
    if binary is None:
        raise ValueError("FFmpeg executable not found: {}".format(ffmpeg))
    try:
        result = subprocess.run(
            [binary, '-hide_banner', '-encoders'], capture_output=True, text=True,
        )
    except OSError as error:
        raise ValueError("Cannot run FFmpeg: {}".format(error)) from error
    if result.returncode:
        raise ValueError("FFmpeg encoder check failed: {}".format(result.stderr.strip()))
    if not any(len(parts) > 1 and parts[1] == 'libx264'
               for parts in (line.split() for line in result.stdout.splitlines())):
        raise ValueError("FFmpeg requires the libx264 H.264 encoder")
    return str(Path(binary).resolve())


def export_video(frame_directory, output_path, fps, ffmpeg='ffmpeg') -> Path:
    """Encode each step_<number>.png once in numeric order, retaining the PNGs.

    fps is the saved-image playback rate, independent of the simulation time
    step or render interval. Gaps in saved step numbers do not insert frames.
    The final MP4 is replaced atomically only after successful encoding.
    """
    if isinstance(fps, bool) or not isinstance(fps, Real):
        raise ValueError("Video fps must be a finite number greater than zero")
    try:
        rate = float(fps)
    except (OverflowError, ValueError) as error:
        raise ValueError("Video fps must be a finite number greater than zero") from error
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Video fps must be a finite number greater than zero")

    directory = Path(frame_directory)
    frames = sorted(
        (path for path in directory.glob('step_*.png')
         if path.is_file() and re.fullmatch(r'step_\d+\.png', path.name)),
        key=lambda path: (int(path.stem[5:]), path.name),
    )
    if not frames:
        raise ValueError("No saved step PNG frames found in {}".format(directory))
    dimensions = None
    for frame in frames:
        try:
            with Image.open(frame) as image:
                size = image.size
        except (OSError, ValueError) as error:
            raise ValueError("Cannot read PNG frame {}: {}".format(frame, error)) from error
        if dimensions is not None and size != dimensions:
            raise ValueError("PNG frame dimensions differ: {} has {}, expected {}".format(
                frame, size, dimensions))
        dimensions = size

    binary = check_video_encoder(ffmpeg)
    output = Path(output_path)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.maexp-video-', dir=str(output.parent)) as temporary:
            staging = Path(temporary)
            # A contiguous sequence of links avoids copying PNGs and shell/path escaping.
            for index, frame in enumerate(frames):
                (staging / 'frame_{:09d}.png'.format(index)).symlink_to(frame.resolve())
            movie = staging / 'video.mp4'
            result = subprocess.run([
                binary, '-hide_banner', '-loglevel', 'error', '-nostdin', '-xerror',
                '-threads', '2', '-framerate', str(rate), '-start_number', '0',
                '-i', str(staging / 'frame_%09d.png'), '-frames:v', str(len(frames)),
                '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-filter_threads', '1',
                '-c:v', 'libx264', '-threads', '2', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str(movie),
            ], capture_output=True, text=True)
            if result.returncode or not movie.is_file() or not movie.stat().st_size:
                raise ValueError("Video encoder failed: {}".format(result.stderr.strip()))
            movie.replace(output)
    except OSError as error:
        raise ValueError("Video export failed: {}".format(error)) from error
    return output
