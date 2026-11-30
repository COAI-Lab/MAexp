"""Start an experiment using a single YAML file."""

import argparse
import json
from pathlib import Path
import sys
import webbrowser

from maexp.core.config import ConfigError, load_config
from maexp.envs.maps import MapError
from maexp.runners.simulation import run_simulation


def main():
    parser = argparse.ArgumentParser(description="MAexp modular simulation")
    parser.add_argument("--config", required=True, help="Experiment YAML; relative paths resolve from this file")
    parser.add_argument("--check", action="store_true", help="Validate and print resolved configuration without running")
    parser.add_argument("--require-block", choices=("collection", "evaluation", "pretrain"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.require_block and args.require_block not in config:
            raise ConfigError("This launcher requires a '{}' configuration".format(args.require_block))
        if args.check:
            print(json.dumps(dict(config), indent=2))
            return
        if config['experiment']['mode'] == 'train':
            from maexp.rl.marllib_runner import run_marllib
            run_marllib(config)
            return
        if config['experiment']['mode'] == 'pretrain':
            from maexp.pretrain.taskexp import run_pretrain
            run_pretrain(config)
            return
        if 'collection' in config or 'evaluation' in config:
            from maexp.runners.batch import run_batch
            directory = run_batch(config)
        else:
            directory = run_simulation(config)
    except (ConfigError, MapError, ValueError, OSError) as error:
        parser.error(str(error))
    print((directory / "summary.json").read_text(encoding="utf-8"))
    video = config['visualization']['video']
    if 'evaluation' not in config and 'collection' not in config and video['enabled'] and video['open_on_finish'] == 'ask' and sys.stdin.isatty():
        print('现在打开探索视频？[y/N] ', end='', file=sys.stderr, flush=True)
        try:
            answer = input().strip().lower()
        except (EOFError, KeyboardInterrupt):
            return
        if answer in ('y', 'yes', '是', '打开'):
            summary = json.loads((directory / 'summary.json').read_text())
            if not webbrowser.open(Path(summary['video']).resolve().as_uri()):
                print('无法启动播放器，请手动打开：' + summary['video'], file=sys.stderr)


if __name__ == "__main__":
    main()
