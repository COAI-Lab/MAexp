"""Freeze published collection membership without copying sample archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import errno
import hashlib
import json
from pathlib import Path


def read_published(path):
    # Atomic metadata replacement on the shared filesystem can invalidate an
    # open handle. Reopen only for ESTALE; other errors retain their meaning.
    for attempt in range(3):
        try:
            return Path(path).read_bytes()
        except OSError as error:
            if error.errno != errno.ESTALE or attempt == 2:
                raise


def completed_rows(root):
    raw = read_published(Path(root) / 'episodes.jsonl')
    raw = raw[:raw.rfind(b'\n') + 1]
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return [row for row in rows if row.get('status', 'completed') == 'completed'
            and row.get('summary', {}).get('collection', {}).get('saved_samples', 1) > 0]


def snapshot_collections(roots, output, workers=8):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(created_at=datetime.now(timezone.utc).isoformat(), roots=[], samples=0, saved_episodes=0,
                  storage='Fixed completed-episode membership; symlinks reference immutable published source episodes and maps. Keep source data.')
    for supplied in roots:
        root = Path(supplied).resolve()
        rows = completed_rows(root)
        if not rows:
            raise ValueError('No completed saved episodes in ' + str(root))
        raw_metadata = read_published(root / 'metadata.json')
        metadata = json.loads(raw_metadata)
        destination = output / root.name
        (destination / 'episodes').mkdir(parents=True)
        (destination / 'maps').symlink_to(root / 'maps', target_is_directory=True)
        (destination / 'config.resolved.yaml').write_bytes(read_published(root / 'config.resolved.yaml'))
        (destination / 'source.metadata.json').write_bytes(raw_metadata)

        def link(row):
            name = 'episode_{:06d}_map{}'.format(row['index'], row['map_name'])
            source_episode = root / 'episodes' / name
            if not source_episode.is_dir() or (source_episode / '.pending').exists():
                raise ValueError('Episode is not fully published: ' + str(source_episode))
            count = sum(1 for _ in source_episode.rglob('step_*.npz'))
            expected = row.get('summary', {}).get('collection', {}).get('saved_samples', count)
            if count != expected or count == 0:
                raise ValueError('Published sample count mismatch: {} ({} vs {})'.format(source_episode, count, expected))
            (destination / 'episodes' / name).symlink_to(source_episode, target_is_directory=True)
            return count

        total = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, count in enumerate(pool.map(link, rows), 1):
                total += count
                if index % 2000 == 0:
                    print(json.dumps(dict(source=root.name, linked_episodes=index, total_episodes=len(rows))), flush=True)
        manifest = ''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in rows)
        (destination / 'episodes.jsonl').write_text(manifest)
        provenance = dict(source=str(root), source_status=metadata.get('status'),
                          source_target_saved_episodes=metadata.get('collection', {}).get('target_saved_episodes'),
                          created_at=report['created_at'], episodes_sha256=hashlib.sha256(manifest.encode()).hexdigest())
        metadata.update(status='completed', episode_count=len(rows), saved_episode_count=len(rows), snapshot=provenance)
        metadata.setdefault('collection', {})['target_saved_episodes'] = len(rows)
        metadata.pop('worker_pids', None)
        (destination / 'metadata.json').write_text(json.dumps(metadata, indent=2))
        report['roots'].append(dict(source=str(root), snapshot=str(destination), saved_episodes=len(rows), samples=total,
                                    episodes_sha256=provenance['episodes_sha256']))
        report['samples'] += total
        report['saved_episodes'] += len(rows)
    (output / 'snapshot.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(snapshot_collections(args.roots, args.output, args.workers), indent=2), flush=True)


if __name__ == '__main__':
    main()
