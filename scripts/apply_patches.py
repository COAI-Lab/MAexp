"""Apply the vendored legacy dependency patches with backups (Python 3.8+)."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import uuid


ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / 'patches'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def child(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise ValueError('Unsafe relative path: ' + str(relative))
    target = root / relative
    # Resolve parents, but preserve a leaf symlink so replacement does not write
    # through it into a different installed file.
    if os.path.commonpath([str(root.resolve()), str(target.parent.resolve())]) != str(root.resolve()):
        raise ValueError('Parent directory escapes its root: ' + str(target))
    return target


def environment():
    if sys.version_info[:2] != (3, 8):
        raise ValueError('Legacy patches require Python 3.8; use the owning Conda environment interpreter')
    if sys.prefix != sys.base_prefix:
        raise ValueError('Use the owning environment interpreter, not a venv inheriting shared dependencies')
    manifest = json.loads((PATCHES / 'manifest.json').read_text())
    roots = {}
    for package in ('marllib', 'ray', 'timm'):
        dist = metadata.distribution(package)
        expected = manifest['package_versions'][package]
        if dist.version != expected:
            raise ValueError('{} must be {}, found {}'.format(package, expected, dist.version))
        root = Path(dist.locate_file('')).resolve()
        if os.path.commonpath([str(Path(sys.prefix).resolve()), str(root)]) != str(Path(sys.prefix).resolve()):
            raise ValueError('Dependency is outside the selected environment: ' + str(root))
        roots[package] = root
    return manifest, roots


def state(path):
    if path.is_symlink():
        return dict(kind='symlink', link=os.readlink(str(path)))
    if path.is_file():
        return dict(kind='file', sha256=digest(path.read_bytes()),
                    mode=stat.S_IMODE(path.stat().st_mode))
    if path.exists():
        raise ValueError('Expected a file, not a directory: ' + str(path))
    return dict(kind='missing')


def replace_file(path, data, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, str(path))
    finally:
        if os.path.lexists(temporary):
            os.unlink(temporary)


def write_record(directory, record):
    replace_file(directory / 'backup.json', (json.dumps(record, indent=2) + '\n').encode())


def original_file(directory, entry):
    data = child(directory, entry['backup']).read_bytes()
    if digest(data) != entry['before']['sha256']:
        raise ValueError('Backup hash mismatch: ' + entry['backup'])
    return data


def recover(directory, entries):
    for entry in reversed(entries):
        path = Path(entry['target'])
        before = entry['before']
        if before['kind'] == 'file':
            replace_file(path, original_file(directory, entry), before['mode'])
        elif before['kind'] == 'symlink':
            temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
            try:
                os.symlink(before['link'], str(temporary))
                os.replace(str(temporary), str(path))
            finally:
                if os.path.lexists(str(temporary)):
                    temporary.unlink()
        elif os.path.lexists(str(path)):
            path.unlink()


def apply(check, backup_root):
    manifest, roots = environment()
    if manifest['schema_version'] != 1:
        raise ValueError('Unsupported patch manifest version')
    stages = manifest['legacy_application_order']
    plan, seen = [], set()
    for item in sorted(manifest['files'], key=lambda item: stages.index(item['stage'])):
        source = child(PATCHES, item['path'])
        data = source.read_bytes()
        if len(data) != item['size_bytes'] or digest(data) != item['sha256']:
            raise ValueError('Patch hash/size mismatch: ' + str(source))
        package = Path(item['site_packages_target']).parts[0]
        target = child(roots[package], item['site_packages_target'])
        if target in seen:
            raise ValueError('Duplicate target: ' + str(target))
        seen.add(target)
        before = state(target)
        # An existing regular file already containing this patch needs no write.
        if before['kind'] == 'file' and before['sha256'] == item['sha256']:
            print('Already patched:', target)
            continue
        plan.append((target, data, before))
        print('Would replace:' if check else 'Planned replacement:', target)
    if check or not plan:
        print('Check complete; no files written.' if check else 'All patches are already applied.')
        return
    directory = backup_root.expanduser().resolve() / (
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_') + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    record = dict(schema_version=1, prefix=str(Path(sys.prefix).resolve()),
                  roots={name: str(path) for name, path in roots.items()},
                  manifest_sha256=digest((PATCHES / 'manifest.json').read_bytes()),
                  status='prepared', files=[])
    for index, (target, data, before) in enumerate(plan):
        entry = dict(target=str(target), before=before, patched_sha256=digest(data))
        if before['kind'] == 'file':
            entry['backup'] = 'originals/{:03d}'.format(index)
            saved = target.read_bytes()
            if digest(saved) != before['sha256']:
                raise ValueError('Target changed during backup: ' + str(target))
            replace_file(directory / entry['backup'], saved, before['mode'])
        record['files'].append(entry)
    write_record(directory, record)
    print('Backup directory:', directory, flush=True)
    changed = []
    try:
        for (target, data, before), entry in zip(plan, record['files']):
            if state(target) != before:
                raise ValueError('Target changed after planning: ' + str(target))
            # Include an in-flight replacement in rollback even if its write fails.
            changed.append(entry)
            replace_file(target, data, before.get('mode', 0o644))
            if digest(target.read_bytes()) != entry['patched_sha256']:
                raise ValueError('Patched file hash mismatch: ' + str(target))
        record['status'] = 'applied'
        write_record(directory, record)
    except BaseException:
        recover(directory, changed)
        record['status'] = 'rolled_back'
        write_record(directory, record)
        raise
    print('Applied {} patches. Start a new Python process before running MAexp.'.format(len(changed)))


def restore(directory):
    directory = directory.expanduser().resolve()
    record = json.loads((directory / 'backup.json').read_text())
    if record['schema_version'] != 1 or record['prefix'] != str(Path(sys.prefix).resolve()):
        raise ValueError('Backup belongs to another environment or schema')
    # Preflight all destinations and saved contents before restoring any file.
    for entry in record['files']:
        target = Path(entry['target'])
        matching = []
        for package, root in record['roots'].items():
            root = Path(root)
            try:
                relative = target.relative_to(root)
            except ValueError:
                continue
            if relative.parts and relative.parts[0] == package:
                matching.append(child(root, relative))
        if target not in matching:
            raise ValueError('Invalid backup target: ' + str(target))
        before = entry['before']
        current = state(target)
        patched = current['kind'] == 'file' and current['sha256'] == entry['patched_sha256']
        if current != before and not patched:
            raise ValueError('Target changed since patching; refusing to overwrite: ' + str(target))
        if before['kind'] == 'file':
            original_file(directory, entry)
    recover(directory, record['files'])
    record['status'] = 'restored'
    write_record(directory, record)
    print('Restored original files and symlinks from:', directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--check', action='store_true', help='Validate versions and hashes; print targets without writing')
    actions.add_argument('--apply', action='store_true', help='Back up and replace the 18 legacy patch targets')
    actions.add_argument('--restore', type=Path, metavar='BACKUP_DIR', help='Restore a backup made by this script')
    parser.add_argument('--backup-root', type=Path, default=ROOT / 'runs/dependency_patch_backups')
    args = parser.parse_args()
    try:
        if args.restore:
            restore(args.restore)
        else:
            apply(args.check, args.backup_root)
    except (OSError, ValueError, KeyError, metadata.PackageNotFoundError) as error:
        parser.exit(1, 'Patch operation failed: {}\n'.format(error))


if __name__ == '__main__':
    main()
