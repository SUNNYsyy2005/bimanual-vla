"""Local index observations. Never infer a deletion from a failed scan."""
import os
from pathlib import Path
import stat
import time


def path_state(path):
    path = Path(path)
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        # An unmounted disk, a dangling redirect or an inaccessible parent is
        # not evidence of deletion. Resolve neither payload trees nor remote paths.
        if not path.is_absolute():
            return 'unknown'
        if len(path.parts) >= 3 and path.parts[1] in ('mnt', 'media') and not os.path.ismount(Path(*path.parts[:3])):
            return 'unknown'
        try:
            parent = path
            while parent != parent.parent:
                try:
                    parent.lstat()
                    return 'unknown' if parent.is_symlink() else 'missing'
                except FileNotFoundError:
                    parent = parent.parent
        except OSError:
            return 'unknown'
        return 'unknown'
    except OSError:
        return 'unknown'
    if stat.S_ISREG(mode):
        return 'file'
    if stat.S_ISDIR(mode):
        return 'directory'
    return 'unknown'


def annotate_presence(items, local_nodes):
    checked_at = time.time()
    for item in items:
        if item.get('node') in local_nodes:
            item['path_state'] = path_state(item['path'])
            item['path_checked_at'] = checked_at
        else:
            item['path_state'] = 'remote'
    return items


def reconcile_local_paths(registry):
    """Retire only positively identified local duplicates and confirmed absences."""
    from .storage_catalog import locations
    active = {k for k, v in locations(registry.config, registry.inventory).items() if v['local']}
    with registry.inventory.connect() as db:
        retired = set(registry.retired_disks(db))
        rows = db.execute("""SELECT id,node,path,status,revision FROM replicas
            WHERE status IN ('present','stale')""").fetchall()
    local = active | retired
    current = {r['path']:r for r in rows if r['node'] in active and r['status']=='present'}
    counts = dict(missing=0, superseded=0, unknown=0)
    changes = []
    for row in rows:
        if row['node'] not in local:
            continue
        state = path_state(row['path'])
        if state == 'unknown':
            counts['unknown'] += 1
        elif state == 'missing':
            changes.append((row, 'missing', None))
        elif row['node'] in retired and row['path'] in current:
            changes.append((row, 'superseded', current[row['path']]))
    if not changes:
        return counts
    with registry.inventory.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        for row, state, replacement in changes:
            if replacement:
                if not db.execute("SELECT 1 FROM replicas WHERE id=? AND revision=? AND status='present'",
                                  (replacement['id'],replacement['revision'])).fetchone():
                    continue
            elif path_state(row['path']) != 'missing':
                continue
            result = db.execute("""UPDATE replicas SET status=?,revision=?
                 WHERE id=? AND revision=? AND status=?""",
                 (state,registry.inventory.bump(db),row['id'],row['revision'],row['status']))
            counts[state] += result.rowcount
    return counts
