"""Deduplicate history using storage or explicit immutable run provenance."""
from pathlib import PurePosixPath


def node_id(value):
    value = str(value or '').lower()
    return {'h100-ksy-01': 'h100', '4x4090': 'local_4090'}.get(value, value)


def identity_keys(run):
    node = node_id(run.get('execution_target') or run.get('target'))
    keys = {('execution:' + node, str(PurePosixPath(p))) for p in
            [run.get('path'), run.get('_physical_path'), *(run.get('_aliases') or [])] if p}
    source = run.get('_source') or {}
    physical = run.get('_physical_path')
    # A Slurm storage source executes on a node-local filesystem, even if its
    # submit SSH host is login-server. Never merge those hosts by path alone.
    if physical and source.get('ssh_host') and not source.get('storage_location'):
        keys.add(('storage:' + source['ssh_host'], str(PurePosixPath(physical))))
    keys.update(map(tuple, run.get('_dedup_identity_keys', [])))
    identity=run.get('_artifact_identity') or {}
    origin=run.get('_artifact_origin') or {}
    # An archive/index/mirror may reside on another filesystem. Require the
    # complete canonical identity AND original task/job provenance, never a
    # matching label or Slurm job number alone. Storage copies remain separate
    # model records; this collapses only the single execution's history.
    fields=[identity.get(k) for k in ('source','task','experiment','run_id')]
    if run.get('_canonical') and node and all(isinstance(v,str) and v and v!='unknown' for v in fields) and (origin.get('task_id') or origin.get('job_id')):
        import json
        keys.add(('canonical:'+node,json.dumps([*fields,origin.get('task_id'),origin.get('job_id')],separators=(',',':'))))
    return keys


def deduplicate_runs(candidates):
    """Return records and an old-ID map; retain all source records on disk."""
    rows = sorted(candidates, key=lambda r: (
        not bool(r.get('_canonical')),
        r.get('_payload_scope') in ('index_view','mirror_only'),
        not bool((r.get('_source') or {}).get('status_from_process')),
        str(r.get('source_id', '')).startswith('live-'),
        -float(r.get('synced_at') or r.get('updated_at') or 0)))
    kept, aliases, owners = [], {}, {}
    for original in rows:
        row = dict(original)
        keys = identity_keys(row)
        matches = [owners[k] for k in keys if k in owners]
        # Canonical metadata and native stage directories belong to their run.
        # A nested canonical run is independent and must never be swallowed.
        if not matches and not row.get('_canonical'):
            for parent in kept:
                if not parent.get('_canonical'):
                    continue
                parent_keys = identity_keys(parent)
                for host, path in keys:
                    if any(host == ph and (
                        path == pp + '/metadata' or path == pp + '/metrics'
                        or path.startswith(pp + '/artifacts/native/'))
                        for ph, pp in parent_keys):
                        matches = [parent]
                        break
                if matches:
                    break
        if matches:
            parent = matches[0]
            aliases[row['id']] = parent['id']
            parent['_dedup_identity_keys'] = list(set(map(tuple, parent.get('_dedup_identity_keys', []))) | keys)
            for key in keys:
                owners[key] = parent
            continue
        kept.append(row)
        for key in keys:
            owners[key] = row
    return kept, aliases
