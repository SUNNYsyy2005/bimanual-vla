"""Read model identities and sizes from the storage index, independently of history."""
import json
from pathlib import Path
from .task_scenes import annotate, bindings, normalize


def is_foundation_path(value):
    """Known original OpenPI weights, never inferred from being the configured default."""
    return bool(value and Path(str(value).rstrip('/')).name in {'pi0_base','pi05_base','pi0_fast_base'})


def backend_name(value):
    from .storage_worker import MODEL_BACKENDS
    return next((key for key, names in MODEL_BACKENDS.items() if value in names), value)


def annotate_catalog_evidence(models, config):
    """Attach exact-path audit findings without inferring identity or scanning storage."""
    from .rlinf_identity import node_id
    workspace = config.get('workspace_root')
    if not workspace:
        return models
    try:
        path = Path(workspace) / 'model-catalog-evidence.json'
        if path.stat().st_size > 1024 * 1024:
            return models
        document = json.loads(path.read_text())
        if document.get('schema') != 'model_catalog_evidence.v1':
            return models
        records = document.get('records', [])
        if not isinstance(records, list) or len(records) > 1000:
            return models
    except (OSError, ValueError, AttributeError):
        return models
    annotations = {
        (r.get('id'), node_id(r.get('node')), r.get('path')): r
        for r in records if isinstance(r, dict)
        and all(isinstance(r.get(key), str) for key in ('id', 'node', 'path'))
    }
    result = []
    for model in models:
        finding = annotations.get((model.get('id'), node_id(model.get('node')), model.get('path')))
        if not finding:
            result.append(model)
            continue
        # Audit facts stay separate from action_contract/model_identity and load gates.
        evidence = {key: finding[key] for key in (
            'identity_status', 'payload_status', 'label', 'reason', 'checked_at',
            'report', 'report_sha256', 'sources',
        ) if key in finding}
        row = dict(model, model_evidence=evidence)
        if evidence.get('payload_status') == 'missing_at_recorded_path':
            row.update(indexed_status=model.get('status'), indexed_complete=model.get('complete'),
                       status='missing', availability='missing', available=False, complete=False,
                       payload_state='missing_at_recorded_path', restore_capabilities=[],
                       restore_capabilities_verified=False,
                       availability_reason=evidence.get('reason', '核对时权重路径缺失'))
        result.append(row)
    return result


def indexed_models(registry, backend=None, query=''):
    models = {}
    with registry.inventory.connect() as db:
        retired = set(registry.retired_disks(db))
        rows = db.execute("SELECT data,node,status,revision FROM replicas WHERE status IN ('present','stale') AND json_extract(data,'$.kind')='model' ORDER BY status DESC,revision").fetchall()
    for row in rows:
        if row['node'] in retired:
            continue
        item = json.loads(row['data']); run = item.get('run') or {}
        index = (item.get('checkpoint_index') or {}).get('checkpoints', [])
        checkpoint = next((c for c in index if str(Path(item.get('root', '')) / item.get('run_relative', '') / c.get('path', '')) == item['path']), {})
        data = dict(id=item['id'], path=item['path'], node=item['node'], backend=backend_name(run.get('backend')),
                    experiment=run.get('experiment'), run_id=run.get('run_id'), task=run.get('task'), task_scene=run.get('task_scene'),
                    dataset_ids=checkpoint.get('dataset_ids') or run.get('dataset_ids') or [], size_bytes=item.get('size_bytes'),
                    step=checkpoint.get('step'), format=checkpoint.get('format'), complete=checkpoint.get('complete'),
                    mutable=item.get('mutable', False), status=row['status'], action_contract=checkpoint.get('action_contract') or run.get('action_contract'))
        host = 'local_4090' if data['node'].startswith('local_') else data['node']
        models[(host,data['path'])] = data
    for item in registry.inventory.models():
        data = dict(item, node='local_4090', backend=backend_name(item.get('backend')))
        # Preserve the real disk label where the storage index has it.
        key = ('local_4090', data['path'])
        if key in models:
            data.update({k:v for k,v in models[key].items() if v is not None})
        models[key] = data
    associations=bindings(registry.config)
    models={k:annotate(m,associations) for k,m in models.items()}
    result = [m for m in models.values() if (not backend or backend == 'all' or m.get('backend') == backend_name(backend))
              and (not query or query.lower() in ' '.join(str(m.get(k,'')) for k in ('path','experiment','task','run_id','dataset_ids','step')).lower())]
    from .model_identity import enrich
    from .rlinf_identity import annotate_model
    result=[annotate_model(registry.config,m) if m.get("backend")=="rlinf" else m for m in result]
    result=enrich(result, registry.config)
    result=annotate_catalog_evidence(result, registry.config)
    return sorted(result, key=lambda m: (str(m.get('experiment') or ''), str(m.get('path') or '')))


def compatibility(model, *, backend, dataset_ids=(), task=None, contract=None):
    """Provenance alone does not establish cross-format restore compatibility."""
    if model.get('complete') is not True: return '完整性尚未确认'
    formats={'openpi':{'orbax','openpi_orbax'},'rlinf':{'rlinf_full_weights','rlinf_safetensors'}}
    if model.get('format') not in formats[backend]: return '需要转换权重格式后才能由此训练后端加载'
    requested=normalize(task)
    scenes=model.get('task_scenes') or annotate(model)['task_scenes']
    if requested and scenes and requested not in scenes:
        return '任务场景不匹配'
    # Missing scene metadata is visible; dataset identity is never a load gate.
    expected=contract or {}; actual=model.get('action_contract') or {}
    from .model_identity import mismatch
    reason=mismatch(model, expected)
    if reason:return reason
    for key in ('model_variant','model_action_dim','model_action_convention','gripper_semantics'):
        if expected.get(key) is not None and expected[key]!=actual.get(key): return '模型或动作配置不兼容：'+key
    if model.get('backend')!=backend and not expected: return '跨后端动作配置尚未核实'
    return None


def rlinf_options(config, registry, target_id, profile_id, task_scene=None):
    import re
    target=config.get('rlinf_dashboard',{}).get('targets',{}).get(target_id,{})
    profile=target.get('profiles',{}).get(profile_id,{})
    if not target.get('enabled') or not profile or not profile.get('enabled',True): raise ValueError('Unknown RLinf launch profile')
    template=' '.join(profile.get('command_template',[]))
    match=re.search(r'actor\.model\.model_path=([^\s]+)',template)
    # The profile's default is loaded by its existing YAML if no override is present.
    base=profile.get('base_checkpoint') or (match[1] if match else None)
    foundation=is_foundation_path(base)
    category='foundation' if foundation else 'checkpoint' if base else 'profile_default'
    label='基础模型' if foundation else '配置默认 checkpoint' if base else '配置默认初始化权重（类型待确认）'
    models=[dict(id='profile-default',path=base,foundation=foundation,category=category,action_contract=profile.get('action_contract'),compatible=True,label=label+(' · '+base if base else ''))]
    node='local_4090' if target_id=='4x4090' else target_id
    for model in indexed_models(registry):
        local=model.get('node','').startswith('local_')
        if not (node=='local_4090' and local or model.get('node')==node or node=='h100' and model.get('node')=='h100-ksy-01'): continue
        reason=compatibility(model,backend='rlinf',dataset_ids=profile.get('dataset_ids',[]),task=task_scene or profile.get('task_scene') or profile.get('task'),contract=profile.get('action_contract'))
        models.append(dict(model,compatible=reason is None,reason=reason,label=f"[{model.get('task_scene') or '场景未标注'} · {model.get('backend') or '未知来源'}] {model.get('experiment') or model.get('run_id')} / {Path(model['path']).name}"))
    return models
