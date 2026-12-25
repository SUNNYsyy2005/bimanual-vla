import json

from server_4090.model_catalog import annotate_catalog_evidence
from server_4090.rlinf_run_dedup import deduplicate_runs


def test_catalog_evidence_requires_exact_replica(tmp_path):
    model = dict(id='m', path='/models/m', node='h100', complete=True, status='present')
    record = dict(model, node='h100-ksy-01', payload_status='missing_at_recorded_path')
    (tmp_path / 'model-catalog-evidence.json').write_text(json.dumps(
        dict(schema='model_catalog_evidence.v1', records=[record])))
    other = dict(model, node='h200')
    missing, unchanged = annotate_catalog_evidence([model, other], dict(workspace_root=tmp_path))
    assert missing['status'] == 'missing' and not missing['complete']
    assert missing['indexed_complete'] and model['complete'] and unchanged == other


def test_history_prefers_full_run_and_keeps_distinct_jobs():
    run = dict(id='original', path='/run', execution_target='h100', _canonical=True,
               _artifact_identity=dict(source='sim', task='lift', experiment='exp', run_id='r'),
               _artifact_origin=dict(job_id='1'))
    mirror = dict(run, id='mirror', path='/copy', _payload_scope='mirror_only')
    other = dict(run, id='other', path='/other', _artifact_origin=dict(job_id='2'))
    rows, aliases = deduplicate_runs([mirror, run, other])
    assert {row['id'] for row in rows} == {'original', 'other'}
    assert aliases['mirror'] == 'original'
