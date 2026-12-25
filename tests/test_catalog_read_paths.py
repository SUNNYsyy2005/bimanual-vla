import pytest

from server_4090.artifact_inventory import Inventory, uid
from server_4090.model_catalog import indexed_models
from server_4090.storage_catalog import Replicas


def test_retired_disk_is_read_only_and_remote_paths_are_distinct(tmp_path):
    registry = Replicas(dict(workspace_root=str(tmp_path), dataset_root=str(tmp_path/'data')))
    for node in ['local_4090', 'local_disk_7', 'h100']:
        copy = dict(id=node, logical_id='same', node=node, path='/same', kind='model',
                    mutable=True, run=dict(backend='openpi_rlinf', task='stack'), files=[])
        registry.merge(dict(node=node, updated_at=1, copies=[copy]), registry.inventory.revision())
    page = registry.page(area='training', backend='rlinf', q='stack', limit=1)
    assert page['total'] == 2
    assert page['items'][0]['node'] == 'local_4090'
    assert registry.page(area='training', backend='rlinf', offset=1)['items'][0]['node'] == 'h100'
    assert not registry.page(node='local_disk_7')['items'][0]['mutable']
    with pytest.raises(ValueError, match="read-only"):
        registry.claim("local_disk_7", "delete")
    assert {m['node'] for m in indexed_models(registry, 'rlinf')} == {'h100','local_4090'}
    assert not indexed_models(registry, 'openpi')


def test_rollout_alias_requires_a_visible_target_and_preserves_file_ownership(tmp_path):
    inventory = Inventory(dict(workspace_root=str(tmp_path)))
    actual = tmp_path/'episode'
    actual.mkdir()
    link = tmp_path/'redirected'
    link.symlink_to(actual)
    other = tmp_path/'other'
    other.mkdir()

    def record(path, status='present', parent=None):
        inventory.upsert(dict(id=uid(path), path=str(path), scope='s', type='file' if parent else 'episode',
                              parent=parent, status=status, data={'name':path.name}), inventory.revision())

    record(link)
    record(other)
    assert inventory.refresh_aliases() == 0
    record(actual)
    record(actual/'video', parent=uid(actual))
    record(other/'image', parent=uid(other))
    assert inventory.refresh_aliases() == 1
    assert inventory.groups()['groups'][0]['count'] == 2
    page = inventory.page(['s'])
    assert page['total'] == page['counts']['episode'] == 2
    assert [(e['name'],e['files'][0]['name']) for e in page['episodes']] == [('episode','video'),('other','image')]
    record(actual, 'missing')
    assert uid(link) in {e['id'] for e in inventory.page(['s'])['episodes']}


def test_local_reconciliation_ignores_partial_scans_and_retains_remote_copy(tmp_path):
    from server_4090.catalog_paths import reconcile_local_paths
    registry = Replicas(dict(workspace_root=str(tmp_path/'workspace'), dataset_root=str(tmp_path/'data')))
    path = tmp_path/'model'
    path.mkdir()

    def scan(node, present=True):
        rows = [dict(id=node,logical_id='same',node=node,path=str(path),kind='model',mutable=True,
                     run=dict(backend='openpi'),files=[],updated_at=1)] if present else []
        registry.merge(dict(node=node, updated_at=1, copies=rows),registry.inventory.revision())

    for node in ('local_4090','local_disk_7','h100'):
        scan(node)
    revision=registry.inventory.revision()
    scan('local_4090')
    assert registry.inventory.revision()==revision
    scan('local_4090',False)
    assert registry.get('local_4090')['status']=='present'
    assert reconcile_local_paths(registry)['superseded']==1
    assert registry.get('local_disk_7')['status']=='superseded'
    path.rmdir()
    assert reconcile_local_paths(registry)['missing']==1
    assert registry.get('h100')['status']=='present'
    path.mkdir()
    scan('local_4090')
    assert registry.get('local_4090')['status']=='present'


def test_unmounted_storage_is_not_missing(monkeypatch):
    from server_4090.catalog_paths import path_state
    monkeypatch.setattr('os.path.ismount',lambda p:False)
    assert path_state('/mnt/unavailable-sample-disk/weights')=='unknown'
