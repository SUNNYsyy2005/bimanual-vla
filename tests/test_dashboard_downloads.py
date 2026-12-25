import io
import tarfile

from flask import Flask

from server_4090.dashboard_downloads import register_downloads
from tests import test_dashboard_checkpoint_management as fixtures


def test_downloads_from_visible_catalog(tmp_path):
    app, token, _, paths = fixtures.DashboardCheckpointManagementTest()._make_app(tmp_path)
    client = app.test_client()
    headers = {'Authorization': 'Bearer '+token}
    assert client.post('/api/downloads', json={}).status_code == 401
    for params, member in [
        (dict(kind='dataset', id='real_ds'), 'real_ds/meta/info.json'),
        (dict(kind='model', path=str(paths[0]), backend='openpi'), '5000/params/_METADATA'),
    ]:
        prepared = client.post('/api/downloads', json=params, headers=headers)
        assert prepared.status_code == 200, prepared.json
        url = prepared.json['url']
        assert token not in url
        assert app.test_client().get(url).status_code == 401
        response = client.get(url)
        assert response.status_code == 200
        assert 'attachment' in response.headers['Content-Disposition']
        with tarfile.open(fileobj=io.BytesIO(response.data)) as archive:
            assert archive.extractfile(member).read() == (tmp_path/('datasets/'+member) if params['kind']=='dataset'
                                                       else paths[0]/'params/_METADATA').read_bytes()
        assert client.get(url).status_code == 410
    for params in [dict(kind='dataset', id='../hidden'),
                   dict(kind='model', backend='openpi', path=str(tmp_path/'config.json')),
                   dict(kind='model', backend='openpi', path=str(paths[0].parent)),
                   dict(kind='model', backend='openpi', node='h100', path=str(paths[0]))]:
        assert client.post('/api/downloads', json=params, headers=headers).status_code == 400
    (tmp_path/'datasets/real_ds/linked').symlink_to(tmp_path/'config.json')
    assert client.post('/api/downloads', json=dict(kind='dataset',id='real_ds'),headers=headers).status_code == 400


def test_binary_file_and_replaced_resource(tmp_path):
    path = tmp_path/'weights.pt'
    path.write_bytes(b'weights')
    app = Flask(__name__)
    register_downloads(app, lambda _: path)
    client = app.test_client()
    url = client.post('/api/downloads', json={}).json['url']
    response = client.get(url)
    assert response.data == b'weights'
    response.close()
    url = client.post('/api/downloads', json={}).json['url']
    path.rename(tmp_path/'old.pt')
    path.write_bytes(b'changed')
    assert client.get(url).status_code == 409


def test_approved_model_link_is_packed_as_bytes_and_retargeting_is_refused(tmp_path):
    import json
    root = tmp_path/'model'
    root.mkdir()
    target = tmp_path/'weights'
    target.write_bytes(b'payload')
    link = root/'weights.pt'
    link.symlink_to(target)
    info = target.stat()
    (tmp_path/'model-download-links.json').write_text(json.dumps({
        str(link):dict(target=str(target),identity=[info.st_dev,info.st_ino])
    }))
    app=Flask(__name__)
    register_downloads(app,lambda _:root,tmp_path)
    client=app.test_client()
    url=client.post('/api/downloads',json={'kind':'model'}).json['url']
    with tarfile.open(fileobj=io.BytesIO(client.get(url).data)) as archive:
        assert archive.getmember('model/weights.pt').isfile()
        assert archive.extractfile('model/weights.pt').read()==b'payload'
    link.unlink()
    link.symlink_to(tmp_path/'model-download-links.json')
    app.testing=True
    import pytest
    with pytest.raises(ValueError,match='链接目标已变化'):
        client.post('/api/downloads',json={'kind':'model'})
