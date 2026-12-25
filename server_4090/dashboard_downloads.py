"""Authenticated, single-use browser downloads for catalogued local resources."""
import json
import os
from pathlib import Path
import secrets
import stat
import tarfile
import threading
import time

from flask import Response, abort, jsonify, request, send_file, url_for
from werkzeug.http import dump_options_header
from werkzeug.utils import secure_filename


def _open(path, expected):
    # Pin the approved inode, including when a dataset is atomically replaced.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not os.path.samestat(os.fstat(fd), expected):
        os.close(fd)
        abort(409, '资源已替换，请刷新后重试')
    return fd


def _walk(root_fd, path, allowed, excluded):
    def fail(error):
        raise error

    for directory, subdirs, names, parent in os.fwalk('.', dir_fd=root_fd, onerror=fail):
        for name in sorted(subdirs + names):
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            relative = Path(directory) / name
            target = None
            if stat.S_ISLNK(info.st_mode):
                link = path / relative
                record = allowed.get(str(link))
                if not record:
                    raise ValueError('目录包含未核实的链接，不能导出')
                target = link.resolve(strict=True)
                if str(target) != record['target']:
                    raise ValueError('链接目标已变化，请重新核对')
                info = target.stat()
                if not stat.S_ISREG(info.st_mode) or [info.st_dev,info.st_ino] != record['identity']:
                    raise ValueError('链接文件已替换，请重新核对')
                if name.endswith('.partial') and record.get('excluded'):
                    excluded.append(str(relative))
                    continue
            if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                raise ValueError('目录包含符号链接或特殊文件，无法完整导出')
            yield parent, relative, info, target


def _tar(path, expected, allowed):
    """POSIX pax stream. Keep at most one data chunk in memory."""
    root_fd = _open(path, expected)
    try:
        excluded = []
        for parent, relative, info, target in _walk(root_fd, path, allowed, excluded):
            entry = tarfile.TarInfo((Path(path.name) / relative).as_posix())
            entry.mtime = int(info.st_mtime)
            entry.mode = info.st_mode & 0o777
            if stat.S_ISDIR(info.st_mode):
                entry.type = tarfile.DIRTYPE
                yield entry.tobuf()
                continue
            if target is not None:
                fd = _open(target, info)
            else:
                fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            with os.fdopen(fd, 'rb') as source:
                if not os.path.samestat(os.fstat(fd), info):
                    raise OSError('File changed during download')
                entry.size = info.st_size
                yield entry.tobuf()
                remaining = entry.size
                while remaining:
                    chunk = source.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise OSError('File truncated during download')
                    remaining -= len(chunk)
                    yield chunk
                if entry.size % tarfile.BLOCKSIZE:
                    yield bytes(-entry.size % tarfile.BLOCKSIZE)
        if excluded:
            data = ('Excluded incomplete files:\n' + '\n'.join(excluded) + '\n').encode()
            note = tarfile.TarInfo('DOWNLOAD_EXCLUSIONS.txt')
            note.size = len(data)
            yield note.tobuf()
            yield data + bytes(-len(data) % tarfile.BLOCKSIZE)
        yield bytes(2 * tarfile.BLOCKSIZE)
    finally:
        os.close(root_fd)


def register_downloads(app, resolve, workspace=None):
    pending = {}
    lock = threading.Lock()

    @app.post('/api/downloads')
    def prepare_download():
        payload = request.get_json()
        if not isinstance(payload, dict):
            abort(400)
        path = resolve(payload)
        allowed = {}
        excluded = []
        if workspace and payload.get('kind') == 'model':
            # Administrator-approved file identities, outside user-uploaded data.
            try:
                links = json.loads((Path(workspace)/'model-download-links.json').read_text())
                allowed = {name:item for name,item in links.items() if name.startswith(str(path) + '/')}
            except FileNotFoundError:
                pass
        info = path.stat()
        if stat.S_ISDIR(info.st_mode):
            # Fail before sending a 200 response if the archive would be incomplete.
            fd = _open(path, info)
            try:
                for _ in _walk(fd, path, allowed, excluded):
                    pass
            finally:
                os.close(fd)
        elif not stat.S_ISREG(info.st_mode):
            abort(400, '不支持该文件类型')
        with lock:
            now = time.monotonic()
            for key in list(pending):
                if pending[key][0] <= now:
                    del pending[key]
            if len(pending) >= 128:
                abort(429, '待下载请求过多，请稍后重试')
            key = secrets.token_urlsafe(24)
            pending[key] = (now + 90, path, info, allowed)
        response = jsonify(url=url_for('resource_download', key=key), excluded=excluded)
        response.headers['Cache-Control'] = 'private, no-store'
        return response

    @app.get('/api/downloads/<key>')
    def resource_download(key):
        with lock:
            ticket = pending.get(key) if request.method == 'HEAD' else pending.pop(key, None)
        if not ticket or ticket[0] <= time.monotonic():
            abort(410, '下载已过期，请重新点击下载')
        _, path, info, allowed = ticket
        if stat.S_ISDIR(info.st_mode):
            if not os.path.samestat(path.stat(), info):
                abort(409, '目录已替换，请重新下载')
            response = Response(_tar(path, info, allowed), mimetype='application/x-tar')
            filename = (secure_filename(path.name) or 'resource') + '.tar'
            response.headers['Content-Disposition'] = dump_options_header('attachment', {'filename':filename})
        else:
            source = os.fdopen(_open(path, info), 'rb')
            response = send_file(source, as_attachment=True, download_name=path.name,
                                 mimetype='application/octet-stream', conditional=False)
            response.content_length = info.st_size
        response.headers['Cache-Control'] = 'private, no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response
