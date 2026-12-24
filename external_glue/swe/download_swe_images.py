#!/usr/bin/env python3
"""Fetch this project's 48 SWE images into a shared OCI layout, without proxies."""
import concurrent.futures
import hashlib
import json
import re
import threading
import time
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parents[1] / 'datasets/SWE-bench_Lite-48'
OUT = BASE / 'images'
BLOBS = OUT / 'blobs/sha256'
REGISTRY = 'https://docker.1ms.run'
ACCEPT = ', '.join(['application/vnd.oci.image.index.v1+json', 'application/vnd.oci.image.manifest.v1+json', 'application/vnd.docker.distribution.manifest.list.v2+json', 'application/vnd.docker.distribution.manifest.v2+json'])
locks = {}
locks_guard = threading.Lock()
index_guard = threading.Lock()


def digest_bytes(data):
    return 'sha256:' + hashlib.sha256(data).hexdigest()


def blob_path(digest):
    if not re.fullmatch(r'sha256:[0-9a-f]{64}', digest):
        raise ValueError('Unsupported digest')
    return BLOBS / digest.split(':')[1]


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


class Registry:
    def __init__(self, repo):
        self.repo = repo
        self.session = requests.Session()
        self.session.trust_env = False
        self.headers = {'Accept': ACCEPT}

    def get(self, kind, reference, **kwargs):
        url = f'{REGISTRY}/v2/{self.repo}/{kind}/{reference}'
        response = self.session.get(url, headers=self.headers, timeout=(20, 90), **kwargs)
        if response.status_code == 401:
            challenge = dict(re.findall(r'(\w+)="([^"]+)"', response.headers.get('WWW-Authenticate', '')))
            response.close()
            realm = challenge.pop('realm')
            if not realm.startswith(REGISTRY + '/'):
                raise ValueError('Unexpected token endpoint')
            token_response = self.session.get(realm, params=challenge, timeout=(20, 30))
            token_response.raise_for_status()
            token = token_response.json()
            self.headers['Authorization'] = 'Bearer ' + (token.get('token') or token['access_token'])
            response = self.session.get(url, headers=self.headers, timeout=(20, 90), **kwargs)
        response.raise_for_status()
        return response

    def manifest(self, reference):
        with self.get('manifests', reference) as response:
            raw = response.content
            digest = digest_bytes(raw)
            if reference.startswith('sha256:') and reference != digest:
                raise ValueError('Manifest digest mismatch')
            header_digest = response.headers.get('Docker-Content-Digest')
            if header_digest and header_digest != digest:
                raise ValueError('Registry manifest digest mismatch')
        blob_path(digest).write_bytes(raw)
        data = json.loads(raw)
        return data, {'mediaType': data['mediaType'], 'digest': digest, 'size': len(raw)}

    def blob(self, descriptor):
        digest, size = descriptor['digest'], descriptor['size']
        target = blob_path(digest)
        with locks_guard:
            lock = locks.setdefault(digest, threading.Lock())
        with lock:
            if target.exists() and target.stat().st_size == size:
                # Existing complete blobs were hash-verified before atomic rename.
                return
            part = target.with_suffix('.partial')
            for attempt in range(5):
                try:
                    offset = part.stat().st_size if part.exists() else 0
                    headers = self.headers.copy()
                    if offset:
                        self.headers['Range'] = f'bytes={offset}-'
                    try:
                        response = self.get('blobs', digest, stream=True)
                    finally:
                        self.headers.pop('Range', None)
                    with response:
                        if offset and response.status_code == 206:
                            if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                                raise ValueError('Invalid resume offset')
                            mode = 'ab'
                        else:
                            mode = 'wb'
                        with part.open(mode) as f:
                            for chunk in response.iter_content(4 * 1024 * 1024):
                                if chunk:
                                    f.write(chunk)
                    if part.stat().st_size != size:
                        raise ValueError('Blob size mismatch')
                    sha = hashlib.sha256()
                    with part.open('rb') as f:
                        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
                            sha.update(chunk)
                    if 'sha256:' + sha.hexdigest() != digest:
                        part.unlink()
                        raise ValueError('Blob SHA256 mismatch')
                    part.replace(target)
                    return
                except (requests.RequestException, ValueError) as exc:
                    if isinstance(exc, requests.HTTPError) and exc.response.status_code == 416 and part.exists():
                        part.unlink()
                    print(f'RETRY {self.repo} {digest[:19]} {type(exc).__name__} attempt={attempt+1}', flush=True)
                    if attempt == 4:
                        raise
                    time.sleep(min(2 ** attempt, 16))


def pull(instance_id):
    repo = 'swebench/sweb.eval.x86_64.' + instance_id.replace('__', '_1776_').lower()
    client = Registry(repo)
    manifest, descriptor = client.manifest('latest')
    if 'manifests' in manifest:
        matches = [m for m in manifest['manifests'] if m.get('platform', {}).get('os') == 'linux' and m.get('platform', {}).get('architecture') == 'amd64']
        if len(matches) != 1:
            raise ValueError(f'Expected one linux/amd64 image for {repo}')
        manifest, descriptor = client.manifest(matches[0]['digest'])
    for item in [manifest['config'], *manifest['layers']]:
        client.blob(item)
    config = json.loads(blob_path(manifest['config']['digest']).read_bytes())
    if config.get('architecture') != 'amd64' or config.get('os') != 'linux':
        raise ValueError('Wrong platform')
    descriptor['annotations'] = {'org.opencontainers.image.ref.name': instance_id, 'io.swebench.original.image': 'docker.io/' + repo + ':latest', 'io.swebench.mirror': REGISTRY}
    with index_guard:
        index_path = OUT / 'index.json'
        index = json.loads(index_path.read_text())
        index['manifests'] = [m for m in index['manifests'] if m.get('annotations', {}).get('org.opencontainers.image.ref.name') != instance_id]
        index['manifests'].append(descriptor)
        atomic_json(index_path, index)
        print(f"COMPLETE {len(index['manifests'])}/48 {instance_id}", flush=True)


def main():
    ids = (BASE / 'instance_ids.txt').read_text().splitlines()
    assert len(ids) == len(set(ids)) == 48
    BLOBS.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / 'oci-layout', {'imageLayoutVersion': '1.0.0'})
    if not (OUT / 'index.json').exists():
        atomic_json(OUT / 'index.json', {'schemaVersion': 2, 'mediaType': 'application/vnd.oci.image.index.v1+json', 'manifests': []})
    (BASE / 'image_names.txt').write_text(''.join('docker.io/swebench/sweb.eval.x86_64.' + iid.replace('__', '_1776_').lower() + ':latest\n' for iid in ids))
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(pull, iid): iid for iid in ids}
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                failures.append({'instance_id': futures[future], 'error': type(exc).__name__})
                print(f'FAILED {futures[future]} {type(exc).__name__}', flush=True)
    atomic_json(OUT / 'download_status.json', {'requested': 48, 'failures': failures, 'mirror': REGISTRY, 'proxy': False})
    if failures:
        raise SystemExit(1)
    print('ALL_48_IMAGES_DOWNLOADED', flush=True)


if __name__ == '__main__':
    main()
