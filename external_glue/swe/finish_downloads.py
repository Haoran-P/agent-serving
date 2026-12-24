#!/usr/bin/env python3
"""Detached download supervisor: resume, validate, and enable local read access."""
import concurrent.futures
import hashlib
import json
import os
import stat
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PYTHON = BASE / '.conda/envs/thunderagent/bin/python'
MODEL = BASE / 'models/Qwen3.6-35B-A3B'
DATA = BASE / 'datasets/SWE-bench_Lite-48'
STATE = BASE / 'downloads'
LOCK = threading.Lock()
STATUS = {'sharing': 'readable by accounts on this server; no network service published'}
ENV = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
ENV.update(NO_PROXY='*', no_proxy='*', MODELSCOPE_ENDPOINT='https://www.modelscope.cn', MODELSCOPE_DOMAIN='www.modelscope.cn', MODELSCOPE_CACHE=str(BASE / '.cache/modelscope'))


def status(key, value):
    with LOCK:
        STATUS[key] = value
        STATUS['updated_at'] = datetime.now(timezone.utc).isoformat()
        tmp=STATE / 'status.json.tmp'
        tmp.write_text(json.dumps(STATUS, indent=2, ensure_ascii=False)+'\n')
        tmp.replace(STATE / 'status.json')
        print(key, value, flush=True)


def share(path):
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d != '.git']
        os.chmod(root, os.stat(root).st_mode | 0o555)
        for name in files:
            p=Path(root)/name
            if not p.is_symlink():
                mode=p.stat().st_mode
                os.chmod(p, mode | 0o444 | (0o111 if mode & 0o111 else 0))


def active(kind):
    for item in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=item.read_bytes().split(b'\0')
            if kind=='model':
                match=any(a.endswith(b'/bin/modelscope') for a in args) and b'Qwen/Qwen3.6-35B-A3B' in args
            else:
                match=str(BASE/'scripts/download_swe_images.py').encode() in args
            if match:return True
        except (OSError, ProcessLookupError):pass
    return False


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def model_complete():
    files=json.loads((STATE/'qwen36-manifest.json').read_text())
    return all((MODEL/f['Path']).is_file() and (MODEL/f['Path']).stat().st_size==f['Size'] for f in files if f.get('Type')!='tree' and 'Size' in f)


def images_complete():
    try:
        index=json.loads((DATA/'images/index.json').read_text())
        return {m['annotations']['org.opencontainers.image.ref.name'] for m in index['manifests']}==set((DATA/'instance_ids.txt').read_text().splitlines())
    except (OSError,KeyError,ValueError):return False


def run_task(kind, command, complete, verify):
    try:
        status(kind, {'state':'downloading','log':str(STATE/(kind+'.log'))})
        while active(kind):time.sleep(20)
        for attempt in range(3):
            if complete():break
            with (STATE/(kind+'.log')).open('a') as log:
                result=subprocess.run(command,env=ENV,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode==0 and complete():break
            time.sleep(10)
        if not complete():raise RuntimeError('Download incomplete after retries; see log')
        status(kind,{'state':'verifying'})
        verify()
        path=MODEL if kind=='model' else DATA/'images'
        share(path)
        status(kind,{'state':'complete','path':str(path),'sharing':'local read access'})
    except Exception as exc:
        status(kind,{'state':'failed','error':str(exc),'log':str(STATE/(kind+'.log'))})


def verify_model():
    from safetensors import safe_open
    files=json.loads((STATE/'qwen36-manifest.json').read_text())
    for item in files:
        expected=item.get('Sha256') or item.get('sha256')
        if expected and sha256(MODEL/item['Path'])!=expected:raise ValueError('SHA256 mismatch: '+item['Path'])
    index=json.loads((MODEL/'model.safetensors.index.json').read_text())
    shards=set(index['weight_map'].values())
    for name in shards:
        with safe_open(str(MODEL/name),framework='pt',device='cpu') as f:
            keys=set(f.keys())
            assert all(key in keys for key,shard in index['weight_map'].items() if shard==name)
    assert not list(MODEL.glob('*.incomplete'))
    (STATE/'model-verification.json').write_text(json.dumps({'shards':len(shards),'sha256':('passed' if all(f.get('Sha256') or f.get('sha256') for f in files if f['Path'].endswith('.safetensors')) else 'not independently checked: source hashes missing'),'file_sizes':'passed','weight_index':'passed','verified_at':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')


def verify_images():
    root=DATA/'images'
    index=json.loads((root/'index.json').read_text())
    checked=set()
    def check(d):
        digest=d['digest'];path=root/'blobs'/digest.replace(':','/')
        assert path.stat().st_size==d['size'],str(path)
        if digest not in checked:
            assert sha256(path)==digest.split(':')[1],str(path)
            checked.add(digest)
        return path
    for descriptor in index['manifests']:
        manifest=json.loads(check(descriptor).read_bytes())
        for blob in [manifest['config'],*manifest['layers']]:check(blob)
    (STATE/'images-verification.json').write_text(json.dumps({'images':len(index['manifests']),'verified_blobs':len(checked),'sha256':'passed','verified_at':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')


def main():
    share(BASE/'ThunderAgent')
    # Data files are already complete. Image files become readable as downloaded.
    for p in DATA.iterdir():
        if p.is_file():os.chmod(p,p.stat().st_mode|0o444)
    status('dataset',{'state':'complete','count':48,'path':str(DATA),'sharing':'local read access'})
    status('ThunderAgent',{'state':'shared','path':str(BASE/'ThunderAgent'),'sharing':'local read access'})
    commands={
        'model':[str(BASE/'.conda/envs/thunderagent/bin/modelscope'),'download','Qwen/Qwen3.6-35B-A3B','--local-dir',str(MODEL),'--cache-dir',str(BASE/'.cache/modelscope'),'--max-workers','8'],
        'images':[str(PYTHON),'-u',str(BASE/'scripts/download_swe_images.py')],
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(run_task,'model',commands['model'],model_complete,verify_model),pool.submit(run_task,'images',commands['images'],images_complete,verify_images)]
        for task in tasks:task.result()


if __name__=='__main__':main()
