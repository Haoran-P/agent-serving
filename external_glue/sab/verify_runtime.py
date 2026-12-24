"""Exercise the offline SAB runtime in new run directories, without an LLM."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import runtime

PROBES = {
    "raster": """import rasterio as rio, numpy as np
from rasterio.env import get_gdal_config
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
source=np.arange(16,dtype=np.uint8).reshape((4,4))
transform=from_origin(0,4,1,1)
with rio.Env():
    assert get_gdal_config('GDAL_CACHEMAX')==64*(1<<20)
    out=np.zeros_like(source)
    reproject(source,out,src_transform=transform,dst_transform=transform,src_crs='EPSG:4326',dst_crs='EPSG:4326',resampling=Resampling.nearest)
    with rio.open('home/check.tif','w',driver='GTiff',width=4,height=4,count=1,dtype='uint8',transform=transform,crs='EPSG:4326') as f:f.write(out,1)
    with rio.open('home/check.tif') as f:assert np.array_equal(f.read(1),source)
print(rio.__version__, rio.__gdal_version__)""",
    "cpu_torch_and_graph": """import torch, numpy as np
from scipy.stats import spearmanr
from torch_geometric.nn import GCNConv
s=torch.from_numpy(np.arange(25)).float().numpy()
assert spearmanr(s,s).statistic>.99 and not torch.cuda.is_available()
v=GCNConv(2,4)(torch.ones((3,2)),torch.tensor([[0,1,2],[1,2,0]]))
assert tuple(v.shape)==(3,4) and torch.isfinite(v).all()
print(torch.__version__)""",
    "single_cell": """import anndata as ad, scanpy as sc, muon as mu, awkward as ak
import numpy as np, h5py, seaborn as sns, matplotlib.pyplot as plt
a=ad.AnnData(np.array([[1.,2.],[3.,4.]]));sc.pp.normalize_total(a,target_sum=10);a.write_h5ad('home/a.h5ad')
assert np.allclose(ad.read_h5ad('home/a.h5ad').X.sum(axis=1),10)
m=mu.MuData({'rna':a});m.mod['rna'].obsm['airr']=ak.Array([[1],[2,3]]);m.write('home/m.h5mu')
assert mu.read('home/m.h5mu').mod['rna'].shape==(2,2)
with h5py.File('home/a.h5ad') as f: assert 'X' in f
sns.heatmap(a.X);plt.savefig('home/heat.png')
print(sc.__version__,ad.__version__,mu.__version__)""",
    "molecules": """from rdkit import Chem,rdBase
from rdkit.Chem import Draw
from deepchem.feat import CircularFingerprint
import networkx as nx
assert Draw.MolToImage(Chem.MolFromSmiles('CCO')).size==(300,300)
assert CircularFingerprint(size=128).featurize(['CCO']).shape==(1,128)
assert nx.shortest_path_length(nx.path_graph(4),0,3)==3
print(rdBase.rdkitVersion,nx.__version__)""",
    "analysis": """import numpy as np, shap,MDAnalysis,cv2
from MDAnalysis.lib.distances import distance_array
from sklearn.tree import DecisionTreeRegressor
x=np.array([[0,0],[0,1],[1,0],[1,1]]);y=x.sum(axis=1);model=DecisionTreeRegressor(random_state=1).fit(x,y)
e=shap.TreeExplainer(model); assert np.allclose(np.sum(e.shap_values(x),axis=1)+e.expected_value,model.predict(x))
assert np.allclose(distance_array(np.array([[0.,0.,0.]]),np.array([[1.,2.,2.]])),3)
a=np.zeros((9,9),np.uint8);a[3:6,3:6]=255
assert cv2.connectedComponents(a)[0]==2
print(shap.__version__,MDAnalysis.__version__,cv2.__version__)""",
    "materials": """from modnet.preprocessing import MODData
from pymatgen.core import Composition
assert Composition('NaCl').num_atoms==2
print(MODData.__name__)""",
    "file_size_budget": """import errno
import os
from pathlib import Path
import resource
import signal

limit = 128 * 2**20
assert resource.getrlimit(resource.RLIMIT_FSIZE) == (limit, limit)
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
target = Path('home/limit.bin')
data = b'Q' * 2**20
with target.open('wb', buffering=0) as stream:
    for _ in range(10):
        assert stream.write(data) == len(data)
    assert stream.tell() == 10 * 2**20
    stream.seek(limit - 1)
    assert stream.write(b'x') == 1
    try:
        stream.write(b'y')
    except OSError as exc:
        assert exc.errno == errno.EFBIG
    else:
        raise AssertionError('file size limit was not enforced')
assert target.stat().st_size == limit
with target.open('rb') as stream:
    stream.seek(9 * 2**20)
    assert stream.read(2**20) == data
target.unlink()
print('wrote/read 10 MiB of data, wrote at 128 MiB boundary, rejected excess with EFBIG')""",
    "joblib_sklearn": """import os
import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_info
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

x = np.arange(24).reshape(-1, 1)
y = (x[:, 0] >= 12).astype(int)
assert os.environ['JOBLIB_MULTIPROCESSING'] == '0'
assert any(row['user_api'] == 'blas' and row['num_threads'] == 1 for row in threadpool_info())
for n_jobs in (-1, 2):
    grid = GridSearchCV(KNeighborsClassifier(), {'n_neighbors':[1, 3]}, cv=3, n_jobs=n_jobs)
    grid.fit(x, y)
    assert np.mean(grid.predict(x) == y) >= 0.95
    forest = RandomForestClassifier(n_estimators=12, random_state=3, n_jobs=n_jobs)
    forest.fit(x, y)
    assert np.mean(forest.predict(x) == y) >= 0.95
    for prefer in ('threads', 'processes'):
        workers = Parallel(n_jobs=n_jobs, prefer=prefer)(delayed(os.getpid)() for i in range(3))
        assert workers == [os.getpid()] * 3
print('GridSearchCV, thread-preferring RandomForest, explicit and automatic joblib workers: all run serially')""",
    "execution_policy": """import os, resource, socket
assert os.getuid()!=0 and resource.getrlimit(resource.RLIMIT_CPU)==(90,90)
assert resource.getrlimit(resource.RLIMIT_AS)==(6*2**30,6*2**30)
with open('/dev/urandom','rb') as f:assert len(f.read(1024))==1024
try: socket.socket()
except PermissionError:pass
else:raise RuntimeError('Network restriction missing')
print('offline, unprivileged, memory and CPU budgets preserved')""",
}


def run_probe(directory, name, program, index):
    root=directory/'rootfs'
    with tempfile.TemporaryDirectory(dir=root,prefix='runtime-check-') as folder:
        case=Path(folder);case.chmod(0o755)
        home=case/'home';home.mkdir(mode=0o700);uid=39120+index
        if os.geteuid() == 0 and os.environ.get('BENCH_FORCE_PROOT') != '1': os.chown(home,uid,uid)
        (case/'test.py').write_text(program+'\n')
        run=subprocess.run([sys.executable,str((directory/'chroot_python.py') if (os.geteuid() == 0 and os.environ.get('BENCH_FORCE_PROOT') != '1') else (Path(__file__).resolve().parent/'rootless_sab_python.py')),str(root),'/'+case.name,str(uid),'test.py'],
                           capture_output=True,text=True,timeout=125)
        return name,dict(returncode=run.returncode,output=run.stdout.strip()[-350:],
                         error=run.stderr[-1200:] if run.returncode else '')


def main():
    lock=json.loads((runtime.STORE/'wheel-lock.json').read_text())
    bundled={p.name for p in (runtime.STORE/'wheelhouse').glob('*.whl')}
    if bundled!=set(lock):
        raise ValueError('The bundled SAB wheelhouse differs from the pinned wheel lock')
    if not all(runtime.sha256(runtime.STORE/'wheelhouse'/n)==row['sha256'] for n,row in lock.items()):
        raise ValueError('SAB offline wheel artifact failed its integrity check')
    report={'verified_wheels':len(lock)}
    with tempfile.TemporaryDirectory(prefix='sab-check-runtime-') as temp:
        base=Path(temp);one=base/'first';two=base/'second'
        start=time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as pool:
            ids=list(pool.map(runtime.install,[one,one]))
        assert ids==[runtime.fingerprint()]*2
        assert runtime.install(two)==ids[0]
        report['install_and_idempotence_seconds']=round(time.monotonic()-start,3)
        seed_a=(one/'rootfs/dev/urandom').open('rb');seed_b=(two/'rootfs/dev/urandom').open('rb')
        with seed_a,seed_b:
            assert seed_a.read(512)!=seed_b.read(512)
        start=time.monotonic()
        for _ in range(50):
            assert runtime.ensure_installed(one)==ids[0]
        report['mean_fast_check_ms']=round((time.monotonic()-start)*20,3)
        probes=dict(PROBES)
        extra_file=runtime.STORE/'extra-controls.json'
        if extra_file.is_file():probes.update(json.loads(extra_file.read_text()))
        with ThreadPoolExecutor(max_workers=4) as pool:
            checks=[pool.submit(run_probe,one,name,script,i) for i,(name,script) in enumerate(probes.items())]
            report['functional_controls']=dict(x.result() for x in checks)
        optional=['oggm','phonopy','cartopy','contextily','dgl','tensorflow','skimage','tifffile']
        probe="import importlib.util,json; print(json.dumps({n:importlib.util.find_spec(n) is not None for n in "+repr(optional)+"}))"
        _,status=run_probe(one,'availability',probe,len(PROBES)+1)
        assert status['returncode']==0,status
        report['other_modules_observed_in_intermediate_attempts']=json.loads(status['output'])
        legacy=base/'legacy';(legacy/'rootfs').mkdir(parents=True);(legacy/'rootfs/preserve').write_text('legacy')
        try:runtime.install(legacy)
        except ValueError as exc:
            assert 'unregistered' in str(exc) and (legacy/'rootfs/preserve').read_text()=='legacy'
        else:raise RuntimeError('Unregistered legacy run was accepted')
        (two/'chroot_python.py').write_text('invalid')
        try:runtime.ensure_installed(two)
        except ValueError: pass
        else:raise RuntimeError('Damaged launcher was accepted')
        report.update(legacy_preserved=True,modified_launcher_refused=True,concurrent_install=True,
                      distinct_entropy=True,fingerprint=ids[0])
    report['measured_utc']=datetime.now(timezone.utc).isoformat()
    print(json.dumps(report,indent=2))
    return int(any(r['returncode']!=0 for r in report['functional_controls'].values()))


if __name__=='__main__':
    raise SystemExit(main())
