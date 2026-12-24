import json, os, signal, socket, time
from pathlib import Path

out = Path(__file__).resolve().parent
state = out / 'owner.json'
work = Path((out / 'temporary-path.txt').read_text().strip())
assert work.parent == Path('/tmp') and work.name.startswith('tac-qwen-owncloud.turn30.')
record = json.loads(state.read_text())
pid = record['pid']
proc = Path('/proc') / str(pid)

def is_ours():
    try:
        ticks = int((proc / 'stat').read_text().split(') ',1)[1].split()[19])
        args = (proc / 'cmdline').read_bytes().split(b'\x00')
        return ticks == record['start_ticks'] and os.fsencode(out / 'start-owncloud.sh') in args and (proc / 'cwd').resolve() == out
    except (FileNotFoundError, ProcessLookupError):
        return False

if is_ours():
    os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        if not is_ours():
            break
        time.sleep(0.2)
if is_ours():
    raise SystemExit('The owned controller is still active.')
owned_left = []
for p in Path('/proc').glob('[0-9]*'):
    try:
        if (p / 'root').resolve() == work / 'bundle/rootfs' or os.fsencode(work / 'bundle/rootfs/dev/urandom') in (p / 'cmdline').read_bytes().split(b'\x00'):
            owned_left.append(p.name)
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        continue
report = {'owned_processes_remaining': owned_left, 'cleanup_complete': not owned_left, 'instance': str(work)}
(out / 'cleanup-verification.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report))
if owned_left:
    raise SystemExit(1)
