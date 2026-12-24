"""Run one native SAB task and export model, tool and grading events on the host clock."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def read(path):
    return json.loads(path.read_text())


def lines(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def span(category, label, start, end, track, metadata):
    return dict(type='span', category=category, label=label, start=start, end=end,
                track=track, metadata=metadata)


def sab_events(folder, task_id):
    events = []
    parts = [(0, folder / 'fresh_direct' / 'tasks' / task_id)]
    attempts = folder / 'tasks' / task_id / 'attempts'
    if attempts.is_dir():
        parts += [(int(p.name), p) for p in attempts.iterdir() if p.is_dir() and p.name != '0']
    for num, loc in sorted(parts):
        tm = lines(loc / 'generation-events.jsonl')
        if tm:
            gen = read(loc / 'generation.json')
            metadata = dict(role='agent', attempt=num, status=gen.get('status'),
                            request_id=gen.get('response_id'), server_metrics=gen.get('server_metrics'))
            metadata.update(gen.get('usage') or {})
            events.append(span('model', '在线初稿' if num == 0 else f'模型修订 {num}',
                               tm[0]['monotonic_ns'], tm[-1]['monotonic_ns'], '模型', metadata))
        evs = lines(attempts / str(num) / 'events.jsonl')
        by = {r['event']: r for r in evs}
        for phase, category, track in [('prediction_execution','tool','执行'),
                                       ('prediction_judge','grade','判分')]:
            begin = by.get(phase + '_start')
            if begin:
                stop = by.get(phase + '_end', {})
                events.append(span(category, f'{track} · 尝试 {num}', begin['monotonic_ns'],
                                   stop.get('monotonic_ns'), track,
                                   {'attempt':num, 'returncode':stop.get('returncode')}))
    return sorted(events,key=lambda x: x['start'])


def run_sab(task_id, out, start):
    if not task_id.isdecimal() or not (ROOT / 'sab' / task_id / 'selection.json').is_file():
        raise ValueError('SAB job absent from the run inventory')
    folder = ROOT / 'sab' / task_id
    if (folder / 'fresh_direct' / 'tasks' / task_id / 'generation.json').exists() or (folder / 'tasks' / task_id).exists():
        raise RuntimeError('SAB run directory is not fresh')
    direct = module('direct_generation', folder / 'fresh_direct/generate.py')
    workflow = module('self_debug', folder / 'self_debug.py')
    task = next(t for t in read(folder/'selection.json')['tasks'] if t['instance_id'] == int(task_id))
    payload = read(folder/f'initial-request-{task_id}.json')
    sys.path.insert(0, str(Path(read(folder/'connection.json')['scorer']).parent))
    from runner import decode_reply
    served = read(folder/'served-model.json')
    if served['id'] != payload['model']:
        raise ValueError('The prepared model request differs from the launch identity')
    allowed = {served['id'], served.get('root')} - {None}
    def decode(data):
        return decode_reply(data, allowed)
    assert len(payload['messages']) == 1 and payload['messages'][0]['role'] == 'user'
    gen = direct.generate(task, payload, decode)
    if gen['status'] == 'generation_error':
        raise RuntimeError('SAB online initial request failed: ' + str(gen.get('error')))
    # An unparseable initial answer is an unsuccessful candidate. Supply its raw
    # completed response to the existing revision loop for a genuine repair chance.
    initial_text = None
    if gen['status'] == 'no_python_block':
        loc = folder / 'fresh_direct' / 'tasks' / task_id
        _, _, initial_text = decode((loc / 'response.json').read_bytes())
    result = workflow.evaluate_task(task, read(folder/'schema.json').get(task_id), 10, decode, initial_text)
    selected = result['selected_grade']
    score = selected.get('native_success')
    status = 'graded' if score is not None else 'ungraded'
    return dict(id=f'sab/{task_id}',label=f'SAB · Verified {task_id}',start=start,end=time.monotonic_ns(),
                events=sab_events(folder, task_id), metadata={'benchmark':'sab', 'task_id':task_id,
                    'status':status,'score':score,'passed':None if score is None else bool(score),
                    'selected_attempt':result['selected_attempt'],'selected_status':selected.get('status'),
                    'revision_requests':result['revision_requests'], 'raw_dir':str(folder)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('bench', choices=['sab'])
    parser.add_argument('task_id')
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    args.outdir.mkdir(exist_ok=True, parents=True)
    output = args.outdir / 'task.json'
    if output.exists():
        parser.error('job output exists')
    start = time.monotonic_ns()
    try:
        task = run_sab(args.task_id, args.outdir, start)
    except Exception as error:
        (args.outdir / 'adapter-error.log').write_text(traceback.format_exc())
        task = dict(id=f'{args.bench}/{args.task_id}',label=f'{args.bench.upper()} · {args.task_id}',
                    start=start,end=time.monotonic_ns(),
                    events=sab_events(ROOT/'sab'/args.task_id, args.task_id),
                    metadata={'benchmark':args.bench,'task_id':args.task_id,'status':'error',
                              'passed':None,'score':None,'error':str(error)})
    temp = output.with_suffix('.tmp')
    temp.write_text(json.dumps(task, ensure_ascii=False, indent=2) + '\n')
    temp.replace(output)
    return int(task['metadata']['status'] == 'error')


if __name__ == '__main__':
    sys.exit(main())
