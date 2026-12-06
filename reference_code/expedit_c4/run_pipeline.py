import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, append, load, now, save, verify_lock


def gpu_snapshot():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    return [{'gpu': int(fields[0]), 'memory_mb': int(fields[1]), 'utilization': int(fields[2])}
            for line in text.splitlines() if (fields := line.split(','))]


def phase(stage, kind, max_wait):
    tasks = list(range(4))
    running = {}
    failures = {}
    wait_started = time.monotonic()
    last_log = 0.0
    while tasks or running:
        for worker, item in list(running.items()):
            status = item['process'].poll()
            if status is None:
                continue
            item['log'].close()
            append(ROOT / 'logs/pipeline_events.jsonl', {'utc': now(), 'event': 'worker_exit',
                   'stage': stage, 'kind': kind, 'worker': worker, 'gpu': item['gpu'], 'code': status})
            del running[worker]
            if status:
                failures[worker] = failures.get(worker, 0) + 1
                if failures[worker] > 1:
                    for active in running.values():
                        active['process'].terminate()
                    raise RuntimeError(f'{stage}/{kind} worker{worker} failed twice; inspect failure log')
                tasks.insert(0, worker)
        snapshot = gpu_snapshot()
        busy = {item['gpu'] for item in running.values()}
        idle = [row['gpu'] for row in snapshot if row['gpu'] not in busy and row['memory_mb'] < 64 and row['utilization'] == 0]
        for gpu in idle:
            if not tasks:
                break
            time.sleep(1)
            recheck = {row['gpu']: row for row in gpu_snapshot()}[gpu]
            if recheck['memory_mb'] >= 64 or recheck['utilization']:
                continue
            worker = tasks.pop(0)
            command = [sys.executable, '-u', str(ROOT / 'code' / ('generate.py' if kind == 'generation' else 'score.py')),
                       '--stage', stage, '--worker', str(worker), '--workers', '4']
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OPENBLAS_NUM_THREADS='1',
                               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
            log = (ROOT / 'logs' / f'{stage}_{kind}_worker{worker}.log').open('a')
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            running[worker] = {'process': process, 'gpu': gpu, 'log': log}
            append(ROOT / 'logs/pipeline_events.jsonl', {'utc': now(), 'event': 'worker_start',
                   'stage': stage, 'kind': kind, 'worker': worker, 'gpu': gpu, 'pid': process.pid,
                   'gpu_idle_checked_twice': True, 'command': command})
            wait_started = time.monotonic()
        if not running and tasks and time.monotonic() - wait_started >= max_wait:
            save(ROOT / 'RESOURCE_BLOCKED.json', {'created_utc': now(), 'stage': stage, 'kind': kind,
                 'waited_seconds': time.monotonic() - wait_started, 'gpu_snapshot': snapshot,
                 'reason': 'No GPU meeting idle memory<64MiB and utilization0% within locked execution wait; did not occupy other tasks GPUs or change model/data/budget',
                 'pending_worker_ids': tasks})
            raise RuntimeError('Resource unavailable; saved RESOURCE_BLOCKED.json')
        if time.monotonic() - last_log > 30:
            append(ROOT / 'logs/resource_poll.jsonl', {'utc': now(), 'stage': stage, 'kind': kind,
                   'snapshot': snapshot, 'active_workers': list(running), 'pending_workers': tasks})
            print(f'{now()} {stage}/{kind} active={list(running)} pending={tasks} gpu={snapshot}', flush=True)
            last_log = time.monotonic()
        if tasks or running:
            time.sleep(10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--idle-wait-seconds', type=int, default=1800)
    args = parser.parse_args()
    verify_lock()
    for stage in ('calibration', 'test'):
        if stage == 'test':
            assert load(ROOT / 'calibration_thresholds.json')['status'] == 'locked'
        phase(stage, 'generation', args.idle_wait_seconds)
        phase(stage, 'scores', args.idle_wait_seconds)
        command = [sys.executable, str(ROOT / 'code/analyze.py'), '--stage', stage]
        subprocess.run(command, cwd=ROOT, check=True,
                       stdout=(ROOT / 'logs' / f'{stage}_analysis.log').open('w'), stderr=subprocess.STDOUT)
    subprocess.run([sys.executable, str(ROOT / 'reproduce_expedit_transfer.py')], cwd=ROOT, check=True,
                   stdout=(ROOT / 'logs/replay.log').open('w'), stderr=subprocess.STDOUT)
    save(ROOT / 'PIPELINE_COMPLETE.json', {'created_utc': now(), 'status': 'complete', 'formal_outputs': 3000})


if __name__ == '__main__':
    main()
