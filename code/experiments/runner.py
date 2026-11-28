"""Parallel, resumable task runner with per-task timeouts.

Tasks of a "chain" (same experiment/method/config, increasing d) are released in
order: once a method times out at size d, all larger sizes of the same chain are
recorded as timeouts without being run, and the remaining seeds of a timed-out
configuration are skipped as well.
"""
import json
import os
import resource
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def task_key(t):
    return json.dumps({k: t[k] for k in sorted(t) if k not in ('timeout',)}, sort_keys=True)


def chain_key(t):
    return json.dumps({k: t[k] for k in sorted(t) if k not in ('timeout', 'd', 'seed')}, sort_keys=True)


def load_done(path):
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get('status') == 'error':
                    continue  # retry after a code fix
                t = {k: r[k] for k in r['_task_keys']}
                done[task_key(t)] = r
    return done


def _proc_cpu(pid):
    """CPU seconds of `pid` from /proc (all threads). 0 if the process is gone."""
    try:
        hz = os.sysconf('SC_CLK_TCK')
        with open(f'/proc/{pid}/stat') as f:
            raw = f.read()
        rest = raw[raw.rfind(')') + 2:].split()
        return (int(rest[11]) + int(rest[12])) / float(hz)
    except Exception:
        return 0.0


def _run_limited(payload, tt):
    """Run one task, stopping at `tt` seconds of child CPU time.

    RLIMIT_CPU is requested as a first line of defence, but some environments
    do not honour the hard limit, so the parent also polls /proc and kills the
    process group. A paused host does not accumulate CPU, so this does not
    false-trigger. A loose wall-clock cap (max(4*tt, tt+900)) is only a backstop
    for a wedged process that is not using CPU.
    """
    def _lim(limit=int(tt)):
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (limit, limit + 5))
        except Exception:
            pass

    proc = subprocess.Popen(
        [PY, os.path.join(HERE, 'run_one.py'), json.dumps(payload)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True, preexec_fn=_lim,
    )
    wall_cap = max(4 * tt, tt + 900)
    t0 = time.time()
    try:
        while True:
            try:
                out, err = proc.communicate(timeout=2)
                rc = proc.returncode
                break
            except subprocess.TimeoutExpired:
                cpu = _proc_cpu(proc.pid)
                if cpu >= tt or (time.time() - t0) >= wall_cap:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.communicate(timeout=10)
                    except Exception:
                        pass
                    raise subprocess.TimeoutExpired(proc.args, tt)
        if rc in (124, -signal.SIGXCPU, -signal.SIGKILL):
            line = [l for l in (out or '').splitlines() if l.startswith('RESULT ')]
            if not line:
                raise subprocess.TimeoutExpired(proc.args, tt)
        line = [l for l in (out or '').splitlines() if l.startswith('RESULT ')]
        if line:
            return json.loads(line[-1][7:])
        return dict(status='error', runtime=time.time() - t0, err=(err or '')[-2000:])
    except subprocess.TimeoutExpired:
        raise
    except Exception as e:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
        return dict(status='error', runtime=time.time() - t0, err=str(e)[-2000:])



def run_tasks(tasks, out_path, workers=6, timeout=900, verbose=True):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = load_done(out_path)
    lock = threading.Lock()
    pending = [t for t in tasks if task_key(t) not in done]
    # seed-0 first, then by size
    pending.sort(key=lambda t: (t.get('seed', 0) != t.get('_first_seed', 0), t.get('d', 0), t.get('seed', 0)))
    chain_status = {}   # chain -> dict d -> 'ok'/'timeout'/'running'
    for r in done.values():
        t = {k: r[k] for k in r['_task_keys']}
        st = 'timeout' if r['status'] in ('timeout', 'skipped_timeout') else 'ok'
        cs = chain_status.setdefault(chain_key(t), {})
        if cs.get(t.get('d', 0)) != 'timeout':
            cs[t.get('d', 0)] = st
    running = {}
    n_total = len(pending)
    counter = [0]

    def record(t, res):
        res['_task_keys'] = sorted(t.keys())
        with lock:
            with open(out_path, 'a') as f:
                f.write(json.dumps(res, default=float) + '\n')
            counter[0] += 1
            if verbose:
                print(f"[{counter[0]}/{n_total}] {t['method']:<12} {t.get('graph','')}{t.get('k','')} d={t.get('d','')} "
                      f"n={t.get('n','')} seed={t.get('seed','')} -> {res['status']} "
                      f"{res.get('shd','')} {res.get('runtime', 0):.1f}s", flush=True)

    def next_task():
        with lock:
            for idx, t in enumerate(pending):
                ck = chain_key(t)
                cs = chain_status.setdefault(ck, {})
                d = t.get('d', 0)
                # any timeout at size <= d in this chain -> skip
                # tasks with no_chain=True (paired verification runs) are never skipped
                if not t.get('no_chain') and any(st == 'timeout' and dd <= d for dd, st in cs.items()):
                    pending.pop(idx)
                    return t, 'skip'
                # wait while a smaller size of the chain is still running (and nothing finished there)
                smaller_running = any(rk[0] == ck and rk[1] < d for rk in running.values())
                if smaller_running:
                    continue
                pending.pop(idx)
                running[id(t)] = (ck, d)
                return t, 'run'
            return (None, 'wait') if pending else (None, 'end')

    def worker():
        while True:
            t, mode = next_task()
            if mode == 'end':
                return
            if mode == 'wait':
                time.sleep(2)
                continue
            if mode == 'skip':
                res = dict(t)
                res.update(status='skipped_timeout', runtime=float('nan'))
                record(t, res)
                continue
            tt = t.get('timeout', timeout)
            t0 = time.time()
            payload = {k: v for k, v in t.items() if k not in ('_first_seed',)}
            try:
                res = _run_limited(payload, tt)
                res.update({k: t[k] for k in t})
            except subprocess.TimeoutExpired:
                res = dict(t)
                res.update(status='timeout', runtime=float(tt))
            with lock:
                running.pop(id(t), None)
                cs = chain_status.setdefault(chain_key(t), {})
                if res['status'] == 'timeout':
                    cs[t.get('d', 0)] = 'timeout'
                elif cs.get(t.get('d', 0)) != 'timeout':
                    cs[t.get('d', 0)] = 'ok'
            record(t, res)

    ths = [threading.Thread(target=worker) for _ in range(workers)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
