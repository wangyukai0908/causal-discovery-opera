"""Kill newly started run_one.py workers once they exceed a CPU budget.

Used as a safety net for a runner process that was started before the
in-process / parent-poll watchdog landed. Existing (whitelisted) tasks are
left alone even if they are already over the limit.
"""
import os, sys, time, signal, json

LIMIT = float(os.environ.get('CDHD_CPU_LIMIT', '1800'))
WHITELIST = {int(x) for x in os.environ.get('CDHD_WHITELIST', '').split(',') if x.strip()}
HZ = os.sysconf('SC_CLK_TCK')


def cpu(pid):
    try:
        with open(f'/proc/{pid}/stat') as f:
            raw = f.read()
        rest = raw[raw.rfind(')') + 2:].split()
        return (int(rest[11]) + int(rest[12])) / float(HZ)
    except Exception:
        return 0.0


def is_run_one(pid):
    try:
        cmd = open(f'/proc/{pid}/cmdline', 'rb').read().decode('utf-8', 'replace')
        return 'run_one.py' in cmd
    except Exception:
        return False


def main():
    print(f'sidecar limit={LIMIT}s whitelist={sorted(WHITELIST)}', flush=True)
    killed = set()
    while True:
        for name in os.listdir('/proc'):
            if not name.isdigit():
                continue
            pid = int(name)
            if pid in WHITELIST or pid in killed or not is_run_one(pid):
                continue
            c = cpu(pid)
            if c >= LIMIT:
                try:
                    os.kill(pid, signal.SIGKILL)
                    killed.add(pid)
                    print(f'killed pid={pid} cpu={c:.1f}s', flush=True)
                except ProcessLookupError:
                    pass
        time.sleep(2)


if __name__ == '__main__':
    main()
