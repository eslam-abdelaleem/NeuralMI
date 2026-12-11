"""Run every script that the stopped readers left, each with a time limit, and keep its output."""
import subprocess, sys, time
from pathlib import Path
base = Path(sys.argv[1]); folder = sys.argv[2]
out = base / 'outputs' / folder; out.mkdir(parents=True, exist_ok=True)
for script in sorted((base / folder).glob('*.py')):
    if script.name in ('common.py', 'harness.py', 'run_all.py'):
        continue
    start = time.time()
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=240)
        text, err = r.stdout, r.stderr
        status = f"exit {r.returncode}"
    except subprocess.TimeoutExpired as exc:
        text, err, status = (exc.stdout or b'').decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ''), '', 'timeout'
    tail = '\n'.join(l for l in err.splitlines() if 'neural_mi - ' not in l)[-1500:]
    (out / (script.stem + '.txt')).write_text(f"# {script.name}: {status}, {time.time() - start:.0f} s\n{text}\n# stderr tail\n{tail}\n")
    print(folder, script.name, status, f"{time.time() - start:.0f}s", flush=True)
