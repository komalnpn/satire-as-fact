"""Regenerate the CPU verification record; this never fits a scientific pilot."""
import json
import os
import subprocess
import sys
import time
from .common import ROOT, RESULTS, save
from .provenance import environment, sha256


def main():
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    checks = []
    for args in [["-m", "pytest", "-q"], ["-m", "src.preflight"]]:
        start = time.perf_counter()
        process = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True)
        checks.append(dict(command=[sys.executable,*args], returncode=process.returncode,
                           seconds=time.perf_counter()-start, stdout=process.stdout, stderr=process.stderr))
        print(process.stdout, end="")
        if process.stderr:
            print(process.stderr, file=sys.stderr, end="")
    passed = all(r["returncode"] == 0 for r in checks)
    record = dict(passed=passed, scientific_gates_measured=False, environment=environment(), checks=checks,
        source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/"src").glob("*.py"))},
        tests_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/"tests").glob("*.py"))})
    save(RESULTS/"cpu-checks.json",json.dumps(record,indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
