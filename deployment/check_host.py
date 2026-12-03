"""Arduino 커널을 PC에서 컴파일해 Python과 비교."""
import subprocess
import tempfile
import io
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as d:
    exe = Path(d) / 'check'
    subprocess.run(
        ['g++', '-std=c++11', '-O2', str(ROOT / 'host_check.cpp'), '-o', str(exe)],
        check=True
    )
    out = subprocess.check_output([str(exe)], input=(ROOT / 'replay_input.csv').read_bytes())
    a = np.loadtxt(io.BytesIO(out), delimiter=',')
    b = np.loadtxt(ROOT / 'replay_expected.csv', delimiter=',', skiprows=1)
    err = np.abs(a - b)
    result = dict(
        samples=int(a.size),
        max_abs_N=float(err.max()),
        rmse_N=float(np.sqrt(np.mean(err ** 2))),
        passed=bool(err.max() < 0.05),
        target='native C++ host; Arduino hardware not measured'
    )
    assert result['passed']
    (ROOT.parent / 'artifacts/host_parity.json').write_text(json.dumps(result, indent=2))
    print(result)
