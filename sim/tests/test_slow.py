"""End-to-end checks: every validation gate, the JAX training env and the PPO trainer (CPU, minutes)."""
import subprocess
import sys

import pytest

import validate

pytestmark = pytest.mark.slow


def test_all_validation_gates_pass(capsys):
    rc = validate.main()
    out = capsys.readouterr().out
    assert rc == 0, [l for l in out.splitlines() if l.startswith("[FAIL]")]
    assert "[FAIL]" not in out


def test_env_smoke():
    import genos_env
    assert genos_env.smoke_test(n_envs=4, n_steps=40) == 0


def test_ppo_smoke(tmp_path):
    script = validate.HERE / "train" / "train_ppo.py"
    r = subprocess.run([sys.executable, str(script), "--smoke", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0 and "PPO SMOKE PASS" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    assert (tmp_path / "log.json").is_file()
