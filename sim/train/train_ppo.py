#!/usr/bin/env python3
"""Brax PPO trainer for the Genos-Q rev E MJX env (asymmetric actor-critic: actor sees `state`, critic `privileged_state`).

    python sim/train/train_ppo.py --smoke              # CPU pipeline check: a few hundred steps, saves params, ~2-4 min
    python sim/train/train_ppo.py --timesteps 2e8      # real run: needs a CUDA GPU (jax[cuda]); hours, not minutes

The env does its own domain randomisation, auto-reset (fresh randomisation every episode) and truncation, so the trainer
only adds a VmapWrapper - Brax's default AutoResetWrapper would restart every env from the same first state.
Needs: pip install brax (tested: brax 0.14.2, jax 0.12.1, mujoco 4.2.0).
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jp
from brax.envs.base import Env, State
from brax.envs.wrappers.training import VmapWrapper
from brax.io import model as brax_model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from genos_env import Config, GenosEnv  # noqa: E402


def _device_put_replicated(x, devices):
    """jax 0.12 dropped jax.device_put_replicated, which brax 0.14 still calls: same result through a NamedSharding."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    sh = NamedSharding(Mesh(list(devices), ("d",)), PartitionSpec("d"))
    return jax.tree.map(lambda a: jax.device_put(jp.stack([jp.asarray(a)] * len(devices)), sh), x)


try:
    jax.device_put_replicated  # noqa: B018
except AttributeError:
    jax.device_put_replicated = _device_put_replicated


class BraxGenos(Env):
    """brax.envs.Env adapter around GenosEnv (single env; Brax vmaps it)."""

    def __init__(self, cfg: Config = Config()):
        self.env = GenosEnv(cfg)

    def _wrap(self, s, info):
        done = jp.maximum(s["done"], s["truncated"])
        metrics = {"power": s["metrics"]["power"], "vx": s["metrics"]["vx"]}
        # the bookkeeping Brax's EpisodeWrapper would add (PPO logs it): running episode sums, reset after a done step
        keep = 1.0 - info["episode_done"]
        em = {k: v * keep for k, v in info["episode_metrics"].items()}
        em["sum_reward"] = em["sum_reward"] + s["reward"]
        em["length"] = em["length"] + 1.0
        for k, v in metrics.items():
            em[k] = em[k] + v
        info = dict(info, truncation=s["truncated"], steps=s["metrics"]["steps"], episode_done=done,
                    episode_metrics=em, genos=s)
        return State(pipeline_state=s["data"], obs=s["obs"], reward=s["reward"], done=done, metrics=metrics, info=info)

    def reset(self, rng):
        s = self.env.reset(rng)
        z = jp.zeros(())
        info = {"truncation": z, "steps": z, "episode_done": z,
                "episode_metrics": {"sum_reward": z, "length": z, "power": z, "vx": z}, "genos": s}
        return State(pipeline_state=s["data"], obs=s["obs"], reward=s["reward"], done=z,
                     metrics={"power": z, "vx": z}, info=info)

    def step(self, state, action):
        return self._wrap(self.env.step(state.info["genos"], action), state.info)

    @property
    def observation_size(self):
        return {"state": (self.env.obs_size,), "privileged_state": (self.env.priv_size,)}

    @property
    def action_size(self):
        return self.env.nu

    @property
    def backend(self):
        return "mjx"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run to check the pipeline end to end")
    ap.add_argument("--timesteps", type=float, default=2e8)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--out", type=Path, default=HERE / "runs" / time.strftime("ppo_%Y%m%d_%H%M%S"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.smoke:
        cfg = Config(episode_steps=50)
        kw = dict(num_timesteps=480, num_envs=8, batch_size=8, num_minibatches=2, unroll_length=10,
                  num_updates_per_batch=2, episode_length=50, num_evals=2, num_eval_envs=8)
    else:
        cfg = Config()
        if jax.default_backend() == "cpu":
            print("warning: no GPU backend - a full PPO run on CPU will take days. Use --smoke to check the pipeline.")
        kw = dict(num_timesteps=int(a.timesteps), num_envs=a.num_envs, batch_size=256, num_minibatches=32,
                  unroll_length=20, num_updates_per_batch=4, episode_length=cfg.episode_steps, num_evals=20,
                  num_eval_envs=128)
    env = BraxGenos(cfg)
    net = functools.partial(ppo_networks.make_ppo_networks, policy_hidden_layer_sizes=(256, 128, 128),
                            value_hidden_layer_sizes=(512, 256, 128), policy_obs_key="state", value_obs_key="privileged_state")
    log = []

    def progress(step, metrics):
        row = {"step": int(step), **{k: float(v) for k, v in metrics.items() if k.startswith("eval/") and jp.ndim(v) == 0}}
        log.append(row)
        print(f"step {row['step']:>10d}  eval reward {row.get('eval/episode_reward', float('nan')):8.2f}  "
              f"len {row.get('eval/avg_episode_length', float('nan')):6.1f}", flush=True)

    t0 = time.time()
    make_inference_fn, params, _ = ppo.train(
        environment=env, wrap_env=True, wrap_env_fn=lambda e, **_: VmapWrapper(e), network_factory=net,
        learning_rate=3e-4, entropy_cost=1e-2, discounting=0.97, reward_scaling=1.0, normalize_observations=True,
        action_repeat=1, seed=a.seed, progress_fn=progress, **kw)
    a.out.mkdir(parents=True, exist_ok=True)
    brax_model.save_params(str(a.out / "params"), params)
    (a.out / "log.json").write_text(json.dumps({"config": {k: (list(v) if isinstance(v, tuple) else v)
                                                           for k, v in cfg.__dict__.items()}, "ppo": kw, "log": log}, indent=1))
    # the saved policy loads and acts
    policy = make_inference_fn(brax_model.load_params(str(a.out / "params")), deterministic=True)
    s = env.reset(jax.random.PRNGKey(1))
    act, _ = jax.jit(policy)(s.obs, jax.random.PRNGKey(2))
    ok = act.shape == (env.action_size,) and bool(jp.all(jp.isfinite(act)))
    print(f"trained {kw['num_timesteps']} steps in {time.time() - t0:.0f} s on {jax.default_backend()}; params -> {a.out}; "
          f"reloaded policy acts: {ok}")
    print("PPO", "SMOKE PASS" if (a.smoke and ok) else ("DONE" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
