"""Run the FEngine RL demo project with a random policy.

Build and install the extension first (from the repository root):

    cd crates/fengine-py
    maturin build --release --out dist
    pip install --force-reinstall dist/fengine-*.whl

Then run this script:

    python crates/fengine-py/examples/random_rollout.py examples/rl-project
"""

import sys
from pathlib import Path

import numpy as np

import fengine


def main() -> None:
    project = Path(sys.argv[1] if len(sys.argv) > 1 else "examples/rl-project")
    env = fengine.VecEnv(str(project), num_envs=16)
    print(f"VecEnv loaded: num_envs={env.num_envs} obs_dim={env.obs_dim} dt={env.dt:.4f}")

    obs = env.reset()
    assert obs.shape == (env.num_envs, env.obs_dim), obs.shape
    assert obs.dtype == np.float32, obs.dtype

    rng = np.random.default_rng(0)
    action_dim = 3
    episodes = 0
    episode_returns = []
    running_return = np.zeros(env.num_envs, dtype=np.float32)

    for _ in range(400):
        actions = rng.uniform(-1.0, 1.0, size=(env.num_envs, action_dim)).astype(np.float32)
        obs, rewards, dones = env.step(actions)
        assert obs.shape == (env.num_envs, env.obs_dim)
        assert rewards.shape == (env.num_envs,) and rewards.dtype == np.float32
        assert dones.shape == (env.num_envs,) and dones.dtype == np.bool_
        running_return += rewards
        for i in np.flatnonzero(dones):
            episodes += 1
            episode_returns.append(float(running_return[i]))
            running_return[i] = 0.0

    print(f"action_dim={env.action_dim} steps=400 episodes={episodes}")
    if episode_returns:
        print(f"mean episode return: {np.mean(episode_returns):.3f}")
    print("observation sample:", np.round(obs[0, :8], 3))
    print("OK")


if __name__ == "__main__":
    main()
