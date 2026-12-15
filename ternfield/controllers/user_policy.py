"""Run a submitted policy: a Python file that defines `make_policy(task)`.

The returned object has `act(observation) -> 7 numbers` and may have
`reset(observation)`, which is called once at the start of every episode.
"""

import importlib.util
from pathlib import Path

import numpy as np

from ternfield.env import TabletopEnv, checked_action


def load_policy(path: str, task: str):
    """Import the file and build its policy. Any failure here is a configuration error."""
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    if spec is None:
        raise ValueError(f"{path} is not a Python file")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "make_policy"):
        raise ValueError(f"{path} does not define make_policy(task)")
    policy = module.make_policy(task)
    if not callable(getattr(policy, "act", None)):
        raise ValueError(f"make_policy in {path} returned an object without an act(observation) method")
    return policy


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def run_policy(env: TabletopEnv, obs: dict, policy) -> list[np.ndarray]:
    """Step the episode with the policy's actions. An exception or an unusable action
    ends the episode as a `policy_error` failure; the actions applied so far are returned."""
    actions = []
    try:
        if hasattr(policy, "reset"):
            policy.reset(obs)
    except Exception as error:
        env.abort(_describe(error))
    while not env.done:
        try:
            action = checked_action(policy.act(obs))
        except Exception as error:
            env.abort(_describe(error))
            break
        obs, _, _ = env.step(action)
        actions.append(action)
    return actions
