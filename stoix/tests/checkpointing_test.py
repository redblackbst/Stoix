from typing import Any

import jax.numpy as jnp
from typing_extensions import NamedTuple

from stoix.utils.checkpointing import CHECKPOINTER_VERSION, Checkpointer


class DummyParams(NamedTuple):
    actor_params: dict[str, Any]
    critic_params: dict[str, Any]


class DummyHiddenStates(NamedTuple):
    policy_hidden_state: Any
    critic_hidden_state: Any


class DummyLearnerState(NamedTuple):
    params: DummyParams
    opt_states: dict[str, Any]
    key: Any
    hstates: DummyHiddenStates


def test_checkpoint_round_trip_restores_params_hstates_and_metadata(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    params = DummyParams(
        actor_params={"dense": {"kernel": jnp.arange(6).reshape(2, 3)}},
        critic_params={"dense": {"bias": jnp.array([1.0, 2.0])}},
    )
    hstates = DummyHiddenStates(
        policy_hidden_state=jnp.ones((2, 4)),
        critic_hidden_state=jnp.zeros((2, 4)),
    )
    learner_state = DummyLearnerState(
        params=params,
        opt_states={"count": jnp.array(3)},
        key=jnp.array([0, 1], dtype=jnp.uint32),
        hstates=hstates,
    )

    checkpointer = Checkpointer(
        model_name="test_model",
        checkpoint_uid="test_run",
        rel_dir="checkpoints",
        metadata={"env": {"name": "debug"}},
    )
    assert checkpointer.save(
        timestep=1,
        unreplicated_learner_state=learner_state,
        episode_return=10.0,
    )

    loaded_checkpoint = Checkpointer(
        model_name="test_model",
        checkpoint_uid="test_run",
        rel_dir="checkpoints",
    )
    restored_params, restored_hstates = loaded_checkpoint.restore_params(
        input_params=params,
        restore_hstates=True,
        THiddenState=DummyHiddenStates,
    )

    assert jnp.array_equal(
        restored_params.actor_params["dense"]["kernel"],
        params.actor_params["dense"]["kernel"],
    )
    assert jnp.array_equal(
        restored_params.critic_params["dense"]["bias"],
        params.critic_params["dense"]["bias"],
    )
    assert restored_hstates is not None
    assert jnp.array_equal(
        restored_hstates.policy_hidden_state,
        hstates.policy_hidden_state,
    )
    assert jnp.array_equal(
        restored_hstates.critic_hidden_state,
        hstates.critic_hidden_state,
    )

    cfg = loaded_checkpoint.get_cfg()
    assert cfg.checkpointer_version == CHECKPOINTER_VERSION
    assert cfg.env.name == "debug"
