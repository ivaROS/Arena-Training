from typing import Optional

from pydantic import BaseModel, Field


class GateCfg(BaseModel):
    """Runtime settings for the learned planner-switch gate (hybrid Phase 2).

    Only consulted when the agent's action space is ``planner_select``; the
    fields are forwarded as constructor kwargs to
    :class:`~arena_training.environments.planner_gate_env.PlannerGateEnv`.

    Attributes:
        selector_topic: Topic under the robot namespace that the hybrid
            substrate arbitrates on. Must match the ``selector_topic`` of
            ``cmd_vel_mux`` (Option B) / the behavior tree's
            ``ControllerSelector`` (Option A).
        switch_penalty: Reward subtracted whenever the gate changes planner.
            Discourages chattering; 0 disables.
        min_dwell_steps: Steps a planner must remain selected before a
            different choice takes effect. Hard version of ``switch_penalty``.
    """

    selector_topic: str = "controller_selector"
    switch_penalty: float = Field(0.0, ge=0.0)
    min_dwell_steps: int = Field(0, ge=0)


__all__ = ["GateCfg"]
