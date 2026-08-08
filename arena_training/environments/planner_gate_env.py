"""Training environment for a *learned planner-switch gate* (hybrid Phase 2).

Where :class:`~arena_training.environments.base_env.ArenaBaseEnv` publishes a
velocity to ``cmd_vel`` and thereby *is* the controller, this environment does
not drive the robot at all.  Two local planners are already running on the
hybrid substrate and the policy's only action is to pick which of them owns the
robot for the next control interval:

* ``mobile:=hybrid`` (Option B) — DynamicGap in ``controller_server`` publishing
  ``cmd_vel_dgap``, the ``arena_planners`` SICNav bridge publishing
  ``cmd_vel_sicnav``, and ``cmd_vel_mux`` forwarding the selected one to
  ``cmd_vel``.
* ``mobile:=nav2 mobile.local_planner:=hybrid`` (Option A) — both planners as
  named nav2 controller plugins, arbitrated by the behavior tree's
  ``ControllerSelector`` node.

Both variants are driven by exactly one signal: a ``std_msgs/String`` planner id
on the robot-namespaced ``controller_selector`` topic.  That is this
environment's entire actuation surface, so it is a drop-in replacement for the
heuristic ``controller_switch`` node — launch the hybrid stack with
``mobile.switch_source:=external`` so the heuristic node stays down and the
policy owns the topic.

Reward is the ordinary navigation reward function (goal progress, safety,
collision) — those units read the observation dict and are planner-agnostic —
plus an optional per-switch penalty, since a gate that chatters between
planners at the control rate is useless in deployment even if the per-step
rewards look fine.  A minimum dwell time enforces the same at the action level.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from std_msgs.msg import String

from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from arena_training.arena_rosnav_rl.utils.type_alias.observation import InformationDict

from .base_env import ArenaBaseEnv


class PlannerGateEnv(ArenaBaseEnv):
    """Gymnasium env whose action selects the active local planner.

    Args:
        planners: Planner ids in action-index order. Defaults to the ids from
            the ``planner_select`` action space spec.
        selector_topic: Topic (relative to the robot namespace) the hybrid
            substrate listens on. Must match ``controller_switch``'s
            ``selector_topic`` / ``cmd_vel_mux``'s ``selector_topic``.
        switch_penalty: Reward subtracted on every step where the selected
            planner differs from the previous one. Should be negative-valued as
            a magnitude (given positive here, it is subtracted).
        min_dwell_steps: Number of steps a planner must stay selected before a
            different choice is honoured. Requests inside the dwell window are
            clamped to the current planner (and cost no switch penalty).
    """

    def __init__(
        self,
        *args,
        planners: Optional[List[str]] = None,
        selector_topic: str = "controller_selector",
        switch_penalty: float = 0.0,
        min_dwell_steps: int = 0,
        **kwargs,
    ):
        self._planners_override = list(planners) if planners else None
        self._selector_topic = selector_topic
        self._switch_penalty = float(switch_penalty)
        self._min_dwell_steps = int(min_dwell_steps)

        self._selector_pub = None
        self._active_planner: Optional[str] = None
        self._steps_on_planner = 0
        self._switch_count = 0
        self._switched_this_step = False
        self._clamped_this_step = False

        super().__init__(*args, **kwargs)

    # -- planner list ------------------------------------------------------

    @property
    def planners(self) -> List[str]:
        """Planner ids in action-index order."""
        if self._planners_override:
            return self._planners_override
        spec = self._model_space_manager.action_space_manager.spec
        names = getattr(spec, "planners", None)
        if not names:
            raise ValueError(
                "PlannerGateEnv requires a 'planner_select' action space (or an explicit "
                f"`planners` list); got action space type '{getattr(spec, 'type', spec)}'."
            )
        return list(names)

    @property
    def active_planner(self) -> Optional[str]:
        return self._active_planner

    # -- ROS wiring --------------------------------------------------------

    def _setup_ros_services(self):
        super()._setup_ros_services()

        # Latched, mirroring the heuristic controller_switch node so a
        # late-joining ControllerSelector / cmd_vel_mux still gets the choice.
        selector_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )
        topic = self.robot_ns(self._selector_topic).to_string()
        self._selector_pub = self.node.create_publisher(String, topic, selector_qos)
        self.node.get_logger().info(
            f"Planner-gate selector publisher at: {topic} (planners={self.planners})"
        )

        # Publish the default planner up front so the substrate is never
        # unarbitrated between bringup and the first policy inference.
        self._select_planner(self.planners[0], force=True)

    def _select_planner(self, name: str, force: bool = False) -> None:
        if self._selector_pub is None:
            return
        self._selector_pub.publish(String(data=name))
        if force:
            self._active_planner = name
            self._steps_on_planner = 0

    # -- action ------------------------------------------------------------

    def _apply_action(self, decoded_action: np.ndarray) -> None:
        """Publish the selected planner id. Never touches ``cmd_vel`` — the
        selected planner owns it."""
        if self._selector_pub is None:
            return
        planners = self.planners
        idx = int(np.asarray(decoded_action).reshape(-1)[0])
        requested = planners[idx]

        self._clamped_this_step = False
        self._switched_this_step = False

        if (
            self._active_planner is not None
            and requested != self._active_planner
            and self._steps_on_planner < self._min_dwell_steps
        ):
            # Inside the dwell window: hold the current planner.
            self._clamped_this_step = True
            requested = self._active_planner

        if requested != self._active_planner:
            self._switched_this_step = True
            self._switch_count += 1
            self.node.get_logger().debug(
                f"[{self.env_ns.to_string()}] gate switch "
                f"{self._active_planner} -> {requested} (step {self._steps_curr_episode})"
            )
            self._active_planner = requested
            self._steps_on_planner = 0
        else:
            self._steps_on_planner += 1

        # Republish every step: the topic is latched but a cheap heartbeat keeps
        # a restarted mux/BT in sync without waiting for the next switch.
        self._selector_pub.publish(String(data=self._active_planner))

    def _halt(self) -> None:
        """No-op: the running planners own ``cmd_vel``; the gate must not fight
        them with a competing zero-velocity publisher. The episode reset itself
        stops the robot (task_generator respawns it)."""
        return

    # -- reward / info -----------------------------------------------------

    def _post_step(self, reward: float, info: InformationDict) -> float:
        if self._switched_this_step and self._switch_penalty:
            reward -= self._switch_penalty
        info["active_planner"] = self._active_planner
        info["planner_switched"] = bool(self._switched_this_step)
        if info.get("done_reason") is not None:
            info["planner_switches"] = self._switch_count
        return reward

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        # Start every episode on the default planner so episodes are comparable
        # and the substrate never inherits the previous episode's selection.
        self._select_planner(self.planners[0], force=True)
        self._switch_count = 0
        self._switched_this_step = False
        self._clamped_this_step = False
        return obs, info

    def close(self):
        if self._selector_pub is not None:
            self.node.destroy_publisher(self._selector_pub)
            self._selector_pub = None
        super().close()
