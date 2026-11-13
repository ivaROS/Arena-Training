from collections.abc import Callable
from typing import Optional

from .arena_trainer import ArenaTrainer
from .dreamerv3_trainer import DreamerV3Trainer
from .sb3_trainer import StableBaselines3Trainer
from rosnav_rl.utils.type_aliases import SupportedRLFrameworks

_REGISTRY: dict[SupportedRLFrameworks, type[ArenaTrainer]] = {
    SupportedRLFrameworks.STABLE_BASELINES3: StableBaselines3Trainer,
    SupportedRLFrameworks.DREAMER_V3: DreamerV3Trainer,
}


def get_trainer(
    config,
    namespace_fn: Optional[Callable[[int], str]] = None,
) -> ArenaTrainer:
    """Instantiate the correct trainer for the framework named in *config*."""
    framework = SupportedRLFrameworks(config.agent_config.framework.name)
    cls = _REGISTRY.get(framework)
    if cls is None:
        raise ValueError(
            f"Unsupported framework: {framework!r}. "
            f"Supported: {[f.value for f in _REGISTRY]}"
        )
    # Pass `resume` explicitly: StableBaselines3Trainer has no __init__ of its own, so
    # without it ArenaTrainer's default resume=False applied, checkpoint_path was None,
    # and every "resume: true" run silently started from a freshly initialised model.
    # (DreamerV3Trainer forwards config.resume itself and takes no resume kwarg.)
    kwargs = {} if namespace_fn is None else {"namespace_fn": namespace_fn}
    if cls is not DreamerV3Trainer:
        kwargs["resume"] = bool(getattr(config, "resume", False))
    return cls(config, **kwargs)