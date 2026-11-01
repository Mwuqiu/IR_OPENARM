"""Select simulation interactions without changing the physical bridge."""
import json
from pathlib import Path
from .vr_core import DualArmVR


def create_sim(config_path, **kwargs):
    config = json.loads(Path(config_path).read_text())
    config.update(kwargs.get('config_overrides') or {})
    if config.get('interaction_mode') == 'continuous':
        from continuous_control import ContinuousDualArmVR
        return ContinuousDualArmVR(config_path, **kwargs)
    if config.get('interaction_mode') == 'preview_execute':
        from preview_control import PreviewDualArmVR
        return PreviewDualArmVR(config_path, **kwargs)
    return DualArmVR(config_path, **kwargs)
