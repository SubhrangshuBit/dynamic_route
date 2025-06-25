from .zero import Zero
from .adapt import Adapt
from .zs import ZeroShot
from .base import BaseTTAModule

__all__ = ["ZeroShot", "Zero", "Adapt"]

# Path: ttas/tpt.py
def get_tta_module(*args, **kwargs) -> BaseTTAModule:
    name = args[0]
    if name == "ZeroShot":
        return ZeroShot(*args, **kwargs)
    elif name == "Zero":
        return Zero(*args, **kwargs)
    elif name == "Adapt":
        return Adapt(*args, **kwargs)
    else:
        raise NotImplementedError(f"{name} not implemented.")