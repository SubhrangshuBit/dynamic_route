from .base import BaseTTAModule
from .zs import ZeroShot
from .zero import Zero
from .adapt import Adapt
from .adapt_vision import VisionAdapt

__all__ = ["ZeroShot", "Zero", "Adapt", "AdaptV"]

# Path: ttas/tpt.py
def get_tta_module(*args, **kwargs) -> BaseTTAModule:
    name = args[0]
    if name == "ZeroShot":
        return ZeroShot(*args, **kwargs)
    elif name == "Zero":
        return Zero(*args, **kwargs)
    elif name == "Adapt":
        return Adapt(*args, **kwargs)
    elif name == "AdaptV":
        return VisionAdapt(*args, **kwargs)
    else:
        raise NotImplementedError(f"{name} not implemented.")