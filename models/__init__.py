import os
import importlib
import inspect
import torch.nn as nn

_auto_discovered = {}

# Base directory of this package
models_dir = os.path.dirname(__file__)
package_prefix = __name__  # "models"

# Recursively walk through models/ directory
for root, dirs, files in os.walk(models_dir):
    for fname in files:
        if fname.endswith(".py") and not fname.startswith("_"):
            module_path = os.path.join(root, fname)
            rel_path = os.path.relpath(module_path, models_dir)
            module_name = rel_path[:-3].replace(os.path.sep, ".")

            full_module_name = f"{package_prefix}.{module_name}"

            try:
                module = importlib.import_module(full_module_name)
            except Exception as e:
                print(f"[WARN] Skipped importing {full_module_name}: {e}")
                continue

            # Register subclasses of nn.Module
            for name, obj in inspect.getmembers(module, inspect.isclass):
                if issubclass(obj, nn.Module) and obj.__module__ == full_module_name:
                    _auto_discovered[name] = obj

# Allow access via: from models import ModelClass
def __getattr__(name):
    if name in _auto_discovered:
        return _auto_discovered[name]
    raise AttributeError(f"module 'models' has no attribute '{name}'")

__all__ = list(_auto_discovered.keys())
