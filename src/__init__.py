import pkgutil
import importlib

# recursively import all modules in the package hierarchy
for _, module_name, _ in pkgutil.walk_packages(__path__, prefix=f"{__name__}."):
    importlib.import_module(module_name)

###

import pathlib

ROOT_DIR = pathlib.Path(__file__).parent
PROGRAMS_DIR = ROOT_DIR / "programs"
