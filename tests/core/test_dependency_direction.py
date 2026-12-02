from __future__ import annotations

import ast
from importlib.util import resolve_name
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "aiogym"
FORBIDDEN = {"scenarios", "controllers", "workflows", "rl", "_catalog"}


def test_runtime_dependency_direction():
    violations = []
    for layer in ("core", "scenarios"):
        for path in (ROOT / layer).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            package = ".".join(path.parent.relative_to(ROOT.parent).parts)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    module = resolve_name("." * node.level + (node.module or ""), package)
                    imports = [f"{module}.{alias.name}" for alias in node.names]
                elif isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                else:
                    continue
                for module in imports:
                    if (module.split(".")[0] == "experiments"
                            or (layer == "core" and module.startswith("aiogym.")
                                and module.split(".")[1] in FORBIDDEN)):
                        violations.append((str(path.relative_to(ROOT)), module))
    assert violations == []


def test_builtin_catalog_does_not_load_experimental_scenarios_or_rl():
    code = (
        "import sys, aiogym; aiogym.list_scenarios(); "
        "blocked=('torch','stable_baselines3','experiments.cascade.scenario'); "
        "loaded=[name for name in blocked if name in sys.modules]; "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
