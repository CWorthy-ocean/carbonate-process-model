"""The particles model stays host-agnostic: nothing under particles/ imports the rest of the package.

That keeps its interface (particles.column) portable: a host other than this
package's box model, such as MARBL in ROMS, can drive it the same way.
"""

import ast
from pathlib import Path

import carbonate_process_model.particles as particles

PACKAGE = Path(particles.__file__).parent


def outside_imports(path):
    """Imports in `path` that reach outside the particles subpackage."""
    bad = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            if node.level >= 2 or (node.level == 0 and (node.module or "").startswith("carbonate_process_model")
                                   and not node.module.startswith("carbonate_process_model.particles")):
                bad.append(f"line {node.lineno}: from {'.' * node.level}{node.module or ''} import ...")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("carbonate_process_model") and not alias.name.startswith(
                        "carbonate_process_model.particles"):
                    bad.append(f"line {node.lineno}: import {alias.name}")
    return bad


def test_particles_model_imports_nothing_from_the_rest_of_the_package():
    modules = sorted(PACKAGE.rglob("*.py"))
    assert modules
    found = {str(p.relative_to(PACKAGE)): outside_imports(p) for p in modules}
    assert not {k: v for k, v in found.items() if v}, found
