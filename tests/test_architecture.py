"""Architecture checks: package layering, cycles, and legacy imports."""

import ast
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "vmaf_enhanced"

ALLOWED = {
    "utils": set(),
    "ffmpeg": {"models", "utils"},
    "metrics": {"models", "utils", "ffmpeg"},
    "encoding": {"models", "utils", "ffmpeg", "metrics"},
    "source": {"models", "utils", "ffmpeg"},
    "optimizer": {
        "models", "utils", "ffmpeg", "metrics", "encoding", "source",
    },
    "ladder": {
        "models", "utils", "ffmpeg", "metrics", "encoding", "source",
    },
    "reporting": {"models", "utils", "ffmpeg", "metrics"},
    "cli": {
        "models", "utils", "ffmpeg", "metrics", "encoding", "source",
        "optimizer", "ladder", "reporting",
    },
}


def _module_name(path: pathlib.Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _group(module: str):
    parts = module.split(".")
    if len(parts) < 2 or parts[0] != "vmaf_enhanced":
        return None
    if parts[1] in ("__main__",):
        return None
    return parts[1]


def _collect_imports():
    modules = {}
    graph = {name: set() for name in (_module_name(p) for p in PKG.rglob("*.py"))}
    for path in PKG.rglob("*.py"):
        mod = _module_name(path)
        modules[mod] = path
    for path in PKG.rglob("*.py"):
        mod = _module_name(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("vmaf_enhanced"):
                        target = alias.name if alias.name in modules else ".".join(
                            alias.name.split(".")[:3]
                        )
                        if target in modules:
                            graph[mod].add(target)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = mod.split(".")
                    pkg_parts = parts if path.name == "__init__.py" else parts[:-1]
                    if node.level > 1:
                        pkg_parts = pkg_parts[: -(node.level - 1)]
                    base = ".".join(
                        pkg_parts + ([node.module] if node.module else [])
                    )
                elif node.module and node.module.startswith("vmaf_enhanced"):
                    base = node.module
                else:
                    continue
                targets = set()
                for alias in node.names:
                    candidate = f"{base}.{alias.name}"
                    if candidate in modules:
                        targets.add(candidate)
                if base in modules:
                    targets.add(base)
                if not targets and base in modules:
                    targets.add(base)
                graph[mod].update(targets)
    return modules, graph


class ArchitectureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules, cls.graph = _collect_imports()

    def test_no_import_cycles(self):
        visiting = set()
        visited = set()

        def visit(node):
            if node in visiting:
                self.fail(f"import cycle detected at {node}")
            if node in visited:
                return
            visiting.add(node)
            for dep in self.graph.get(node, ()):
                visit(dep)
            visiting.remove(node)
            visited.add(node)

        for mod in self.graph:
            visit(mod)

    def test_package_layering(self):
        violations = []
        for mod, deps in self.graph.items():
            src_group = _group(mod)
            if src_group is None:
                continue
            for dep in deps:
                dep_group = _group(dep)
                if dep_group is None or dep_group == src_group:
                    continue
                allowed = ALLOWED.get(src_group, set()) | {src_group}
                if dep_group not in allowed:
                    violations.append(f"{mod} -> {dep}")
        self.assertEqual([], violations)

    def test_no_legacy_module_imports(self):
        tree_imports = []
        for path in PKG.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for legacy in ("video_quality_pipeline", "ladder_generator"):
                if f"import {legacy}" in text or f"from {legacy}" in text:
                    tree_imports.append((str(path), legacy))
        self.assertEqual([], tree_imports)

    def test_no_cross_package_private_imports(self):
        violations = []
        for path in PKG.rglob("*.py"):
            mod = _module_name(path)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not node.level:
                    continue
                parts = mod.split(".")
                pkg_parts = parts if path.name == "__init__.py" else parts[:-1]
                if node.level > 1:
                    pkg_parts = pkg_parts[: -(node.level - 1)]
                base = ".".join(pkg_parts + ([node.module] if node.module else []))
                if _group(base) == _group(mod):
                    continue
                for alias in node.names:
                    if alias.name.startswith("_") and not alias.name.startswith("__"):
                        violations.append(f"{mod} -> {base}.{alias.name}")
        self.assertEqual([], violations)


if __name__ == "__main__":
    unittest.main()
