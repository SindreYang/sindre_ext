"""Build the functional, Python-only manager prerelease, never bundle native code."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ("__init__.py", "manager.py", "compatibility.py", "manifest.json")
METADATA = """[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "sindre-ext"
version = "2.0.0.dev0"
description = "Sindre native extension environment diagnostics and verified release downloads"
requires-python = ">=3.10"
dependencies = ["packaging>=23"]
readme = "README.md"

[project.urls]
Repository = "https://github.com/SindreYang/sindre_ext"

[tool.setuptools]
packages = ["sindre_ext"]

[tool.setuptools.package-data]
sindre_ext = ["manifest.json"]
"""
README = """# sindre-ext manager preview

This development release contains the Python-only extension manager: environment
diagnostics, the historical release manifest, and explicit checksum-verified
downloads. It does not contain any CUDA kernels, does not automatically install
native extensions, and does not guarantee GPU compatibility of historical wheels.

See the repository for the native wheel build and supported environments.
"""

def main():
    out = ROOT / "dist-pypi"
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise RuntimeError("dist-pypi must be empty")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        package = stage / "sindre_ext"
        package.mkdir()
        for name in FILES:
            shutil.copyfile(ROOT / "sindre_ext" / name, package / name)
        (stage / "pyproject.toml").write_text(METADATA, encoding="utf-8")
        (stage / "README.md").write_text(README, encoding="utf-8")
        subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", str(out), str(stage)], check=True)
    wheels = list(out.glob("*.whl"))
    if len(wheels) != 1 or wheels[0].name != "sindre_ext-2.0.0.dev0-py3-none-any.whl":
        raise RuntimeError("Unexpected manager distribution")
    print(wheels[0], flush=True)

if __name__ == "__main__":
    main()
