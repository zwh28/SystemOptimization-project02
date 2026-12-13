"""Set up the pinned Linux environments without changing system Python."""
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import subprocess
import sys
import sysconfig


def pins(path):
    return dict(line.split("==") for line in Path(path).read_text().splitlines()
                if line and not line.startswith("#"))


def missing(packages):
    for name, target in packages.items():
        try:
            if version(name) == target:
                continue
        except PackageNotFoundError:
            pass
        yield f"{name}=={target}"


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", *args], check=True)


def main(kernel):
    if sys.prefix == sys.base_prefix or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use a project Python 3.12 venv")
    if kernel:
        site = Path(sysconfig.get_paths()["purelib"])
        base = Path(".venv/lib/python3.12/site-packages").resolve()
        if str(base) not in sys.path:
            (site / "qwen_base.pth").write_text(str(base) + "\n")
            # Restart so that Python processes the new .pth before imports.
            subprocess.run([sys.executable, "-m", "scripts.bootstrap", "kernels"], check=True)
            return
    packages = pins("environment.kernels.lock.txt" if kernel else "environment.base.lock.txt")
    todo = list(missing(packages))
    for req in todo.copy():
        if req.startswith("torch=="):
            if kernel:
                raise SystemExit("Missing pinned base torch")
            pip("install", "--no-deps", "--index-url", "https://download.pytorch.org/whl/cu128", req)
            todo.remove(req)
    if todo:
        pip("install", "--no-deps", *todo)
    pip("check")
    mismatch = list(missing(packages))
    if mismatch:
        raise SystemExit(f"Unresolved pins: {mismatch}")
    if kernel:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        print("FLA ready:", chunk_gated_delta_rule.__module__, fused_recurrent_gated_delta_rule.__module__)
    else:
        from importlib.util import find_spec
        if find_spec("fla") or find_spec("causal_conv1d"):
            raise SystemExit("Unexpected extra kernels in base venv. Use a clean clone.")


if __name__ == "__main__":
    main(sys.argv[1] == "kernels")
