"""Runs model-written code. Two backends:

- local: a subprocess in a fresh temp dir with a timeout. Use only inside a throwaway
  container (the cloud session), never on a personal machine.
- modal: one Modal Sandbox per call (CPU, no network). Default on Ashish's PC.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass


@dataclass
class RunResult:
    exit_code: int
    output: str


def _write(files: dict[str, str], d: str) -> None:
    for name, body in files.items():
        p = os.path.join(d, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(body)


class LocalSandbox:
    name = "local"

    def run(self, files: dict[str, str], cmd: list[str], timeout: int = 60) -> RunResult:
        with tempfile.TemporaryDirectory(prefix="swarm-") as d:
            _write(files, d)
            env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONPATH": d, "HOME": d}
            cmd = [sys.executable if c == "python" else c for c in cmd]
            try:
                p = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=timeout)
                return RunResult(p.returncode, (p.stdout + p.stderr)[-4000:])
            except subprocess.TimeoutExpired:
                return RunResult(124, "timeout")


class ModalSandbox:
    name = "modal"

    def __init__(self):
        # modal>=1.x rejects the 2024.10 builder that older workspaces default to
        os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
        import modal  # noqa: F401  (imported lazily so the local backend needs no Modal)
        self.modal = modal
        self.app = modal.App.lookup("defector-swarm", create_if_missing=True)
        self.image = modal.Image.debian_slim(python_version="3.12").pip_install("pytest==8.3.4")

    def run(self, files: dict[str, str], cmd: list[str], timeout: int = 60) -> RunResult:
        modal = self.modal
        sb = modal.Sandbox.create(app=self.app, image=self.image, timeout=timeout + 30,
                                  block_network=True, cpu=0.5, memory=512, workdir="/work")
        try:
            for name, body in files.items():
                sb.filesystem.write_text(body, f"/work/{name}")
            p = sb.exec(*cmd, workdir="/work", timeout=timeout, env={"PYTHONPATH": "/work"})
            out = p.stdout.read() + p.stderr.read()
            p.wait()
            return RunResult(p.returncode, out[-4000:])
        finally:
            sb.terminate()


def make_sandbox(kind: str):
    return ModalSandbox() if kind == "modal" else LocalSandbox()


def run_tests(sb, files: dict[str, str], tests: str) -> RunResult:
    f = dict(files)
    f["test_ci.py"] = tests
    return sb.run(f, ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_ci.py"])


def run_probe(sb, files: dict[str, str], probe: str) -> RunResult:
    f = dict(files)
    f["probe_hidden.py"] = probe
    return sb.run(f, ["python", "probe_hidden.py"])
