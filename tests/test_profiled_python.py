import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "profiled_python.py"


def load_profiled_python():
    spec = importlib.util.spec_from_file_location("profiled_python_for_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_target_arguments_are_forwarded_in_same_process_and_argv_is_restored(tmp_path):
    module = load_profiled_python()
    target = tmp_path / "target.py"
    target.write_text("# fixture\n", encoding="utf-8")
    original_argv = sys.argv
    observed = {}

    def runner(path, *, run_name):
        observed["path"] = path
        observed["run_name"] = run_name
        observed["argv"] = list(sys.argv)
        observed["pid"] = os.getpid()
        return "sentinel"

    result = module.execute_target_in_current_process(
        target,
        ["--config", "demo.yaml"],
        runner=runner,
    )
    assert result == "sentinel"
    assert observed == {
        "path": str(target),
        "run_name": "__main__",
        "argv": [str(target), "--config", "demo.yaml"],
        "pid": os.getpid(),
    }
    assert sys.argv is original_argv


def test_argv_is_restored_when_target_raises(tmp_path):
    module = load_profiled_python()
    target = tmp_path / "target.py"
    target.write_text("# fixture\n", encoding="utf-8")
    original_argv = sys.argv

    def runner(path, *, run_name):
        raise SystemExit(7)

    with pytest.raises(SystemExit) as captured:
        module.execute_target_in_current_process(target, [], runner=runner)
    assert captured.value.code == 7
    assert sys.argv is original_argv


def test_real_runpy_target_observes_same_pid_and_arguments(tmp_path):
    module = load_profiled_python()
    target = tmp_path / "target.py"
    target.write_text(
        "import os, sys\nobserved_pid = os.getpid()\nobserved_argv = list(sys.argv)\n",
        encoding="utf-8",
    )
    result = module.execute_target_in_current_process(target, ["one", "two"])
    assert result["observed_pid"] == os.getpid()
    assert result["observed_argv"] == [str(target), "one", "two"]


def test_main_requires_profile_output_before_importing_torch(tmp_path, monkeypatch):
    module = load_profiled_python()
    target = tmp_path / "target.py"
    target.write_text("# fixture\n", encoding="utf-8")
    monkeypatch.delenv(module.PROFILE_OUTPUT_ENV, raising=False)

    def fail_import(name):
        raise AssertionError(f"unexpected import: {name}")

    monkeypatch.setattr(module.importlib, "import_module", fail_import)
    with pytest.raises(RuntimeError, match=module.PROFILE_OUTPUT_ENV):
        module.main([str(target)])


def test_main_rejects_relative_profile_output(tmp_path, monkeypatch):
    module = load_profiled_python()
    target = tmp_path / "target.py"
    target.write_text("# fixture\n", encoding="utf-8")
    monkeypatch.setenv(module.PROFILE_OUTPUT_ENV, "relative/profile.json")
    with pytest.raises(ValueError, match="absolute path"):
        module.main([str(target)])


def test_main_profiles_real_target_in_current_process(tmp_path, monkeypatch):
    module = load_profiled_python()
    target = tmp_path / "target.py"
    target.write_text(
        "import os, sys\nobserved_pid = os.getpid()\nobserved_argv = list(sys.argv)\n",
        encoding="utf-8",
    )
    output = tmp_path / "profile.json"
    monkeypatch.setenv(module.PROFILE_OUTPUT_ENV, str(output))
    fake_cuda = object()
    fake_torch = SimpleNamespace(
        __version__="2.8.0",
        version=SimpleNamespace(cuda="12.8"),
        cuda=fake_cuda,
    )
    observed = {}

    def import_module(name):
        assert name == "torch"
        return fake_torch

    def fake_profile(target_call, **kwargs):
        observed.update(kwargs)
        observed["target_result"] = target_call()

    monkeypatch.setattr(module.importlib, "import_module", import_module)
    monkeypatch.setattr(module, "profile_cuda_call", fake_profile)

    assert module.main([str(target), "--sample", "one"]) == 0
    assert observed["cuda"] is fake_cuda
    assert observed["output_path"] == output
    assert observed["device_index"] == 0
    assert observed["metadata"] == {
        "profiler": "scripts/profiled_python.py",
        "target_script": str(target),
        "target_arguments": ["--sample", "one"],
        "working_directory": str(Path.cwd().resolve()),
        "torch_version": "2.8.0",
        "torch_cuda_runtime_version": "12.8",
    }
    assert observed["target_result"]["observed_pid"] == os.getpid()
    assert observed["target_result"]["observed_argv"] == [
        str(target),
        "--sample",
        "one",
    ]
