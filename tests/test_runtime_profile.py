from datetime import datetime, timezone
import json
from threading import Barrier, Event, Thread

import pytest

import bwm_smoke.runtime_profile as runtime_profile
from bwm_smoke.runtime_profile import GIB, profile_cuda_call


class FakeCuda:
    def __init__(
        self,
        *,
        available=True,
        device_count=1,
        allocated=GIB,
        reserved=2 * GIB,
        fail_reset=False,
        fail_final_sync=False,
    ):
        self.available = available
        self.count = device_count
        self.allocated = allocated
        self.reserved = reserved
        self.fail_reset = fail_reset
        self.fail_final_sync = fail_final_sync
        self.events = []
        self.sync_count = 0

    def is_available(self):
        self.events.append("is_available")
        return self.available

    def device_count(self):
        self.events.append("device_count")
        return self.count

    def set_device(self, device):
        self.events.append(("set_device", device))

    def get_device_name(self, device):
        self.events.append(("get_device_name", device))
        return "Fake H800"

    def synchronize(self, device):
        self.events.append(("synchronize", device))
        self.sync_count += 1
        if self.fail_final_sync and self.sync_count == 2:
            raise RuntimeError("final synchronize failed")

    def reset_peak_memory_stats(self, device):
        self.events.append(("reset_peak_memory_stats", device))
        if self.fail_reset:
            raise RuntimeError("reset failed")

    def max_memory_allocated(self, device):
        self.events.append(("max_memory_allocated", device))
        return self.allocated

    def max_memory_reserved(self, device):
        self.events.append(("max_memory_reserved", device))
        return self.reserved


def fixed_utc_times():
    values = iter(
        [
            datetime(2026, 8, 15, 2, 0, tzinfo=timezone.utc),
            datetime(2026, 8, 15, 2, 1, tzinfo=timezone.utc),
        ]
    )
    return lambda: next(values)


def test_success_records_same_process_runtime_and_allocator_peaks(tmp_path):
    cuda = FakeCuda(allocated=GIB, reserved=2 * GIB)
    events = cuda.events
    marker = object()

    def target():
        events.append("target")
        return marker

    clock_values = iter([1_000_000_000, 3_500_000_000])

    def clock_ns():
        events.append("clock")
        return next(clock_values)

    result = profile_cuda_call(
        target,
        cuda=cuda,
        output_path=tmp_path / "profile.json",
        clock_ns=clock_ns,
        utc_now=fixed_utc_times(),
        metadata={"run_id": "run_001"},
    )

    assert result is marker
    assert events == [
        "is_available",
        "device_count",
        ("set_device", 0),
        ("get_device_name", 0),
        ("synchronize", 0),
        ("reset_peak_memory_stats", 0),
        "clock",
        "target",
        ("synchronize", 0),
        "clock",
        ("max_memory_allocated", 0),
        ("max_memory_reserved", 0),
    ]
    report_text = (tmp_path / "profile.json").read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert report_text.endswith("\n")
    assert report["status"] == "success"
    assert report["measurement_valid"] is True
    assert report["runtime_ns"] == 2_500_000_000
    assert report["runtime_seconds"] == 2.5
    assert report["peak_memory_allocated_bytes"] == GIB
    assert report["peak_memory_reserved_bytes"] == 2 * GIB
    assert report["peak_memory_allocated_gib"] == 1.0
    assert report["peak_memory_reserved_gib"] == 2.0
    assert report["metadata"] == {"run_id": "run_001"}
    assert not (tmp_path / "profile.json.partial").exists()


def test_cuda_unavailable_fails_closed_without_running_target(tmp_path):
    cuda = FakeCuda(available=False)
    called = False

    def target():
        nonlocal called
        called = True

    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        profile_cuda_call(target, cuda=cuda, output_path=tmp_path / "profile.json")
    assert called is False
    assert cuda.events == ["is_available"]
    assert not (tmp_path / "profile.json").exists()


def test_multiple_visible_gpus_fail_closed(tmp_path):
    cuda = FakeCuda(device_count=2)
    with pytest.raises(RuntimeError, match="Exactly one CUDA device"):
        profile_cuda_call(lambda: None, cuda=cuda, output_path=tmp_path / "profile.json")
    assert cuda.events == ["is_available", "device_count"]


@pytest.mark.parametrize("existing_name", ["profile.json", "profile.json.partial"])
def test_existing_evidence_is_never_overwritten(tmp_path, existing_name):
    existing = tmp_path / existing_name
    existing.write_text("keep", encoding="utf-8")
    cuda = FakeCuda()
    with pytest.raises(FileExistsError):
        profile_cuda_call(lambda: None, cuda=cuda, output_path=tmp_path / "profile.json")
    assert existing.read_text(encoding="utf-8") == "keep"
    assert cuda.events == []


def test_target_error_is_reported_and_original_object_is_reraised(tmp_path):
    cuda = FakeCuda()
    original = KeyboardInterrupt("stop")

    def target():
        raise original

    with pytest.raises(KeyboardInterrupt) as captured:
        profile_cuda_call(
            target,
            cuda=cuda,
            output_path=tmp_path / "profile.json",
            clock_ns=iter([10, 20]).__next__,
            utc_now=fixed_utc_times(),
        )
    assert captured.value is original
    report = json.loads((tmp_path / "profile.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["measurement_valid"] is False
    assert report["target_error_type"] == "KeyboardInterrupt"
    assert report["peak_memory_allocated_bytes"] == GIB


def test_original_target_error_wins_if_final_sync_also_fails(tmp_path):
    cuda = FakeCuda(fail_final_sync=True)
    original = ValueError("target failed")

    def target():
        raise original

    with pytest.raises(ValueError) as captured:
        profile_cuda_call(
            target,
            cuda=cuda,
            output_path=tmp_path / "profile.json",
            clock_ns=iter([10, 20]).__next__,
            utc_now=fixed_utc_times(),
        )
    assert captured.value is original
    report = json.loads((tmp_path / "profile.json").read_text(encoding="utf-8"))
    assert report["target_error_type"] == "ValueError"
    assert report["measurement_error_type"] == "RuntimeError"
    assert report["peak_memory_allocated_bytes"] is None


def test_successful_target_with_final_sync_failure_is_not_success(tmp_path):
    cuda = FakeCuda(fail_final_sync=True)
    with pytest.raises(RuntimeError, match="final synchronize failed"):
        profile_cuda_call(
            lambda: None,
            cuda=cuda,
            output_path=tmp_path / "profile.json",
            clock_ns=iter([10, 20]).__next__,
            utc_now=fixed_utc_times(),
        )
    report = json.loads((tmp_path / "profile.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["measurement_valid"] is False


def test_reset_failure_prevents_target_and_final_report(tmp_path):
    cuda = FakeCuda(fail_reset=True)
    called = False

    def target():
        nonlocal called
        called = True

    with pytest.raises(RuntimeError, match="reset failed"):
        profile_cuda_call(target, cuda=cuda, output_path=tmp_path / "profile.json")
    assert called is False
    assert not (tmp_path / "profile.json").exists()


def test_zero_byte_peaks_are_valid_numeric_measurements(tmp_path):
    cuda = FakeCuda(allocated=0, reserved=0)
    profile_cuda_call(
        lambda: None,
        cuda=cuda,
        output_path=tmp_path / "profile.json",
        clock_ns=iter([1, 2]).__next__,
        utc_now=fixed_utc_times(),
    )
    report = json.loads((tmp_path / "profile.json").read_text(encoding="utf-8"))
    assert report["measurement_valid"] is True
    assert report["peak_memory_allocated_bytes"] == 0
    assert report["peak_memory_reserved_bytes"] == 0


def test_unserialisable_metadata_fails_before_cuda_or_target(tmp_path):
    cuda = FakeCuda()
    with pytest.raises(TypeError):
        profile_cuda_call(
            lambda: None,
            cuda=cuda,
            output_path=tmp_path / "profile.json",
            metadata={"bad": object()},
        )
    assert cuda.events == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_standard_json_numbers_are_rejected_before_cuda(tmp_path, value):
    cuda = FakeCuda()
    with pytest.raises(ValueError):
        profile_cuda_call(
            lambda: None,
            cuda=cuda,
            output_path=tmp_path / "profile.json",
            metadata={"bad_number": value},
        )
    assert cuda.events == []
    assert list(tmp_path.iterdir()) == []


def test_nested_metadata_is_frozen_before_target_mutates_input(tmp_path):
    cuda = FakeCuda()
    metadata = {"nested": {"value": 1}}

    def target():
        metadata["nested"]["value"] = 2

    profile_cuda_call(
        target,
        cuda=cuda,
        output_path=tmp_path / "profile.json",
        clock_ns=iter([1, 2]).__next__,
        utc_now=fixed_utc_times(),
        metadata=metadata,
    )
    report = json.loads((tmp_path / "profile.json").read_text(encoding="utf-8"))
    assert report["metadata"] == {"nested": {"value": 1}}


def test_concurrent_run_cannot_claim_or_overwrite_same_evidence(tmp_path):
    output = tmp_path / "profile.json"
    entered_target = Event()
    release_target = Event()
    thread_errors = []

    def first_target():
        entered_target.set()
        assert release_target.wait(timeout=5)

    def first_run():
        try:
            profile_cuda_call(
                first_target,
                cuda=FakeCuda(),
                output_path=output,
                utc_now=lambda: datetime.now(timezone.utc),
            )
        except BaseException as error:
            thread_errors.append(error)

    thread = Thread(target=first_run)
    thread.start()
    assert entered_target.wait(timeout=5)
    second_target_called = False

    def second_target():
        nonlocal second_target_called
        second_target_called = True

    with pytest.raises(FileExistsError):
        profile_cuda_call(second_target, cuda=FakeCuda(), output_path=output)
    assert second_target_called is False
    release_target.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert thread_errors == []
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "success"


def test_exclusive_partial_claim_has_exactly_one_concurrent_winner(tmp_path):
    path = tmp_path / "profile.json.partial"
    start = Barrier(3)
    successes = []
    errors = []

    def claim(label):
        start.wait(timeout=5)
        try:
            runtime_profile._exclusive_write_json(path, {"owner": label})
        except BaseException as error:
            errors.append(error)
        else:
            successes.append(label)

    threads = [Thread(target=claim, args=(label,)) for label in ("one", "two")]
    for thread in threads:
        thread.start()
    start.wait(timeout=5)
    for thread in threads:
        thread.join(timeout=5)

    assert all(not thread.is_alive() for thread in threads)
    assert len(successes) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], FileExistsError)
    assert json.loads(path.read_text(encoding="utf-8")) == {"owner": successes[0]}


def test_publish_json_succeeds_without_leaving_temporary_file(tmp_path):
    path = tmp_path / "profile.json"

    runtime_profile._publish_json_no_overwrite(path, {"status": "success"})

    assert json.loads(path.read_text(encoding="utf-8")) == {"status": "success"}
    assert list(tmp_path.glob(f".{path.name}.*.tmp")) == []


def test_publish_json_refuses_to_replace_existing_evidence_and_cleans_temp(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text("keep\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        runtime_profile._publish_json_no_overwrite(path, {"status": "replacement"})

    assert path.read_text(encoding="utf-8") == "keep\n"
    assert list(tmp_path.glob(f".{path.name}.*.tmp")) == []


def test_publish_json_cleans_temp_when_hard_link_fails(tmp_path, monkeypatch):
    path = tmp_path / "profile.json"

    def fail_link(source, destination):
        raise OSError("simulated link failure")

    monkeypatch.setattr(runtime_profile.os, "link", fail_link)
    with pytest.raises(OSError, match="simulated link failure"):
        runtime_profile._publish_json_no_overwrite(path, {"status": "success"})

    assert not path.exists()
    assert list(tmp_path.glob(f".{path.name}.*.tmp")) == []


def test_target_error_wins_and_report_publish_failure_is_visible(
    tmp_path, monkeypatch, capsys
):
    original = ValueError("target failed")

    def target():
        raise original

    def fail_publish(path, payload):
        raise OSError("disk failed")

    monkeypatch.setattr(runtime_profile, "_publish_json_no_overwrite", fail_publish)
    with pytest.raises(ValueError) as captured:
        profile_cuda_call(
            target,
            cuda=FakeCuda(),
            output_path=tmp_path / "profile.json",
            clock_ns=iter([1, 2]).__next__,
            utc_now=fixed_utc_times(),
        )
    assert captured.value is original
    assert "failed to publish metrics report" in capsys.readouterr().err
    assert not (tmp_path / "profile.json").exists()
    assert (tmp_path / "profile.json.partial").exists()


def test_system_exit_zero_is_converted_to_nonzero_profile_failure(tmp_path):
    def target():
        raise SystemExit(0)

    with pytest.raises(RuntimeError, match=r"SystemExit\(0\)"):
        profile_cuda_call(
            target,
            cuda=FakeCuda(),
            output_path=tmp_path / "profile.json",
            clock_ns=iter([1, 2]).__next__,
            utc_now=fixed_utc_times(),
        )
    report = json.loads((tmp_path / "profile.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["target_error_type"] == "SystemExit"
    assert report["target_system_exit_code"] == 0


def test_reserved_peak_cannot_be_smaller_than_allocated_peak(tmp_path):
    with pytest.raises(RuntimeError, match="reserved bytes"):
        profile_cuda_call(
            lambda: None,
            cuda=FakeCuda(allocated=2, reserved=1),
            output_path=tmp_path / "profile.json",
            clock_ns=iter([1, 2]).__next__,
            utc_now=fixed_utc_times(),
        )
    report = json.loads((tmp_path / "profile.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["measurement_valid"] is False
