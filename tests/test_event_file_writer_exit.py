import glob
import multiprocessing as mp
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError

import pytest

from tensorboardX import SummaryWriter
from tensorboardX.event_file_writer import EventFileWriter
from tensorboardX.proto import event_pb2

N_EVENTS = 5
START_METHODS = [m for m in ("fork", "spawn", "forkserver") if m in mp.get_all_start_methods()]


def _log_without_closing(logdir):
    # flush_secs is longer than the child lives, so the events only reach the
    # file if the writer is closed when the child exits.
    writer = SummaryWriter(logdir, flush_secs=120)
    for step in range(N_EVENTS):
        writer.add_scalar("x", float(step), step)


def _scalar_steps(logdir):
    steps = []
    for path in glob.glob(os.path.join(logdir, "events.out.tfevents.*")):
        with open(path, "rb") as f:
            while True:
                header = f.read(8)
                if len(header) < 8:
                    break
                length = struct.unpack("<Q", header)[0]
                f.read(4)  # length crc
                payload = f.read(length)
                f.read(4)  # payload crc
                event = event_pb2.Event.FromString(payload)
                if event.HasField("summary"):
                    steps.append(event.step)
    return sorted(steps)


@pytest.mark.parametrize("method", START_METHODS)
def test_writer_left_open_in_child_process_is_closed_at_exit(method, tmp_path, capfd):
    # Issue #598: before Python 3.13 the child lost its events (fork,
    # forkserver) or the writer thread raised at exit (spawn).
    child = mp.get_context(method).Process(target=_log_without_closing, args=(str(tmp_path),))
    child.start()
    child.join(timeout=60)
    if child.is_alive():
        child.kill()
        pytest.fail(f"{method} child did not exit within 60 seconds")
    assert child.exitcode == 0
    assert _scalar_steps(str(tmp_path)) == list(range(N_EVENTS))
    assert "Traceback" not in capfd.readouterr().err


def test_flush_waits_for_pending_events(tmp_path, monkeypatch):
    with SummaryWriter(str(tmp_path), flush_secs=3600) as writer:
        events = writer.file_writer.event_writer._ev_writer
        write_event = events.write_event
        started = threading.Event()
        release = threading.Event()

        def delayed_write(event):
            started.set()
            assert release.wait(5)
            write_event(event)

        monkeypatch.setattr(events, "write_event", delayed_write)
        writer.add_scalar("x", 1, 1)
        writer.add_scalar("x", 2, 2)
        assert started.wait(5)
        with ThreadPoolExecutor(max_workers=1) as executor:
            flush = executor.submit(writer.flush)
            try:
                with pytest.raises(TimeoutError):
                    flush.result(timeout=0.1)
            finally:
                release.set()
            flush.result(timeout=5)
        assert _scalar_steps(str(tmp_path)) == [1, 2]


def test_flush_reports_stopped_worker_and_still_allows_close(tmp_path):
    writer = SummaryWriter(str(tmp_path))
    events = writer.file_writer.event_writer
    events._worker.stop()
    try:
        with pytest.raises(RuntimeError, match="stopped before flush"):
            writer.flush()
    finally:
        writer.close()
    assert not events._close_at_exit.still_active()


def test_close_cancels_exit_finalizer(tmp_path):
    writer = EventFileWriter(str(tmp_path))
    assert writer._close_at_exit.still_active()
    writer.close()
    assert not writer._close_at_exit.still_active()
