from pathlib import Path

import pytest


def test_public_type_exports(tmp_path, monkeypatch):
    mypy = pytest.importorskip("mypy.api")
    monkeypatch.setenv("MYPYPATH", str(Path(__file__).resolve().parents[1]))
    stdout, stderr, status = mypy.run(
        [
            "--config-file=",
            "--no-implicit-reexport",
            "--no-site-packages",
            "--follow-imports=silent",
            "--cache-dir",
            str(tmp_path),
            "-c",
            "from tensorboardX import FileWriter, GlobalSummaryWriter, RecordWriter, SummaryWriter, __version__",
        ]
    )
    assert status == 0, stdout + stderr
