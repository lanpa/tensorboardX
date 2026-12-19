import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from tensorboardX import SummaryWriter


class SummaryWriterTest(unittest.TestCase):
    def test_summary_writer_ctx(self):
        # after using a SummaryWriter as a ctx it should be closed
        with SummaryWriter(filename_suffix='.test') as writer:
            writer.add_scalar('test', 1)
        assert writer.file_writer is None

    def test_summary_writer_backcompat(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with SummaryWriter(log_dir=tmp_dir) as writer:
                writer.add_scalar('test', 1)

    def test_purge_step_only_applies_when_resuming(self):
        # Keep same-second event files in creation order across digit boundaries.
        with tempfile.TemporaryDirectory() as logdir, mock.patch(
            "tensorboardX.event_file_writer._event_file_counter", 0
        ):
            with SummaryWriter(logdir) as original:
                original.add_scalar("loss", 10, 0)
                original.add_scalar("loss", 11, 1)
            with SummaryWriter(logdir, purge_step=1) as resumed:
                resumed.add_scalar("loss", 21, 1)
                resumed.close()
                resumed.add_scalar("loss", 22, 2)

            events = EventAccumulator(logdir).Reload().Scalars("loss")
            self.assertEqual([(e.step, e.value) for e in events], [(0, 10), (1, 21), (2, 22)])

    def test_summary_writer_close(self):
        # Opening and closing SummaryWriter a lot should not run into
        # OSError: [Errno 24] Too many open files
        for i in range(1000):
            writer = SummaryWriter()
            writer.close()

    def test_windowsPath(self):
        dummyPath = "C:\\Downloads\\fjoweifj02utj43tj430"
        with SummaryWriter(dummyPath) as writer:
            writer.add_scalar('test', 1)
        import shutil
        shutil.rmtree(dummyPath)

    def test_pathlib(self):
        import sys
        if sys.version_info.major == 2:
            import pathlib2 as pathlib
        else:
            import pathlib
        p = pathlib.Path('./pathlibtest')
        with SummaryWriter(p) as writer:
            writer.add_scalar('test', 1)
        import shutil
        shutil.rmtree(str(p))

    def test_dummy_summary_writer(self):
        # You can't write to root folder without sudo.
        with SummaryWriter('/', write_to_disk=False) as writer:
            writer.add_scalar('test', 1)
            writer.flush()

    def test_write_to_disk_false_add_embedding(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logdir = os.path.join(tmpdir, 'nonexistent')
            with SummaryWriter(logdir, write_to_disk=False) as writer:
                writer.add_embedding(
                    np.zeros((3, 4), dtype=np.float32),
                    metadata=['a', 'b', 'c'],
                    label_img=np.zeros((3, 3, 4, 4), dtype=np.float32),
                    global_step=1,
                    tag='emb',
                )
            self.assertFalse(os.path.exists(logdir))

    def test_write_to_disk_false_add_embedding_still_validates_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logdir = os.path.join(tmpdir, 'nonexistent')
            with SummaryWriter(logdir, write_to_disk=False) as writer, self.assertRaises(AssertionError):
                writer.add_embedding(np.ones((2, 3)), metadata=['only one'])
            self.assertFalse(os.path.exists(logdir))

    def test_write_to_disk_false_add_hparams(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logdir = os.path.join(tmpdir, 'nonexistent')
            with SummaryWriter(logdir, write_to_disk=False) as writer:
                writer.add_hparams({'lr': 0.1}, {'acc': 0.9}, name='trial1', global_step=1)
            self.assertFalse(os.path.exists(logdir))

    def test_comet_config_is_rejected_for_dummy_writer(self):
        with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'comet_config'"):
            SummaryWriter(write_to_disk=False, comet_config={"disabled": True})
