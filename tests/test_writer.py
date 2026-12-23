from tensorboardX import SummaryWriter
from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import PyRecordReader_New
from tensorboardX.proto import event_pb2
import json
import os
import numpy as np
import pytest
import tempfile
import unittest
import time
freqs = [262, 294, 330, 349, 392, 440, 440, 440, 440, 440, 440]

true_positive_counts = [75, 64, 21, 5, 0]
false_positive_counts = [150, 105, 18, 0, 0]
true_negative_counts = [0, 45, 132, 150, 150]
false_negative_counts = [0, 11, 54, 70, 75]
precision = [0.3333333, 0.3786982, 0.5384616, 1.0, 0.0]
recall = [1.0, 0.8533334, 0.28, 0.0666667, 0.0]


class WriterTest(unittest.TestCase):
    def test_flush(self):
        N_TEST = 5
        w = SummaryWriter(flush_secs=1)
        f = w.file_writer.event_writer._ev_writer._file_name
        for i in range(N_TEST):
            w.add_scalar('a', i)
            time.sleep(2)
        r = PyRecordReader_New(f)
        r.GetNext()  # meta data, so skip
        for _ in range(N_TEST):  # all of the data should be flushed
            r.GetNext()

    def test_flush_timer_is_long_so_data_is_not_there(self):
        with self.assertRaises(BaseException):
            N_TEST = 5
            w = SummaryWriter(flush_secs=20)
            f = w.file_writer.event_writer._ev_writer._file_name
            for i in range(N_TEST):
                w.add_scalar('a', i)
                time.sleep(2)
            r = PyRecordReader_New(f)
            r.GetNext()  # meta data, so skip
            for _ in range(N_TEST):  # missing data
                r.GetNext()

    def test_flush_after_close(self):
        N_TEST = 5
        w = SummaryWriter(flush_secs=20)
        f = w.file_writer.event_writer._ev_writer._file_name
        for i in range(N_TEST):
            w.add_scalar('a', i)
            time.sleep(2)
        w.close()
        r = PyRecordReader_New(f)
        r.GetNext()  # meta data, so skip
        for _ in range(N_TEST):  # all of the data should be flushed
            r.GetNext()

    def test_auto_close(self):
        pass

    def test_reuse_writer_after_closed(self):
        w = SummaryWriter()
        w.close()
        w.add_text("reuse writer", "dont reuse without creating a new writer", 0)

    def test_writer(self):
        with SummaryWriter() as writer:
            sample_rate = 44100

            n_iter = 0
            writer.add_scalar('data/scalar_systemtime', 0.1, n_iter)
            writer.add_scalar('data/scalar_customtime', 0.2, n_iter, walltime=n_iter)
            writer.add_scalars('data/scalar_group', {"xsinx": n_iter * np.sin(n_iter),
                                                     "xcosx": n_iter * np.cos(n_iter),
                                                     "arctanx": np.arctan(n_iter)}, n_iter)
            x = np.zeros((32, 3, 64, 64))  # output from network
            writer.add_images('Image', x, n_iter)  # Tensor
            writer.add_image_with_boxes('imagebox',
                                        np.zeros((3, 64, 64)),
                                        np.array([[10, 10, 40, 40], [40, 40, 60, 60]]),
                                        n_iter)
            x = np.zeros(sample_rate * 2)

            writer.add_audio('myAudio', x, n_iter)
            writer.add_video('myVideo', np.random.rand(16, 48, 1, 28, 28).astype(np.float32), n_iter)
            writer.add_text('Text', 'text logged at step:' + str(n_iter), n_iter)
            writer.add_text('markdown Text', '''a|b\n-|-\nc|d''', n_iter)
            writer.add_histogram('hist', np.random.rand(100, 100), n_iter)
            writer.add_pr_curve('xoxo', np.random.randint(2, size=100), np.random.rand(
                100), n_iter)  # needs tensorboard 0.4RC or later
            writer.add_pr_curve_raw('prcurve with raw data', true_positive_counts,
                                    false_positive_counts,
                                    true_negative_counts,
                                    false_negative_counts,
                                    precision,
                                    recall, n_iter)
            # export scalar data to JSON for external processing
            writer.export_scalars_to_json("./all_scalars.json")
            os.remove("./all_scalars.json")
            imgs = []
            for i in range(5):
                imgs.append(np.ones((3, 100, 110)))
            with SummaryWriter() as w:
                w.add_images('img_list', imgs, dataformats='CHW')

    def test_add_scalars_uses_default_metadata(self):
        for write_to_disk in (True, False):
            with (
                unittest.mock.patch("tensorboardX.event_file_writer.EventFileWriter.add_event") as fn,
                tempfile.TemporaryDirectory() as logdir,
                SummaryWriter(logdir, write_to_disk=write_to_disk) as writer,
            ):
                path = os.path.join(logdir, 'scalars.json')
                with writer.use_metadata(global_step=17, walltime=13.0):
                    writer.add_scalars('data/defaults', {'a': 1.0})
                    if write_to_disk:
                        event = fn.call_args[0][0]
                        assert (event.step, event.wall_time) == (17, 13.0)
                    writer.export_scalars_to_json(path)
                    with open(path) as f:
                        assert list(json.load(f).values()) == [[[13.0, 17, 1.0]]]

                    writer.add_scalars('data/explicit', {'a': 1.0}, global_step=0, walltime=0.0)
                    writer.export_scalars_to_json(path)
                    with open(path) as f:
                        assert list(json.load(f).values()) == [[[0.0, 0, 1.0]]]

                writer.add_scalars('data/outside', {'a': 1.0})
                writer.export_scalars_to_json(path)
                with open(path) as f:
                    [[[walltime, step, _]]] = json.load(f).values()
                assert step is None
                assert walltime > 13.0

    def test_add_hparams_uses_default_metadata(self):
        with (
            unittest.mock.patch("tensorboardX.event_file_writer.EventFileWriter.add_event") as fn,
            tempfile.TemporaryDirectory() as logdir,
            SummaryWriter(logdir) as writer,
            writer.use_metadata(global_step=17, walltime=13.0),
        ):
            writer.add_hparams({'lr': 0.1}, {'metric': 0.5}, name='hp')
            event = fn.call_args[0][0]
            assert event.summary.value[0].tag == 'metric'
            assert (event.step, event.wall_time) == (17, 13.0)

    def test_add_embedding_uses_default_step(self):
        with tempfile.TemporaryDirectory() as logdir, SummaryWriter(logdir) as writer:
            for step in (1, 2):
                with writer.use_metadata(global_step=step):
                    writer.add_embedding(np.full((2, 2), float(step)))
            for step in (1, 2):
                path = os.path.join(logdir, f'{step:05d}', 'default', 'tensors.tsv')
                np.testing.assert_array_equal(np.loadtxt(path), np.full((2, 2), step))

    def test_write_to_disk_false(self):
        import shutil
        logdir = 'test_write_to_disk_false'
        if os.path.exists(logdir):
            shutil.rmtree(logdir)
        try:
            with SummaryWriter(logdir, write_to_disk=False) as writer:
                writer.add_scalar('data/scalar', 0.1, 0)
                writer.add_scalars('data/scalars', {'a': 0.1, 'b': 0.2}, 0)
            assert not os.path.exists(logdir)
        finally:
            if os.path.exists(logdir):
                shutil.rmtree(logdir)

    def test_writer_with_default_metadata(self):
        step = 17
        walltime = 13.0

        with (
            unittest.mock.patch("tensorboardX.event_file_writer.EventFileWriter.add_event") as fn,
            SummaryWriter() as writer,
        ):
            # Check defaults are used unless explicitly specified.
            with writer.use_metadata(global_step=step, walltime=walltime):
                writer.add_scalar('data/scalar_defaults', 0.1)
                event = fn.call_args[0][0]
                assert event.wall_time == walltime
                assert event.step == step

                writer.add_scalar('data/scalar_default_with_step', 0.2, global_step=7)
                event = fn.call_args[0][0]
                assert event.wall_time == walltime
                assert event.step == 7

                writer.add_scalar('data/scalar_default_with_walltime', 0.3, walltime=18.0)
                event = fn.call_args[0][0]
                assert event.wall_time == 18.0
                assert event.step == step

            # Check default behavior outside the context.
            writer.add_scalar('data/standard_behavior', 0.4)
            event = fn.call_args[0][0]
            assert time.time() - event.wall_time < 1
            assert event.step == 0
