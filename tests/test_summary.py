from __future__ import absolute_import, division, print_function, unicode_literals

import io
import os
import tempfile
from unittest import mock
from tensorboardX import summary
from .expect_reader import compare_proto, write_proto
import numpy as np
import pytest
import unittest
import torch

from PIL import Image, ImageSequence
# compare_proto = write_proto  # massive update expect

def tensor_N(shape, dtype=float):
    numel = np.prod(shape)
    x = (np.arange(numel, dtype=dtype)).reshape(shape)
    return x

class SummaryTest(unittest.TestCase):
    def test_uint8_image(self):
        '''
        Tests that uint8 image (pixel values in [0, 255]) is not changed
        '''
        test_image = tensor_N(shape=(3, 32, 32), dtype=np.uint8)
        compare_proto(summary.image('dummy', test_image), self)

    def test_float32_image(self):
        '''
        Tests that float32 image (pixel values in [0, 1]) are scaled correctly
        to [0, 255]
        '''
        test_image = tensor_N(shape=(3, 32, 32))
        compare_proto(summary.image('dummy', test_image), self)

    def test_float_1_converts_to_uint8_255(self):
        green_uint8 = np.array([[[0, 255, 0]]], dtype='uint8') 
        green_float32 = np.array([[[0, 1, 0]]], dtype='float32') 

        a = summary.image(tensor=green_uint8, tag='')
        b = summary.image(tensor=green_float32, tag='')
        self.assertEqual(a, b)

    def test_list_input(self):
        with pytest.raises(Exception):
            summary.histogram('dummy', [1, 3, 4, 5, 6], 'tensorflow')

    def test_0d_input(self):
        x = torch.rand(1)
        summary.scalar('0d', x[0])

    def test_1d_input(self):
        x = torch.rand(1)
        summary.scalar('0d', x)

    def test_empty_input(self):
        print('expect error here:')
        with pytest.raises(Exception):
            summary.histogram('dummy', np.ndarray(0), 'tensorflow')

    def test_float_image_out_of_range_is_clipped(self):
        # a cast to uint8 wraps around: 1.01 would turn black and -0.01 white
        values = np.array([[-0.5, -0.01, 0, 0.5, 1, 1.01, 1.5, 2]], dtype=np.float32)
        for proto in (
            summary.image('dummy', values, dataformats='HW'),
            summary.image_boxes('dummy', values[None], np.zeros((0, 4))),
        ):
            png = proto.value[0].image.encoded_image_string
            pixels = np.array(Image.open(io.BytesIO(png)))[..., 0]
            np.testing.assert_array_equal(pixels, [[0, 0, 0, 127, 255, 255, 255, 255]])

    def test_float_video_out_of_range_is_clipped(self):
        frames = np.array([-0.01, 0.5, 1.01], dtype=np.float32).reshape(1, 3, 1, 1, 1)
        with mock.patch.object(summary, 'make_video', return_value=summary.Summary.Image()) as make_video:
            summary.video('dummy', frames)
        np.testing.assert_array_equal(make_video.call_args[0][0].ravel(), [0, 127, 255])

    def test_image_with_boxes(self):
        compare_proto(summary.image_boxes('dummy',
                            tensor_N(shape=(3, 32, 32)),
                            np.array([[10, 10, 40, 40]])), self)

    def test_image_with_one_channel(self):
        compare_proto(summary.image('dummy', tensor_N(shape=(1, 8, 8)), dataformats='CHW'), self)

    def test_image_with_four_channel(self):
        compare_proto(summary.image('dummy', tensor_N(shape=(4, 8, 8)), dataformats='CHW'), self)

    def test_image_with_one_channel_batched(self):
        compare_proto(summary.image('dummy', tensor_N(shape=(2, 1, 8, 8)), dataformats='NCHW'), self)

    def test_image_with_3_channel_batched(self):
        compare_proto(summary.image('dummy', tensor_N(shape=(2, 3, 8, 8)), dataformats='NCHW'), self)

    def test_image_with_four_channel_batched(self):
        compare_proto(summary.image('dummy', tensor_N(shape=(2, 4, 8, 8)), dataformats='NCHW'), self)

    def test_image_without_channel(self):
        compare_proto(summary.image('dummy', tensor_N(shape=(8, 8)), dataformats='HW'), self)

    @staticmethod
    def _iter_gif(encoded_image):
        image_io = io.BytesIO(encoded_image)
        im = Image.open(image_io, )
        for frame in ImageSequence.Iterator(im):
            yield frame.getchannel(0)

    @staticmethod
    def _load_expected_test_video():
        with Image.open("tests/expect/test_summary.test_video.expect.gif") as im:
            # the iterator yields the same image seeked to each frame, so copy them
            return [frame.copy() for frame in ImageSequence.Iterator(im)]

    def assert_grayscale(self, image) -> None:
        channels = image.split()
        c0colors = channels[0].getcolors()
        for c in channels[1:]:
            self.assertEqual(c0colors, c.getcolors())

    def test_video(self):
        try:
            import moviepy
        except ImportError:
            self.skipTest('moviepy not installed')
        # in [0, 1], so that the three frames differ after clipping
        t1 = tensor_N(shape=(4, 3, 1, 8, 8)) / (4 * 3 * 8 * 8)
        v1 = summary.video("dummy", t1)
        frames = list(self._iter_gif(v1.value[0].image.encoded_image_string))
        self.assertEqual(len(frames), 3)
        prepared = self._load_expected_test_video()
        for image, expected in zip(frames, prepared):
            self.assert_grayscale(image)
            self.assert_grayscale(expected)
            self.assertEqual(
                image.getchannel(0).getcolors(), expected.getchannel(0).getcolors()
            )
        summary.video('dummy', tensor_N(shape=(16, 48, 1, 28, 28)))
        summary.video('dummy', tensor_N(shape=(20, 7, 1, 8, 8)))

    def test_video_removes_temporary_gif(self):
        try:
            import moviepy
        except ImportError:
            self.skipTest('moviepy not installed')
        created = []
        named_temporary_file = tempfile.NamedTemporaryFile

        def tracking_named_temporary_file(*args, **kwargs):
            fp = named_temporary_file(*args, **kwargs)
            created.append(fp.name)
            return fp

        with mock.patch('tempfile.NamedTemporaryFile', tracking_named_temporary_file):
            summary.video('dummy', tensor_N(shape=(4, 3, 1, 8, 8)))
        gifs = [name for name in created if name.endswith('.gif')]
        self.assertEqual(len(gifs), 1)
        self.assertFalse(os.path.exists(gifs[0]))

    def test_audio(self):
        compare_proto(summary.audio('dummy', tensor_N(shape=(42,))), self)

    def test_text(self):
        compare_proto(summary.text('dummy', 'text 123'), self)

    def test_histogram_auto(self):
        compare_proto(summary.histogram('dummy', tensor_N(shape=(1024,)), bins='auto', max_bins=5), self)

    def test_histogram_fd(self):
        compare_proto(summary.histogram('dummy', tensor_N(shape=(1024,)), bins='fd', max_bins=5), self)

    def test_histogram_doane(self):
        compare_proto(summary.histogram('dummy', tensor_N(shape=(1024,)), bins='doane', max_bins=5), self)

    def test_custom_scalars(self):
        layout = {'Taiwan': {'twse': ['Multiline', ['twse/0050', 'twse/2330']]},
                    'USA': {'dow': ['Margin', ['dow/aaa', 'dow/bbb', 'dow/ccc']],
                            'nasdaq': ['Margin', ['nasdaq/aaa', 'nasdaq/bbb', 'nasdaq/ccc']]}}
        summary.custom_scalars(layout)  # smoke test only.

    def test_mesh(self):
        vertices_tensor = np.array([[
            [1, 1, 1],
            [-1, -1, 1],
            [1, -1, -1],
            [-1, 1, -1],
        ]], dtype=float)
        colors_tensor = np.array([[
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 0, 255],
        ]], dtype=int)
        faces_tensor = np.array([[
            [0, 2, 3],
            [0, 3, 1],
            [0, 1, 2],
            [1, 3, 2],
        ]], dtype=int)
        compare_proto(summary.mesh('my_mesh', vertices=vertices_tensor, colors=colors_tensor, faces=faces_tensor), self)

    # It's hard to get dictionary sorted with same result in various envs. So only use one key per dict.
    def test_hparams(self):
        hp = {'lr': 0.1}
        mt = {'accuracy': 0.1}
        compare_proto(summary.hparams(hp, mt), self)

    def test_hparams_metric_tags_match_written_scalars(self):
        from tensorboardX.proto.plugin_hparams_pb2 import HParamsPluginData

        metrics = {'validation (%)': 0.8, 'loss': 0.25, 'step size': 1, 'step_size': 2}
        experiment, _, _ = summary.hparams({'lr': 0.1}, metrics)
        data = HParamsPluginData.FromString(experiment.value[0].metadata.plugin_data.content)
        infos = [(metric.name.tag, metric.display_name) for metric in data.experiment.metric_infos]

        written_tags = [summary.scalar(tag, value).value[0].tag for tag, value in metrics.items()]
        self.assertEqual([tag for tag, _ in infos], list(dict.fromkeys(written_tags)))
        self.assertEqual(infos, [('validation____', 'validation (%)'), ('loss', ''), ('step_size', '')])

    def test_hparams_bool(self):
        hp = {'bool_var': True}
        mt = {'accuracy': 0.1}
        compare_proto(summary.hparams(hp, mt), self)

    def test_hparams_string(self):
        hp = {'string_var': "hi"}
        mt = {'accuracy': 0.1}
        compare_proto(summary.hparams(hp, mt), self)

    def test_hparams_smoke(self):
        hp = {'lr': 0.1, 'bsize': 4}
        mt = {'accuracy': 0.1, 'loss': 10}
        summary.hparams(hp, mt)
        
        hp = {'string': "1b", 'use magic': True}
        summary.hparams(hp, mt)
