import os
import tempfile
import unittest

import numpy as np
import torch
import boto3
from PIL import Image
from tensorboardX import SummaryWriter
from moto import mock_s3



class EmbeddingTest(unittest.TestCase):
    def test_embedding(self):
        w = SummaryWriter()
        all_features = torch.Tensor([[1, 2, 3], [5, 4, 1], [3, 7, 7]])
        all_labels = torch.Tensor([33, 44, 55])
        all_images = torch.zeros(3, 3, 5, 5)

        w.add_embedding(all_features,
                        metadata=all_labels,
                        label_img=all_images,
                        global_step=2)

        dataset_label = ['test'] * 2 + ['train'] * 2
        all_labels = list(zip(all_labels, dataset_label))
        w.add_embedding(all_features,
                        metadata=all_labels,
                        label_img=all_images,
                        metadata_header=['digit', 'dataset'],
                        global_step=2)

    def test_embedding_64(self):
        w = SummaryWriter()
        all_features = torch.Tensor([[1, 2, 3], [5, 4, 1], [3, 7, 7]])
        all_labels = torch.Tensor([33, 44, 55])
        all_images = torch.zeros((3, 3, 5, 5), dtype=torch.float64)

        w.add_embedding(all_features,
                        metadata=all_labels,
                        label_img=all_images,
                        global_step=2)

        dataset_label = ['test'] * 2 + ['train'] * 2
        all_labels = list(zip(all_labels, dataset_label))
        w.add_embedding(all_features,
                        metadata=all_labels,
                        label_img=all_images,
                        metadata_header=['digit', 'dataset'],
                        global_step=2)

    def test_embedding_square(self):
        w = SummaryWriter(comment='sq')
        all_features = torch.rand(228,256)
        all_images = torch.rand(228, 3, 32, 32)
        for i in range(all_images.shape[0]):
            all_images[i] *= (float(i)+60)/(all_images.shape[0]+60)
        w.add_embedding(all_features,
                        label_img=all_images,
                        global_step=2)

    def test_embedding_fail(self):
        with self.assertRaises(AssertionError):
            w = SummaryWriter(comment='shouldfail')
            all_features = torch.rand(228,256)
            all_images = torch.rand(228, 3, 16, 32)
            for i in range(all_images.shape[0]):
                all_images[i] *= (float(i)+60)/(all_images.shape[0]+60)
            w.add_embedding(all_features,
                            label_img=all_images,
                            global_step=2)
    def test_embedding_uint8_label_img(self):
        images = np.random.default_rng(0).integers(0, 256, (4, 3, 5, 5), dtype=np.uint8)
        a, b, c, d = images.transpose(0, 2, 3, 1)
        expected = np.block([[[a], [b]], [[c], [d]]])
        for label_img in (images, torch.from_numpy(images)):
            with tempfile.TemporaryDirectory() as logdir, SummaryWriter(logdir) as w:
                w.add_embedding(np.zeros((4, 2)), label_img=label_img)
                with Image.open(os.path.join(logdir, '00000', 'default', 'sprite.png')) as sprite:
                    np.testing.assert_array_equal(np.array(sprite), expected)

    def test_embedding_float_label_img(self):
        with tempfile.TemporaryDirectory() as logdir, SummaryWriter(logdir) as w:
            w.add_embedding(np.zeros((4, 2)), label_img=np.full((4, 3, 5, 5), 0.5))
            with Image.open(os.path.join(logdir, '00000', 'default', 'sprite.png')) as sprite:
                np.testing.assert_array_equal(np.array(sprite), np.full((10, 10, 3), 127))
    @mock_s3
    def test_embedding_s3_mock(self):
        client = boto3.client('s3', region_name='us-east-1')
        client.create_bucket(Bucket='this')
        w = SummaryWriter("s3://this/is/apen")
        all_features = torch.Tensor([[1, 2, 3], [5, 4, 1], [3, 7, 7]])
        all_labels = torch.Tensor([33, 44, 55])
        all_images = torch.zeros(3, 3, 5, 5)

        w.add_embedding(all_features,
                        metadata=all_labels,
                        label_img=all_images,
                        global_step=2)

        dataset_label = ['test'] * 2 + ['train'] * 2
        all_labels = list(zip(all_labels, dataset_label))
        w.add_embedding(all_features,
                        metadata=all_labels,
                        label_img=all_images,
                        metadata_header=['digit', 'dataset'],
                        global_step=2)
        w.close()
