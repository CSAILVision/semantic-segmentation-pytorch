import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from mit_semseg.dataset import TrainDataset


class TrainDatasetTest(unittest.TestCase):
    def test_padding_uses_ignore_index(self):
        opt = SimpleNamespace(imgSizes=4, imgMaxSize=8, padding_constant=4,
                              segm_downsampling_rate=2)
        with tempfile.TemporaryDirectory() as root:
            records = []
            for width, label in [(4, 1), (8, 2)]:
                image = 'image_{}.png'.format(width)
                mask = 'mask_{}.png'.format(width)
                Image.new('RGB', (width, 4)).save(os.path.join(root, image))
                Image.new('L', (width, 4), label).save(os.path.join(root, mask))
                records.append(dict(height=4, width=width, fpath_img=image,
                                    fpath_segm=mask))

            state = np.random.get_state()
            self.addCleanup(np.random.set_state, state)
            dataset = TrainDataset(root, records, opt, batch_per_gpu=2)
            masks = dataset[0]['seg_label']

        # Sampling shuffles the records. Identify the square image by its label.
        square, wide = sorted(masks, key=lambda mask: mask[0, 0].item())
        self.assertEqual(masks.dtype, torch.long)
        self.assertEqual(square.tolist(), [[0, 0, -1, -1], [0, 0, -1, -1]])
        self.assertEqual(wide.tolist(), [[1, 1, 1, 1], [1, 1, 1, 1]])
