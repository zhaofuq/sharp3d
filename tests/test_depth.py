import unittest

import torch

from inference.cli import _align_depth_and_intrinsics_to_image


class DepthInputTest(unittest.TestCase):
    def test_resize_single_depth_map(self):
        depth = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        k = torch.eye(4)
        k[0, 2], k[1, 2] = 2, 1.5
        aligned, camera = _align_depth_and_intrinsics_to_image(depth, k, (6, 8), view_idx=0)
        expected = torch.nn.functional.interpolate(
            depth[None, None], size=(6, 8), mode="bilinear", align_corners=True
        )[0]
        torch.testing.assert_close(aligned, expected)
        torch.testing.assert_close(camera[:2], k[:2] * 2)
