"""Pixel-level contracts. The reference formulas intentionally stay simple."""
import unittest
from unittest.mock import patch

import numpy as np

from tools.train_next_v2.v3_workbench.mcts import VisualState
from tools.train_next_v2.v3_workbench.renderer import VideoRenderer, _hsv_to_bgr


def original_background(width, height, visual):
    y, x = np.mgrid[:height, :width]
    dist = np.sqrt((x - width / 2.) ** 2 + (y - height / 2.) ** 2)
    dist /= dist.max() + 1e-8
    h, s, b = visual.hue_base, visual.saturation, visual.brightness
    center = _hsv_to_bgr(h, s * .6, b * .4)
    edge = _hsv_to_bgr((h + 30) % 360, s * .4, b * .15)
    frame = np.empty((height, width, 3), np.uint8)
    for channel in range(3):
        frame[:, :, channel] = center[channel] * (1. - dist) + edge[channel] * dist
    return frame


def writer(width, height, overlay=None, fps=30):
    # Exercise all frame operations without codec or container differences.
    with patch("cv2.VideoWriter"):
        return VideoRenderer("", width=width, height=height, fps=fps,
                             prediction_overlay=overlay, rng_seed=43)


class RendererEquivalenceTests(unittest.TestCase):
    def test_background_matches_full_grid_and_returns_private_pixels(self):
        for w, h in [(2, 2), (2, 5), (5, 2), (5, 5), (8, 7), (7, 8),
                     (320, 180), (641, 359), (1280, 720), (1920, 1080)]:
            renderer = writer(w, h)
            for hue, sat, value in [(0, .3, .1), (197.7, .874, .512), (359.9, 1., .9)]:
                with self.subTest(size=(w, h), hue=hue):
                    visual = VisualState(hue_base=hue, saturation=sat, brightness=value)
                    expected = original_background(w, h, visual)
                    frame = renderer._render_background(visual, .2)
                    self.assertTrue(frame.flags.c_contiguous)
                    self.assertEqual(frame.dtype, np.uint8)
                    np.testing.assert_array_equal(frame, expected)
                    frame.fill(255)
                    again = renderer._render_background(visual, .5)
                    np.testing.assert_array_equal(again, expected)
                    self.assertFalse(np.shares_memory(frame, again))
            renderer.release()
