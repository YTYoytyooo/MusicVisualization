"""Pixel-level contracts. The reference formulas intentionally stay simple."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.train_next_v2.v3_workbench.mcts import VisualState
from tools.train_next_v2.v3_workbench.motion_renderer import FlowParticleSystem
from tools.train_next_v2.v3_workbench.motion_schema import MODE_LABELS
from tools.train_next_v2.v3_workbench.prediction_overlay import PredictionOverlay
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


def draw_scalar_flow(system, frame):
    layer = np.zeros_like(frame)
    for before, after, ids, alpha, _ in system.trail_segments():
        for i in ids:
            a, b = tuple(np.rint(before[i]).astype(int)), tuple(np.rint(after[i]).astype(int))
            cv2.line(layer, a, b, tuple(int(c * alpha) for c in system.color[i]), 1, cv2.LINE_AA)
    cv2.add(frame, layer, dst=frame)
    for i in np.flatnonzero(system.active):
        x, y = np.rint(system.pos[i]).astype(int)
        if 0 <= x < system.W and 0 <= y < system.H:
            fade = min(1., system.age[i] / .12, max(0., (system.life[i] - system.age[i]) / .3))
            radius = max(1, int(round(1.7 * system.short_side / 720 * system.sizes[i])))
            cv2.circle(frame, (x, y), radius, tuple(int(c * fade) for c in system.color[i]), -1, cv2.LINE_AA)


class RendererEquivalenceTests(unittest.TestCase):
    def test_unwritten_prefix_matches_full_sequence_and_checkpoint(self):
        # Raw gaps, a nonuniform clock and crossing a birth/particle count
        # boundary must give the same state even when no pixels are needed.
        def make(hud):
            overlay = None
            if hud:
                effective = [dict(valence=.2 * i, arousal=-.1 * i) for i in range(6)]
                raw = [v.copy() for v in effective]
                raw[1]["arousal"] = raw[3]["valence"] = np.nan
                overlay = PredictionOverlay("contract", 3., effective, raw_emotion_states=raw,
                                            times=[0., .14, .27, .85, 1.2, 2.8])
            return writer(320, 180, overlay, fps=12)

        def args(i, flow):
            modes = tuple(MODE_LABELS)
            control = {"components": [{"mode": modes[i % len(modes)], "weight": 1.}]} if flow else None
            return {"visual_state": VisualState(particle_count=57 + i, hue_base=i * 7.7),
                    "phase": i * .013, "beat_phase": (i % 6) / 6, "beat_impulse": float(i % 5 == 0),
                    "motion": control}

        chunk = np.linspace(-.5, .5, 64)
        for flow in (False, True):
            for hud in (False, True):
                with self.subTest(flow=flow, hud=hud):
                    full, prefix, restored = make(hud), make(hud), make(hud)
                    with patch.object(prefix, "_render_background", side_effect=AssertionError("painted")):
                        for i in range(17):
                            full.render_frame(audio_chunk=chunk, **args(i, flow))
                            prefix.advance_frame(**args(i, flow))
                    expected, snapshot = full.export_state(), prefix.export_state()
                    self.assertEqual(snapshot["metadata"], expected["metadata"])
                    for key, values in expected["arrays"].items():
                        np.testing.assert_array_equal(values, snapshot["arrays"][key], err_msg=key)
                    restored.restore_state(snapshot)
                    for i in range(17, 21):
                        image = full.render_frame(audio_chunk=chunk, **args(i, flow))
                        for other in (prefix, restored):
                            np.testing.assert_array_equal(image, other.render_frame(audio_chunk=chunk, **args(i, flow)))
                    for item in (full, prefix, restored):
                        item.release()

    def test_trajectory_alpha_blending_matches_dense_formula(self):
        rng = np.random.default_rng(197)
        for density in [0, .01, .24, .25, .5, 1.]:
            panel = rng.integers(0, 256, (121, 81, 3), dtype=np.uint8)
            # Include a strided view and exercise 0, 255 and fractional alpha.
            mask = rng.integers(0, 256, panel.shape[:2], dtype=np.uint8)
            mask[rng.random(mask.shape) >= density] = 0
            actual = panel[::2, ::2]
            mask = mask[::2, ::2]
            expected = panel.copy()
            for color in [(150, 150, 150), (255, 0, 85)]:
                alpha = mask.astype(np.uint32)[:, :, None]
                expected[::2, ::2] = ((expected[::2, ::2] * (255 - alpha)
                                        + np.array(color) * alpha + 127) // 255)
                PredictionOverlay._composite_history(actual, mask, color)
                np.testing.assert_array_equal(panel, expected)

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

    def test_flow_trails_match_particle_order_and_birth_boundaries(self):
        rng = np.random.default_rng(19)
        system = FlowParticleSystem(96, 64, max_particles=60, fps=10, rng_seed=5)
        for step, mode in enumerate(MODE_LABELS):
            motion = {"components": [{"mode": mode, "weight": 1.}]}
            visual = VisualState(particle_count=60 if step % 2 == 0 else 50)
            for _ in range(5):
                system.update(visual, motion, .1, .3)
            system.pos[:4] = [(.5, .5), (1.5, 1.5), (-.51, 3.5), (95.51, 2.)]
            system.age[1] = system.life[1] - .073
            system.active[7] = False
            system.generation[9] += 1
            before = system.export_state()
            expected = rng.integers(0, 256, (64, 96, 3), np.uint8)
            frame = expected.copy()
            draw_scalar_flow(system, expected)
            system.render(frame)
            np.testing.assert_array_equal(frame, expected)
            after = system.export_state()
            self.assertEqual(before['metadata'], after['metadata'])
            for key, values in before['arrays'].items():
                np.testing.assert_array_equal(values, after['arrays'][key], err_msg=key)

    def test_legacy_trails_keep_truncation_and_noncontiguous_color_order(self):
        render = writer(32, 24)
        particles = render.particles
        particles.active[:] = False
        ids = [1, 5, 8, 11]
        particles.active[ids] = True
        particles.color[ids] = [(3, 104, 184), (89, 43, 165), (20, 210, 11), (100, 7, 55)]
        particles.pos[ids] = [(15.99, 11.), (16.01, 11.), (32.1, 24), (-.2, 1.1)]
        particles.trail_history.extend([np.array([[6., 2.], [7.8, 2.]]),
                                        np.array([[8.3, 2.], [8.9, 2.], [-.5, 8.7], [31.7, 23.7], [30., 11.]])])
        expected = np.full((24, 32, 3), 18, np.uint8)
        frame = expected.copy()
        overlay = expected.copy()
        for points in particles.trail_history:
            for (x, y), i in zip(points, ids):
                cv2.circle(overlay, (int(x), int(y)), 1, particles.color[i].tolist(), -1)
        cv2.addWeighted(overlay, .4, expected, .6, 0, expected)
        particles.render_trails(frame, 2)
        np.testing.assert_array_equal(frame, expected)
        for i in ids:
            x, y = map(int, particles.pos[i])
            if 0 <= x < 32 and 0 <= y < 24:
                cv2.circle(expected, (x, y), 2, particles.color[i].tolist(), -1)
        particles.render_particles(frame)
        np.testing.assert_array_equal(frame, expected)
        render.release()
