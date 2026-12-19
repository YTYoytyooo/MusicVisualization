"""The batched renderer must match the original scalar interpolator exactly."""
import unittest
import numpy as np

from tools.train_next_v2.v3_workbench.legacy_pipeline import _interpolate_visual_state
from tools.train_next_v2.v3_workbench.mcts import VisualState
from tools.train_next_v2.v3_workbench.studio.pipeline import VISUAL_FIELDS, visual_at
from tools.train_next_v2.v3_workbench.studio.timeline import (
    INTEGER_FIELDS, VISUAL_BOUNDS, apply_edits, validate_edits,
)


def scalar(states, ticks, points, edits):
    times = ticks / 1e6
    frames = (_interpolate_visual_state(states, times, t / 1e6) for t in points)
    base = [[getattr(frame, field) for field in VISUAL_FIELDS] for frame in frames]
    result = apply_edits(base, points, edits, 'visual', VISUAL_FIELDS)
    for field in INTEGER_FIELDS:
        index = VISUAL_FIELDS.index(field)
        result[:, index] = np.rint(result[:, index])
    return result


class VisualSamplingTests(unittest.TestCase):
    def test_one_state_wraparound_and_integer_ties(self):
        states = [
            VisualState(hue_base=360., particle_count=200, trail_length=21),
            VisualState(hue_base=180., particle_count=201, trail_length=20),
            VisualState(hue_base=350., particle_count=202, trail_length=19),
            VisualState(hue_base=10., particle_count=201, trail_length=20),
        ]
        ticks = np.array([0, 250000, 750000, 1000000])
        points = [-1, 0, 125000, 249999, 250000, 250001, 500000, 875000, 999999, 1000000, 1000001]
        for length in (1, 2, 4):
            with self.subTest(length=length):
                np.testing.assert_array_equal(
                    visual_at(states[:length], ticks[:length], points, []),
                    scalar(states[:length], ticks[:length], points, []))

    def test_random_nonuniform_clock_and_unsorted_probes_across_batches(self):
        rng = np.random.default_rng(735)
        ticks = np.r_[0, np.cumsum(rng.integers(1, 500000, size=67))]
        states = [VisualState(**{
            k: int(rng.integers(low, high + 1)) if k in INTEGER_FIELDS else float(rng.uniform(low, high))
            for k, (low, high) in VISUAL_BOUNDS.items()
        }) for _ in ticks]
        points = np.r_[rng.integers(0, ticks[-1], size=16500), ticks-1, ticks, ticks+1]
        edits = validate_edits([
            dict(id=k, layer='visual', field=k, operation='interval_set', value=v,
                 start_us=750000, end_us=3500000, transition_in_us=385201,
                 transition_out_us=111111, interpolation=curve)
            for k, v, curve in [('hue_base', 350., 'smootherstep'), ('trail_length', 12, 'linear'),
                                ('particle_count', 240, 'smoothstep'), ('brightness', .8, 'smoothstep')]
        ], int(ticks[-1]))
        np.testing.assert_array_equal(visual_at(states, ticks, points, edits),
                                      scalar(states, ticks, points, edits))

    def test_round_first_then_edit_and_validate_bounds(self):
        ticks = np.array([0, 1000000])
        states = [VisualState(particle_count=499), VisualState(particle_count=500)]
        edits = validate_edits([dict(id='add', layer='visual', field='particle_count',
                                     operation='interval_offset', value=1,
                                     start_us=250000, end_us=750000)], 1000000)
        for sample in (scalar, visual_at):
            with self.assertRaisesRegex(ValueError, 'particle_count.*越界'):
                sample(states, ticks, [499999, 500000, 500001], edits)
        with self.assertRaisesRegex(ValueError, '数量不匹配'):
            visual_at([], [], [0], [])


if __name__ == '__main__':
    unittest.main()
