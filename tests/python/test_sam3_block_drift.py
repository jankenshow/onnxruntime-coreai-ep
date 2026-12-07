"""Keep block tracing aligned across window packing, query chunks and projection weights."""
from types import SimpleNamespace
import unittest

import numpy as np

from tools.sam3.trace_block_drift import coordinate_rows, explain_mlp


class BlockDrift(unittest.TestCase):
    def test_same_token_across_image_window_and_query_chunks(self):
        layout = dict(image=[1, 4, 4, 1], side=2, chunks=[(0, 2), (2, 4)])
        coords = [(0, 1, 2, 0)]  # Image row 6, window 1, query 2, packed row 6.
        coords.append((0, 2, 1, 0))  # Image row 9, window 2, query 1, packed row 9.
        coords.append((0, 0, 2, 0))  # Image row 2, window 1, query 0, packed row 4.
        flat = np.arange(16).reshape(16, 1)
        image = coordinate_rows(flat, "fc1", coords, layout)
        packed = coordinate_rows(flat, "attention_projection", coords, layout)
        self.assertEqual([int(v[0]) for v in image], [6, 9, 2])
        self.assertEqual([int(v[0]) for v in packed], [6, 9, 4])

        scores = np.arange(16).reshape(4, 1, 2, 2)
        first = coordinate_rows(scores, "scores_0", coords, layout)
        second = coordinate_rows(scores, "scores_1", coords, layout)
        self.assertIsNone(first[0])
        np.testing.assert_array_equal(second[0], scores[1, :, 0])
        np.testing.assert_array_equal(first[1], scores[2, :, 1])
        self.assertIsNone(second[1])

    def test_weighted_terms_retain_sign_and_output_channel(self):
        gemms = {k: SimpleNamespace(input=["x", k]) for k in ("fc1", "fc2")}
        weights = {
            "fc1": np.array([[2.0, 0.0], [-1.0, 3.0]]),
            "fc2": np.array([[0.0, 0.0], [-2.0, 1.0]]),
        }
        deltas = dict(
            norm2=np.array([1.0, 2.0]),
            fc1=np.array([2.0, 5.0]),
            gelu=np.array([2.0, 3.0]),
            fc2=np.array([0.0, -1.0]),
        )

        r = explain_mlp(deltas, 1, gemms, weights)
        self.assertEqual(r["fc2_weighted_sum"], -1.0)
        self.assertEqual(
            [(v["neuron"], v["contribution"]) for v in r["top_neurons"]],
            [(0, -4.0), (1, 3.0)],
        )
        self.assertEqual([v["fc1_weighted_sum"] for v in r["top_neurons"]], [2.0, 5.0])
