import unittest

from analyze_harness_rt import transform_violations


class TransformAuditTests(unittest.TestCase):
    def sample(self):
        captures = [dict(frame_index=0, path='/raw/0.png', sha256='raw', capture_end_mono=1)]
        trace = dict(capture_end_mono=1, context_frames=['0'], controller_image_transforms=[dict(
            source_path='/raw/0.png', source_sha256='raw', original_size=[400, 240], crop_box=[100, 0, 300, 240])])
        return captures, [trace]

    def test_causal_source_binding_is_required(self):
        captures, traces = self.sample()
        self.assertEqual(transform_violations(captures, traces), [])
        captures[0]['capture_end_mono'] = 2
        self.assertIn('future_transformed_source', transform_violations(captures, traces))
        captures[0]['sha256'] = 'different image'
        self.assertIn('transformed_source_mismatch', transform_violations(captures, traces))

    def test_pillarbox_cannot_remove_vertical_game_content(self):
        captures, traces = self.sample()
        traces[0]['controller_image_transforms'][0]['crop_box'][1] = 20
        self.assertIn('invalid_pillarbox_bounds', transform_violations(captures, traces))


if __name__ == '__main__':
    unittest.main()
