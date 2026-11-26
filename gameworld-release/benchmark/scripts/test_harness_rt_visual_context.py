import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from PIL import Image, ImageDraw

from runtime.harnesses.visual_context import frame_ids, input_delay, PillarboxTransformer


class ContextTests(unittest.TestCase):
    def test_time_based_history_retains_current_and_excludes_future(self):
        times = {i: time for i, time in enumerate([0, .1, .4, .51, .9, 1, 1.2])}
        self.assertEqual(frame_ids(range(7), times, 5, 3, span=1), [0, 3, 5])
        self.assertEqual(frame_ids(range(2), times, 1, 3, span=1), [0, 1])
        self.assertEqual(frame_ids(range(6), times, 5, 3, stride=2), [1, 3, 5])

    def test_delay_uses_only_past_durations_and_current_frame_age(self):
        self.assertAlmostEqual(input_delay(1, 1.05, [.1, .2, .3], [.01, .03, .02]), .27)
        self.assertAlmostEqual(input_delay(1, 1, [], []), .15)

    def test_transformed_images_preserve_source_and_provenance(self):
        def load(path):
            with Image.open(path) as image:
                pixels = image.convert('RGB')
            return SimpleNamespace(image=pixels, path=str(path),
                key=hashlib.sha256(Path(path).read_bytes()).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = Image.new('RGB', (400, 240))
            ImageDraw.Draw(original).rectangle((100, 0, 299, 239), fill='white')
            source = root / 'source.png'
            original.save(source)
            frame = load(source)
            before = source.read_bytes()
            transformer = PillarboxTransformer(SimpleNamespace(load_frame=load), root / 'derived')
            frames, provenance = transformer.transform([frame, frame])
            self.assertEqual(frames[0].image.tobytes(), original.crop((100, 0, 300, 240)).tobytes())
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(provenance[0]['source_sha256'], frame.key)
            self.assertEqual(provenance[0]['crop_box'], (100, 0, 300, 240))
            self.assertEqual(len(list((root / 'derived').glob('*.png'))), 1)
            again, _ = transformer.transform([frame])
            self.assertEqual(again[0].key, frames[0].key)


if __name__ == '__main__':
    unittest.main()
