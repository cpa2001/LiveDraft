"""Uniform sidebars retain every colored object, including in older frames."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageChops, ImageDraw

from runtime.harnesses.pillarbox import common_uniform_pillarbox
from verify_controller_pixels import verify


class UniformCropTests(unittest.TestCase):
    def test_white_sidebar_union_retains_objects_across_all_frames(self):
        frames = []
        for x in [150, 210]:
            image = Image.new('RGB', (400, 240), 'white')
            ImageDraw.Draw(image).rectangle((x, 80, x+40, 160), fill='green')
            frames.append(image)
        box, background = common_uniform_pillarbox(frames)
        self.assertEqual(background, (255, 255, 255))
        self.assertEqual(box, (142, 0, 259, 240))
        for image in frames:
            restored = Image.new('RGB', image.size, background)
            restored.paste(image.crop(box), (box[0], box[1]))
            self.assertIsNone(ImageChops.difference(image, restored).getbbox())

    def test_conflicting_corners_or_small_content_does_not_crop(self):
        image = Image.new('RGB', (400, 240), 'white')
        image.putpixel((0, 0), (255, 0, 0))
        self.assertEqual(common_uniform_pillarbox([image])[0], (0, 0, 400, 240))
        image = Image.new('RGB', (400, 240), 'white')
        image.putpixel((200, 120), (255, 0, 0))
        self.assertEqual(common_uniform_pillarbox([image])[0], (0, 0, 400, 240))

    def audit_fixture(self, out, corrupt_sidebar=False):
        run = out/'runs'/'one'
        (run/'frames').mkdir(parents=True)
        (run/'controller_frames').mkdir()
        image = Image.new('RGB', (400, 240), 'white')
        ImageDraw.Draw(image).rectangle((150, 80, 250, 160), fill='green')
        box, background = common_uniform_pillarbox([image])
        cropped = image.crop(box)
        if corrupt_sidebar:
            image.putpixel((5, 120), (255, 0, 0))
        source, target = run/'frames/0.png', run/'controller_frames/0.png'
        image.save(source); cropped.save(target)
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        transform = dict(source_path=str(source), source_sha256=digest(source),
            transformed_path=str(target), transformed_sha256=digest(target),
            original_size=image.size, transformed_size=cropped.size, crop_box=box,
            background_rgb=background, transform_mode='uniform')
        (run/'frame_trace.jsonl').write_text(json.dumps(dict(controller_image_transforms=[transform]))+'\n')
        (out/'manifest.json').write_text(json.dumps(dict(runs=[dict(status='completed', output=str(run))])))

    def test_independent_pixel_audit_accepts_white_background(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            self.audit_fixture(out)
            report = verify(out)
            self.assertEqual(report['unique_transformations'], 1)
            self.assertTrue(report['all_removed_pixels_match_declared_background'])
            self.assertFalse(report['all_removed_pixels_black'])

    def test_independent_pixel_audit_rejects_lost_nonbackground_pixel(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            self.audit_fixture(out, corrupt_sidebar=True)
            with self.assertRaises(AssertionError):
                verify(out)


if __name__ == '__main__':
    unittest.main()
