import unittest
from PIL import Image, ImageDraw
from runtime.harnesses.pillarbox import common_pillarbox


class CropTests(unittest.TestCase):
    def test_remove_only_full_height_black_pillarboxes(self):
        image = Image.new('RGB', (400, 240))
        ImageDraw.Draw(image).rectangle((100, 0, 299, 239), fill='white')
        before = image.tobytes()
        self.assertEqual(common_pillarbox([image]), (100, 0, 300, 240))
        self.assertEqual(image.tobytes(), before)

    def test_never_crop_an_isolated_object_or_black_game_canvas(self):
        image = Image.new('RGB', (400, 240))
        ImageDraw.Draw(image).ellipse((100, 40, 299, 199), fill='white')
        self.assertEqual(common_pillarbox([image]), (0, 0, 400, 240))

    def test_common_box_retains_new_visible_pixels_in_any_frame(self):
        a = Image.new('RGB', (400, 240))
        ImageDraw.Draw(a).rectangle((100, 0, 299, 239), fill='white')
        b = a.copy()
        b.putpixel((10, 120), (1, 0, 0))
        self.assertEqual(common_pillarbox([a, b]), (0, 0, 400, 240))

    def test_full_frame_and_inconsistent_sizes_are_preserved(self):
        a = Image.new('RGB', (400, 240), 'white')
        self.assertEqual(common_pillarbox([a]), (0, 0, 400, 240))
        self.assertIsNone(common_pillarbox([a, a.resize((200, 120))]))


if __name__ == '__main__':
    unittest.main()
