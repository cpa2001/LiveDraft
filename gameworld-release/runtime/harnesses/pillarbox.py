"""Conservative pixels-only pillarbox detection from common frame content."""
from PIL import Image, ImageChops


def nonblack_mask(image):
    red, green, blue = image.convert('RGB').split()
    return ImageChops.lighter(ImageChops.lighter(red, green), blue).point(lambda value: 255 if value else 0)


def common_pillarbox(images):
    if not images or len({image.size for image in images}) != 1:
        return None
    width, height = images[0].size
    full = (0, 0, width, height)
    masks = [nonblack_mask(image) for image in images]
    union = masks[0]
    for mask in masks[1:]:
        union = ImageChops.lighter(union, mask)
    bounds = union.getbbox()
    if bounds is None:
        return full
    left, _, right, _ = bounds
    if min(left, width - right) < .08 * width or right - left < .2 * width:
        return full
    if abs(left - (width - right)) > .12 * width:
        return full
    # An actual rectangular screen edge must span almost the whole image.
    # Isolated sprites, diagrams, and text on a black canvas do not qualify.
    for x in [left, left + min(3, right - left - 1), right - 1, right - min(4, right - left)]:
        count = sum(union.getpixel((x, y)) != 0 for y in range(height))
        if count < .8 * height:
            return full
    return left, 0, right, height


def common_uniform_pillarbox(images, margin=8):
    """Keep every non-background pixel across causal context frames, at full height."""
    if not images or len({image.size for image in images}) != 1:
        return None, None
    images = [image.convert('RGB') for image in images]
    width, height = images[0].size
    full = (0, 0, width, height)
    corners = {image.getpixel((x, y)) for image in images
        for x, y in [(0, 0), (width-1, 0), (0, height-1), (width-1, height-1)]}
    if len(corners) != 1:
        return full, None
    background = corners.pop()
    union = Image.new('L', images[0].size)
    for image in images:
        channels = ImageChops.difference(image, Image.new('RGB', image.size, background)).split()
        mask = ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]), channels[2])
        union = ImageChops.lighter(union, mask)
    bounds = union.getbbox()
    if bounds is None:
        return full, background
    left, _, right, _ = bounds
    left, right = max(0, left-margin), min(width, right+margin)
    if (min(left, width-right) < .08*width or right-left < .2*width
            or abs(left-(width-right)) > .12*width):
        return full, background
    return (left, 0, right, height), background
