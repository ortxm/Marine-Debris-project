"""
Shared crop geometry + pixel-cropping logic for the marine debris project.

This module owns the ONE definition of how an (image, square-region,
jitter) triple becomes a 448x448 tensor. The crop-manifest builder
(scripts/build_crop_manifest.py) uses the pure geometry helpers to fill in
manifest columns without touching pixels; training and inference code
should import crop_square_to_tensor (or crop_bbox_to_tensor) directly
rather than reimplementing any of this.

Crop rule: expand a bbox to a square (side = max(w,h) * context_scale,
centered on the bbox center), pad out-of-bounds regions with a constant
gray fill (ImageNet mean), never clamp the center and never stretch, then
resize bilinear to output_size.
"""

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

CONTEXT_SCALE = 1.15
CROP_SIZE = 448
IMAGENET_MEAN_255 = (124, 116, 104)  # round(255 * [0.485, 0.456, 0.406])


def bbox_to_square(bbox, context_scale=CONTEXT_SCALE):
    """Pure. bbox = (x, y, w, h) absolute px. Returns (cx, cy, side) in
    original-image pixel space, expanded to a centered square."""
    x, y, w, h = bbox
    cx = x + w / 2.0
    cy = y + h / 2.0
    side = max(w, h) * context_scale
    return cx, cy, side


def apply_jitter(cx, cy, side, dx_frac, dy_frac, scale):
    """Pure. dx_frac/dy_frac are fractions of the BASE (pre-jitter) side;
    scale multiplies the base side. Returns the final (cx, cy, side)."""
    new_side = side * scale
    new_cx = cx + dx_frac * side
    new_cy = cy + dy_frac * side
    return new_cx, new_cy, new_side


def square_pad_geometry(cx, cy, side, image_width, image_height):
    """Pure, no image I/O. Given a FINAL square in original-image pixel
    space, returns pad amounts (px, >=0, original-image scale) and the
    source-image region that actually intersects the image."""
    left, top = cx - side / 2.0, cy - side / 2.0
    right, bottom = cx + side / 2.0, cy + side / 2.0
    pad_left = max(0.0, -left)
    pad_top = max(0.0, -top)
    pad_right = max(0.0, right - image_width)
    pad_bottom = max(0.0, bottom - image_height)
    return {
        "left": left, "top": top, "right": right, "bottom": bottom,
        "pad_left": pad_left, "pad_top": pad_top,
        "pad_right": pad_right, "pad_bottom": pad_bottom,
        "src_left": max(0.0, left), "src_top": max(0.0, top),
        "src_right": min(float(image_width), right),
        "src_bottom": min(float(image_height), bottom),
    }


def square_pad_fraction(cx, cy, side, image_width, image_height):
    """Pure. Fraction of the square's area that falls outside the image
    (i.e. would be gray-padded), in [0, 1]."""
    if side <= 0:
        return 1.0
    geom = square_pad_geometry(cx, cy, side, image_width, image_height)
    intersect_w = max(0.0, geom["src_right"] - geom["src_left"])
    intersect_h = max(0.0, geom["src_bottom"] - geom["src_top"])
    intersect_area = intersect_w * intersect_h
    total_area = side * side
    return max(0.0, min(1.0, (total_area - intersect_area) / total_area))


def crop_square_from_image(im, cx, cy, side, flip=False,
                            brightness=1.0, contrast=1.0, saturation=1.0,
                            output_size=CROP_SIZE, pad_color=IMAGENET_MEAN_255):
    """THE single shared, pixel-cropping function. Takes an ALREADY-OPEN,
    RGB-converted PIL Image (caller owns decode/lifetime -- lets callers
    decode a source image once and stamp out many crops from it), pads
    out-of-bounds regions with pad_color (never clamps center, never
    stretches), optionally mirrors, applies photometric jitter
    (brightness -> contrast -> saturation, each a no-op at 1.0) after the
    flip and before the resize, then resizes bilinear to
    output_size x output_size.

    Returns a uint8 numpy array, shape (output_size, output_size, 3), RGB, HWC.
    """
    img_w, img_h = im.size
    geom = square_pad_geometry(cx, cy, side, img_w, img_h)
    box = (
        int(round(geom["src_left"])), int(round(geom["src_top"])),
        int(round(geom["src_right"])), int(round(geom["src_bottom"])),
    )
    # guard against a fully-degenerate/zero-area intersection
    box = (box[0], box[1], max(box[0] + 1, box[2]), max(box[1] + 1, box[3]))
    sub = im.crop(box)

    canvas_side = max(1, int(round(side)))
    canvas = Image.new("RGB", (canvas_side, canvas_side), pad_color)
    paste_x = int(round(geom["pad_left"]))
    paste_y = int(round(geom["pad_top"]))
    canvas.paste(sub, (paste_x, paste_y))

    if flip:
        canvas = ImageOps.mirror(canvas)
    if brightness != 1.0:
        canvas = ImageEnhance.Brightness(canvas).enhance(brightness)
    if contrast != 1.0:
        canvas = ImageEnhance.Contrast(canvas).enhance(contrast)
    if saturation != 1.0:
        canvas = ImageEnhance.Color(canvas).enhance(saturation)

    resized = canvas.resize((output_size, output_size), Image.BILINEAR)
    return np.array(resized)


def crop_square_to_tensor(image_path, cx, cy, side, flip=False,
                           brightness=1.0, contrast=1.0, saturation=1.0,
                           output_size=CROP_SIZE, pad_color=IMAGENET_MEAN_255):
    """Convenience wrapper: opens the RAW image at image_path (never a
    resized one) and delegates to crop_square_from_image. For code that
    needs many crops from the same source image (e.g. multiple jittered
    views, or the same view rendered at several backbones' native
    resolutions), decode once with Image.open(...).convert("RGB") and call
    crop_square_from_image directly instead of this per-crop wrapper.

    Returns a uint8 numpy array, shape (output_size, output_size, 3), RGB, HWC.
    """
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        return crop_square_from_image(
            im, cx, cy, side, flip=flip,
            brightness=brightness, contrast=contrast, saturation=saturation,
            output_size=output_size, pad_color=pad_color,
        )


def crop_bbox_to_tensor(image_path, bbox, jitter_dx=0.0, jitter_dy=0.0,
                         jitter_scale=1.0, flip=False,
                         brightness=1.0, contrast=1.0, saturation=1.0,
                         context_scale=CONTEXT_SCALE, output_size=CROP_SIZE):
    """Convenience wrapper matching (image_path, bbox, jitter_params) ->
    tensor. Composes the pure helpers above with crop_square_to_tensor --
    never reimplements the pad/resize/photometric logic. Used for ad-hoc
    or inference-time cropping straight from a detector's bbox; the
    manifest-driven training path instead calls crop_square_to_tensor
    directly with the manifest's stored final square_cx/cy/side, which is
    numerically identical but avoids redundant float recomputation.
    """
    cx, cy, side = bbox_to_square(bbox, context_scale)
    cx, cy, side = apply_jitter(cx, cy, side, jitter_dx, jitter_dy, jitter_scale)
    return crop_square_to_tensor(
        image_path, cx, cy, side, flip=flip,
        brightness=brightness, contrast=contrast, saturation=saturation,
        output_size=output_size,
    )
