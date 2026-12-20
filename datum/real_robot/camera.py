"""Map upright RGB images into the two views expected by Datum."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps


def fit_shifts(measurements):
    """Median pixel offset at each height from (z_cm, seen_x, seen_y, desired_x, desired_y)."""
    samples = np.asarray(measurements, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 5 or not np.isfinite(samples).all():
        raise ValueError("expected finite rows of z_cm, seen_x, seen_y, desired_x, desired_y")
    offsets = samples[:, 3:] - samples[:, 1:3]
    return [
        [float(z), *np.median(offsets[samples[:, 0] == z], axis=0).tolist()]
        for z in np.unique(samples[:, 0])
    ]


@dataclass(frozen=True)
class Camera:
    """Crop in raw pixels. Offsets apply after resizing and mirroring."""

    crop: tuple[int, int, int]
    shifts: tuple[tuple[float, float, float], ...] = ()
    mirror: bool = True

    def __post_init__(self):
        x, y, side = self.crop
        if not all(type(v) is int for v in self.crop) or min(x, y) < 0 or side < 1:
            raise ValueError("crop needs nonnegative integer x, y and a positive side length")
        if len(self.shifts):
            table = np.asarray(self.shifts, dtype=float)
            if (
                table.shape != (len(table), 3)
                or not np.isfinite(table).all()
                or np.any(np.diff(table[:, 0]) <= 0)
            ):
                raise ValueError("expected [z_cm, dx_px, dy_px] in increasing height order")

    def frame(self, rgb, height_cm: float) -> Image.Image:
        if not np.isfinite(height_cm):
            raise ValueError("invalid tool height")
        pixels = np.asarray(rgb)
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError("expected an H x W x 3 uint8 RGB image")
        x, y, side = self.crop
        if x + side > pixels.shape[1] or y + side > pixels.shape[0]:
            raise ValueError("camera crop exceeds the image")
        image = Image.fromarray(pixels[y : y + side, x : x + side])
        method = Image.Resampling.LANCZOS if side > 512 else Image.Resampling.BICUBIC
        image = image.resize((512, 512), method)
        if self.mirror:
            image = ImageOps.mirror(image)
        if len(self.shifts) == 0:
            return image
        z, dx, dy = np.asarray(self.shifts, dtype=float).T
        # Clamp outside the measured range. Repeat edge pixels along uncovered borders.
        cols = np.arange(512) - round(np.interp(height_cm, z, dx))
        rows = np.arange(512) - round(np.interp(height_cm, z, dy))
        return Image.fromarray(np.asarray(image)[np.ix_(rows.clip(0, 511), cols.clip(0, 511))])
