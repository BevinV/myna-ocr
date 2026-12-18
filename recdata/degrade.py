"""Scan / photocopy look for a rendered page or line, geometry unchanged: lower resolution, blur, ink
spread / thinning, paper tone and uneven light, noise, speckle, bitonal, JPEG."""
import numpy as np


def degrade(g: np.ndarray, rng: np.random.Generator):
    """Scan / photocopy look, geometry unchanged (labels stay valid). -> (gray, names of the steps)."""
    import cv2
    H, W = g.shape
    f = g.astype(np.float32)
    did = []
    if rng.random() < 0.5:                       # lower resolution, scaled back
        s = rng.uniform(0.45, 0.8)
        f = cv2.resize(cv2.resize(f, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
        did.append("res")
    if rng.random() < 0.6:
        sg = rng.uniform(0.4, 1.4)
        f = cv2.GaussianBlur(f, (0, 0), sg)
        did.append("blur")
    if rng.random() < 0.4:                       # ink spread / thinning
        k = np.ones((2, 2), np.uint8)
        f = cv2.erode(f, k) if rng.random() < 0.6 else cv2.dilate(f, k)
        did.append("ink")
    if rng.random() < 0.6:                       # paper tone, faded ink, uneven light
        lo, hi = rng.uniform(0, 70), rng.uniform(190, 255)
        f = lo + f * (hi - lo) / 255.0
        if rng.random() < 0.5:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            gx, gy = rng.uniform(-1, 1, 2)
            f = f + rng.uniform(5, 35) * (gx * xx / W + gy * yy / H)
        did.append("tone")
    if rng.random() < 0.6:
        f = f + rng.normal(0, rng.uniform(3, 14), f.shape).astype(np.float32)
        did.append("noise")
    if rng.random() < 0.25:                      # speckle
        m = rng.random(f.shape) < rng.uniform(0.0005, 0.004)
        f[m] = rng.uniform(0, 90)
        did.append("speck")
    f = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.15:                      # bitonal fax / copier
        t = rng.uniform(110, 170)
        f = np.where(f < t, 0, 255).astype(np.uint8)
        did.append("bw")
    if rng.random() < 0.5:
        q = int(rng.uniform(25, 85))
        ok, enc = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            f = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
            did.append("jpg")
    return f, did


def _field(rng, H, W, cell):
    """Smooth random field in [0, 1]: noise on a coarse grid (cell px), cubic upscale."""
    import cv2
    h, w = max(2, int(H / cell) + 2), max(2, int(W / cell) + 2)
    f = cv2.resize(rng.random((h, w)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(f, 0, 1)


def degrade_hard(g: np.ndarray, rng: np.random.Generator, size: float):
    """Old-scan / tiny-print look scaled to the text (size = font size or line height in px), geometry
    unchanged: x-height brought down to a few pixels and back, blur relative to the strokes, ink bleed
    that closes counters, patchy faded or broken strokes, faint grey ink on toned paper, harsh JPEG.
    What the benchmark's old typewriter scans and tiny-text pages show and degrade() is too mild for."""
    import cv2
    H, W = g.shape
    f = g.astype(np.float32)
    did = ["hard"]
    if rng.random() < 0.5:                       # ink bleed: thicken, blur, re-threshold softly (counters fill)
        r = max(1, int(round(size * rng.uniform(0.02, 0.05))))
        f = cv2.erode(f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        did.append("bleed")
    if rng.random() < 0.5:                       # patchy fading / broken strokes
        fld = _field(rng, H, W, size * rng.uniform(0.3, 1.5))
        fade = np.clip((fld - rng.uniform(0.35, 0.7)) * rng.uniform(1.5, 3), 0, 1)
        f = f + (255 - f) * fade * rng.uniform(0.3, 0.7)
        did.append("fade")
    sg = size * rng.uniform(0.02, 0.07)          # blur relative to the text
    f = cv2.GaussianBlur(f, (0, 0), max(0.5, sg))
    did.append("blur%.2f" % (sg / max(size, 1)))
    if rng.random() < 0.7:                       # tiny print: x-height (~0.5 size) down to 4.5-9 px and back
        s = min(1.0, rng.uniform(4.5, 9.0) / max(0.5 * size, 1))
        if s < 0.95:
            interp = cv2.INTER_AREA if rng.random() < 0.7 else cv2.INTER_NEAREST
            small = cv2.resize(f, (max(2, int(W * s)), max(2, int(H * s))), interpolation=interp)
            f = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR if rng.random() < 0.7 else cv2.INTER_NEAREST)
            did.append("tiny%.2f" % s)
    lo, hi = rng.uniform(10, 110), rng.uniform(175, 245)    # faint / grey ink on toned paper
    f = lo + f * (hi - lo) / 255.0
    f = f + rng.uniform(-25, 25) * (_field(rng, H, W, max(H, W) / rng.uniform(1.5, 4)) - 0.5)
    did.append("tone")
    f = f + rng.normal(0, rng.uniform(2, 10), f.shape).astype(np.float32)
    f = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.15:
        t, _ = cv2.threshold(f, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        f = np.where(f < t + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
        did.append("bw")
    if rng.random() < 0.6:
        ok, enc = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(12, 50))])
        if ok:
            f = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
            did.append("jpg")
    return f, did
