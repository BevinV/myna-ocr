"""The OCR callback used by vchart (shared by the evaluation and, verbatim, the pipeline hook):
make_ocr(gray, cropbox, dpi, ocr_segments) -> ocr(region_pt, rot).  cropbox = (left, bottom, right, top) in PDF user space:
the rendered image starts at the CropBox corner (x = left + px / s, y = top - py / s), path / text coordinates are user space."""
import numpy as np


TOPROW = __import__("os").environ.get("MYNA_VECCHART_GLYPHOCR", "1") == "1" and __import__("os").environ.get("MYNA_VECCHART_OCR", "0") != "1"


def make_ocr(gray, cropbox, dpi, ocr_segments):
    s = dpi / 72.0
    cl, _, _, hp = (float(v) for v in cropbox)
    H_, W_ = gray.shape[:2]

    def words(img):
        out, cs = [], []
        for sg in ocr_segments(np.ascontiguousarray(img)):
            for b, t in (sg.words or [(sg.box, sg.text)]):
                if t.strip():
                    out.append((t.strip(), [float(v) for v in b])); cs.append(float(sg.conf))
        return out, (float(np.mean(cs)) if cs else 0.0)

    def ocr(reg, rot=0):
        x0, y0, x1, y1 = reg
        c0, r0 = max(0, int((x0 - cl) * s)), max(0, int((hp - y1) * s))
        c1, r1 = min(W_, int((x1 - cl) * s)), min(H_, int((hp - y0) * s))
        if c1 - c0 < 10 or r1 - r0 < 10:
            return []
        crop = gray[r0:r1, c0:c1]
        if TOPROW and rot == 1:   # 12-21 night: keep only the first ink band under the axis (the labels), not the notes
            ink = (crop < 128).sum(axis=1) > 0
            i = 3
            while i < len(ink) and not ink[i]:
                i += 1
            j, gap = i, 0
            while j < len(ink) and gap < 8:
                gap = 0 if ink[j] else gap + 1; j += 1
            if j - i >= 8:
                crop = crop[:j]; r1 = r0 + j
        if rot == 2:   # 12-21 night: slanted (+-45 degree) labels - deskew both ways, keep the more confident reading
            return _slanted(crop, c0, r0, x0, y0, x1, y1)
        if not rot:
            w, _ = words(crop)
            return [(t, cl + (c0 + b[0]) / s, hp - (r0 + b[3]) / s, cl + (c0 + b[2]) / s, hp - (r0 + b[1]) / s) for t, b in w]
        best = None
        for k in (-1, 1):   # vertical labels read either way up: keep the more confident reading
            w, conf = words(np.rot90(crop, k))
            if w and (best is None or conf > best[2]):
                best = (k, w, conf)
        if best is None or best[2] < 0.70:   # a low-confidence rotated reading is junk, not labels
            return []
        k, w, _ = best
        cw = c1 - c0; rh = r1 - r0
        out = []
        for t, b in w:   # back to original columns; every vertical label on one shared row just under the plot
            if k == -1:   # rot90 clockwise: rotated column j <- original row; rotated row i <- original column i
                xc = c0 + (b[1] + b[3]) / 2
            else:         # rot90 counter-clockwise: rotated row i <- original column cw - 1 - i
                xc = c0 + cw - 1 - (b[1] + b[3]) / 2
            yb = (y1 - 7) if TOPROW else y0 + 0.4 * (y1 - y0)   # 12-21 night (GLYPHOCR): at the strip top = the label's end at the axis
            out.append((t, cl + (xc - 3) / s, yb, cl + (xc + 3) / s, yb + 6))
        return out

    def _slanted(crop, c0, r0, x0, y0, x1, y1):
        import cv2
        h, w = crop.shape[:2]; best = None
        for ang in (-45.0, 45.0):
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
            cs, sn = abs(M[0, 0]), abs(M[0, 1]); nw, nh = int(h * sn + w * cs) + 2, int(h * cs + w * sn) + 2
            M[0, 2] += nw / 2.0 - w / 2.0; M[1, 2] += nh / 2.0 - h / 2.0
            img = cv2.warpAffine(np.ascontiguousarray(crop), M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=int(np.median(crop)))
            ws = [(t.strip(), [float(v) for v in b]) for sg in ocr_segments(np.ascontiguousarray(img)) if float(sg.conf) >= 0.85
                  for b, t in (sg.words or [(sg.box, sg.text)]) if t.strip()]   # per segment: tick fragments read sideways are junk
            if len(ws) >= 2 and (best is None or len(ws) > len(best[1])):
                best = (M, ws, 1.0)
        if best is None:
            return []
        M, ws, _ = best; Mi = cv2.invertAffineTransform(M)
        ws = sorted(ws, key=lambda z: ((z[1][1] + z[1][3]) / 2, z[1][0]))
        labs = []   # words on one deskewed line, close together, are one label
        for t, b in ws:
            if labs:
                pt, pb = labs[-1]; hgt = max(pb[3] - pb[1], b[3] - b[1], 1.0)
                if abs((b[1] + b[3]) / 2 - (pb[1] + pb[3]) / 2) <= 0.4 * hgt and 0 <= b[0] - pb[2] <= 1.2 * hgt:
                    labs[-1] = (pt + " " + t, [pb[0], min(pb[1], b[1]), b[2], max(pb[3], b[3])]); continue
            labs.append((t, list(b)))
        out = []
        for t, b in labs:   # anchor: the reading end of the label (the end at its tick)
            ex, ey = b[2], (b[1] + b[3]) / 2.0
            px = Mi[0, 0] * ex + Mi[0, 1] * ey + Mi[0, 2]; py = Mi[1, 0] * ex + Mi[1, 1] * ey + Mi[1, 2]
            xc = c0 + px; yp = hp - (r0 + py) / s   # PDF y of the reading end (just under the axis)
            out.append((t, cl + (xc - 3) / s, yp - 3, cl + (xc + 3) / s, yp + 3))
        if out:   # one label row: every reading end on the row's median height
            ym = float(np.median([(o[2] + o[4]) / 2 for o in out]))
            out = [(t, a, ym - 3, c, ym + 3) for t, a, b, c, d in out]
        return out

    return ocr
