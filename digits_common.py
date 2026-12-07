"""Kopīgas funkcijas ciparu atpazīšanai (apmācībai un lietošanai)."""
import cv2
import numpy as np

CLASSES = list("0123456789") + [">"]
SIZE = 28
BOX = 20

_hog = cv2.HOGDescriptor((28, 28), (14, 14), (7, 7), (7, 7), 9)


def normalize_glyph(mask):
    """mask: 2D uint8, tinte=255. Atgriež 28x28 float32 [0,1]."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return np.zeros((SIZE, SIZE), np.float32)
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    s = BOX / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    r = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
    out = np.zeros((SIZE, SIZE), np.float32)
    y0 = (SIZE - nh) // 2
    x0 = (SIZE - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    out = cv2.GaussianBlur(out, (3, 3), 0.6)
    mx = out.max()
    if mx > 0:
        out /= mx
    return out


def features(norm28, aspect):
    """HOG + samazināti pikseļi + malu attiecība (h/w)."""
    u8 = (norm28 * 255).astype(np.uint8)
    hog = _hog.compute(u8).ravel()
    small = cv2.resize(norm28, (14, 14), interpolation=cv2.INTER_AREA).ravel()
    asp = np.array([np.log(aspect)], np.float32)
    return np.concatenate([hog, small, asp * 2]).astype(np.float32)


def glyph_features(mask):
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        aspect = 1.0
    else:
        aspect = (ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1)
    aspect = float(np.clip(aspect, 0.2, 12))
    return features(normalize_glyph(mask), aspect)


class DigitModel:
    """Mazs neironu tīkls (numpy), svari no digits_model.npz."""

    def __init__(self, path):
        d = np.load(path)
        self.mu = d["mu"]
        self.sd = d["sd"]
        self.W = [d[f"W{i}"] for i in range(int(d["nl"]))]
        self.b = [d[f"b{i}"] for i in range(int(d["nl"]))]

    def predict_proba(self, X):
        h = (np.atleast_2d(X) - self.mu) / self.sd
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0)
        h -= h.max(axis=1, keepdims=True)
        e = np.exp(h)
        return e / e.sum(axis=1, keepdims=True)

    def classify(self, mask):
        p = self.predict_proba(glyph_features(mask))[0]
        k = int(np.argmax(p))
        return CLASSES[k], float(p[k]), p
