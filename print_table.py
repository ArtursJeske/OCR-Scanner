"""Drukātās tabulas nolasīšana: rindas, kodi, nosaukumi, daudzumi, piezīmes.

Pieeja: lapu iztaisno pēc tabulas galvenes līnijām, rindas atrod pēc koda un
mērvienības kolonnām, un katru šūnu nolasa atsevišķi. Kodu un daudzumu ciparu
skaitu pārbauda pret skenā redzamo simbolu skaitu.
"""
import re

import cv2
import numpy as np

# Kolonnu robežas kā daļa no tabulas galvenes rāmja platuma (0 = kreisā mala)
C_CODE = (-0.012, 0.119)
C_NAME = (0.119, 0.490)
C_UNIT = (0.5235, 0.566)   # mērvienība sākas vienmēr vienā x
C_QTY = (0.455, 0.5265)    # daudzuma cipari izlīdzināti pa labi pret mērvienību
C_NOTE = (0.566, 1.0)
INK = 88                   # drukas slieksnis vietējā kontrasta attēlā (0-255)
C_HAND = 0.548             # no šejienes pa labi meklē rokrakstu

UNITS = ["gab", "iep.", "kast", "m", "tb", "ae", "pd", "brk", "kmpl", "kmp", "kg",
         "g", "l", "ml", "pāris", "pār.", "rul", "rullis", "kompl", "kpl", "set",
         "m2", "m3", "cm", "mm", "t", "pac", "pal", "pal.", "km"]


# ---------------------------------------------------------------- lapa
def value_gray(img):
    """Gaišākais kanāls: marķieris pazūd, melnā druka paliek tumša."""
    return img.max(axis=2)


def _hlines(v):
    """Garās horizontālās līnijas: saraksts (x0, y_kreisā, x1, y_labā)."""
    H, W = v.shape
    ink = (v < 150).astype(np.uint8) * 255
    op = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, W // 40), np.uint8))
    op = cv2.dilate(op, np.ones((5, 25), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(op, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, _a = st[i]
        if w < 0.20 * W or h > 0.03 * H:
            continue
        ys, xs = np.nonzero(cc[y:y + h, x:x + w] == i)
        k = np.polyfit(xs, ys, 1)
        out.append((x, y + k[1], x + w, y + k[1] + k[0] * w))
    return out


def _merge_lines(lines):
    """Pārrautu līniju gabalus (vienā augstumā) savieno vienā līnijā."""
    out = []
    for l in sorted(lines):
        for m in out:
            k = (m[3] - m[1]) / max(m[2] - m[0], 1)
            if l[0] > m[2] - 40 and abs(m[3] + k * (l[0] - m[2]) - l[1]) < 10:
                m[2], m[3] = l[2], l[3]
                break
        else:
            out.append(list(l))
    return out


def find_frame(v):
    """Galvenes rāmis (Kods | Nosaukums | ...): x0, x1, apakšas y, slīpums."""
    H, W = v.shape
    raw = _hlines(v)
    best = None
    for a in _merge_lines(raw):
        if a[2] - a[0] < 0.80 * W:
            continue
        slope = (a[3] - a[1]) / (a[2] - a[0])
        for b in raw:
            ytop = a[1] + slope * ((b[0] + b[2]) / 2 - a[0])
            gap = (b[1] + b[3]) / 2 - ytop
            if not 0.018 * H < gap < 0.045 * H:
                continue
            side = 0                # vertikālās malas savieno abas līnijas
            for x, y in ((a[0] + 12, a[1]), (a[2] - 12, a[3])):
                x = int(x)
                s = v[int(y) + 10:int(y + gap) - 10, max(x - 25, 0):x + 25] < 160
                if s.size and s.any(axis=1).mean() > 0.8:
                    side += 1
            if side == 2 and (best is None or a[1] > best[0]):
                best = (a[1], dict(x0=a[0] + 12, x1=a[2] - 12, slope=slope,
                                   y=max(a[1], a[3]) + gap))
    return best[1] if best else None


def deskew(img, slope):
    if abs(slope) < 0.0008:
        return img
    H, W = img.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), np.degrees(np.arctan(slope)), 1.0)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- atpazīšana
class LineReader:
    """RapidOCR atpazīšanas modelis atsevišķām rindiņām (bez teksta meklēšanas)."""

    def __init__(self, ocr):
        rec = ocr.text_rec
        self.sess = rec.session
        self.chars = list(rec.postprocess_op.character)
        ok = [i for i, c in enumerate(self.chars) if c in "0123456789"]
        self.digit_ids = np.array([0] + ok)

    def _prep(self, g):
        h, w = g.shape
        nw = max(8, int(round(48 * w / h)))
        r = cv2.resize(g, (nw, 48), interpolation=cv2.INTER_AREA if h > 48
                       else cv2.INTER_CUBIC)
        return (r.astype(np.float32) / 127.5 - 1.0)

    def probs(self, crops, batch=1):       # pa vienai ir ~3x ātrāk nekā grupās
        out = [None] * len(crops)
        pre = [self._prep(c) for c in crops]
        order = np.argsort([p.shape[1] for p in pre])
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            w = max(max(pre[i].shape[1] for i in ids) + 16, 64)
            x = np.ones((len(ids), 3, 48, w), np.float32)
            for k, i in enumerate(ids):
                x[k, :, :, :pre[i].shape[1]] = pre[i]
            y = self.sess(x)[0]
            for k, i in enumerate(ids):
                out[i] = y[k]
        return out

    def _ctc(self, p, ids=None):
        if ids is not None:
            q = p[:, ids]
            k = ids[q.argmax(1)]
        else:
            k = p.argmax(1)
        txt, conf, prev = "", [], 0
        for t, c in enumerate(k):
            if c != 0 and c != prev:
                txt += self.chars[c]
                conf.append(float(p[t, c]))
            elif c != 0 and conf:
                conf[-1] = max(conf[-1], float(p[t, c]))
            prev = c
        return txt, (min(conf) if conf else 0.0)

    def text(self, crops):
        return [self._ctc(p) for p in self.probs(crops)]

    def digits(self, crops):
        return [self._ctc(p, self.digit_ids) for p in self.probs(crops)]


def glyph_vec(norm, a, b, y0, y1):
    """Viens drukāts cipars -> 32x24 vektors (normalizēts augstumā un kontrastā)."""
    g = norm[y0:y1, a:b].astype(np.float32)
    ys = np.nonzero((g > 88).any(axis=1))[0]
    out = np.zeros((32, 24), np.float32)
    if len(ys) < 6:
        return out.ravel()
    g = g[ys[0]:ys[-1] + 1]
    w = int(np.clip(round((b - a) * 30 / len(g)), 3, 24))
    x = (24 - w) // 2
    out[1:31, x:x + w] = cv2.resize(g, (w, 30), interpolation=cv2.INTER_AREA)
    return (out / max(out.max(), 1)).ravel()


class PrintedDigits:
    """Mazs tīkls drukātajiem cipariem: neatkarīgs otrais lasījums."""

    def __init__(self, path):
        d = np.load(path)
        self.p = [d[k].astype(np.float32) for k in ("W0", "b0", "W1", "b1")]

    def read(self, vecs):
        W0, b0, W1, b1 = self.p
        z = np.maximum(np.asarray(vecs) @ W0 + b0, 0) @ W1 + b1
        e = np.exp(z - z.max(axis=1, keepdims=True))
        e /= e.sum(axis=1, keepdims=True)
        return e.argmax(axis=1), e.max(axis=1)


# ---------------------------------------------------------------- rindas
def bands(mask, min_h, max_h):
    """Teksta rindiņas (y0, y1) kolonnas maskā."""
    prof = (mask > 0).sum(axis=1)
    on = prof >= 2
    out, s = [], None
    for y, o in enumerate(np.append(on, False)):
        if o and s is None:
            s = y
        elif not o and s is not None:
            if out and s - out[-1][1] <= 3:
                out[-1][1] = y
            else:
                out.append([s, y])
            s = None
    res = []
    for a, b in out:
        if b - a < min_h:
            continue
        k = max(1, int(round((b - a) / (1.6 * max_h)))) if b - a > 1.5 * max_h else 1
        if k == 1:
            res.append((a, b))
        else:                       # saplūdušas rindiņas dalām tukšākajās vietās
            cuts = [a]
            for i in range(1, k):
                c = a + (b - a) * i // k
                w = max_h // 2
                lo = max(cuts[-1] + min_h, c - w)
                hi = max(lo + 1, min(b - min_h, c + w))
                cuts.append(lo + int(np.argmin(prof[lo:hi])))
            cuts.append(b)
            res += list(zip(cuts, cuts[1:]))
    return res


def drop_specks(mask, min_area=14):
    n, cc, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = st[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[cc].astype(np.uint8) * 255


def real_strokes(pen, size=20):
    """Tikai īsti pildspalvas vilcieni; sīkie zilie punktiņi uz marķiera ir druka."""
    n, cc, st, _ = cv2.connectedComponentsWithStats(pen, connectivity=8)
    big = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    keep = (big >= size) & (st[:, cv2.CC_STAT_AREA] >= 90)
    keep[0] = False
    return keep[cc].astype(np.uint8) * 255


def glyph_boxes(mask):
    """Simbolu x-posmi (kolonnu projekcija)."""
    on = np.append((mask > 0).any(axis=0), False)
    out, s = [], None
    for x, o in enumerate(on):
        if o and s is None:
            s = x
        elif not o and s is not None:
            out.append((s, x))
            s = None
    return out


def fit_unit(t):
    """Mērvienību pielīdzina zināmajām (gat, ga, cgab -> gab)."""
    t = re.sub(r"[^a-zāēīūščžģķļņ0-9.]", "", t.lower()).strip(". ") if t else ""
    if not t:
        return "", False
    if t.rstrip(".") in ("iep", "lep", "1ep", "tep"):
        return "iep.", True
    for u in UNITS:
        if t.rstrip(".") == u.rstrip("."):
            return u, True

    def dist(a, b):
        d = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            prev, d[0] = d[0], i
            for j, cb in enumerate(b, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
        return d[-1]
    if t.startswith("km") and len(t) >= 3:
        return "kmpl", True
    best = min(["gab", "iep.", "kast", "brk", "kmpl"], key=lambda u: dist(t, u))
    if len(t) >= 2 and dist(t, best) <= (1 if len(t) < 4 else 2):
        return best, True
    return t, False


# ---------------------------------------------------------------- tabula
class Table:
    """Vienas (iztaisnotas) lapas drukātā tabula."""

    def __init__(self, img, frame, pen, reader, printed=None):
        self.printed = printed
        self.v = value_gray(img)
        pen = real_strokes(pen)
        self.f, self.pen, self.rd = frame, pen, reader
        H, W = self.v.shape
        self.H = H
        self.fw = frame["x1"] - frame["x0"]
        pen[:, :int(frame["x0"] + 0.128 * self.fw)] = 0     # koda kolonnā raksta tikai ķeksīšus
        self.y0 = int(frame["y"]) + 8
        ends = [min(l[1], l[3]) for l in _merge_lines(_hlines(self.v))
                if l[2] - l[0] > 0.8 * W and min(l[1], l[3]) > self.y0 + 40]
        self.y1 = int(min(ends)) - 6 if ends else H
        # vietējais kontrasts: vienādi uztver druku uz balta, dzeltena un zila fona
        bg = cv2.morphologyEx(self.v, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
        bg = cv2.blur(bg, (15, 15)).astype(np.float32)
        self.norm = np.clip((bg - self.v) * 255 / np.maximum(bg - 45, 60), 0, 255).astype(np.uint8)
        self.ink = (self.norm > INK).astype(np.uint8) * 255
        self.ink[pen > 0] = 0
        # atpazīšanai: kontrasts izstiepts, pildspalva aizkrāsota balta
        g = np.clip((self.v.astype(np.float32) - 60) * 255 / 150, 0, 255).astype(np.uint8)
        g[cv2.dilate(pen, np.ones((3, 3), np.uint8)) > 0] = 255
        self.gray = g
        self.gray_raw = np.clip((self.v.astype(np.float32) - 60) * 255 / 110, 0, 255).astype(np.uint8)

    def X(self, r):
        return int(np.clip(self.f["x0"] + r * self.fw, 0, self.v.shape[1] - 1))

    def col(self, c, lo=None, hi=None):
        x0, x1 = self.X(c[0]), self.X(c[1])
        lo = self.y0 if lo is None else lo
        hi = self.y1 if hi is None else hi
        m = drop_specks(self.ink[lo:hi, x0:x1].copy())
        return m, x0, lo

    def lines(self, c, min_h=15):
        m, x0, lo = self.col(c)
        out = []
        for a, b in bands(m, min_h, 42):
            xs = np.nonzero((m[a:b] > 0).any(axis=0))[0]
            out.append(dict(y0=a + lo, y1=b + lo, x0=x0 + int(xs[0]),
                            x1=x0 + int(xs[-1]) + 1))
        return out

    def crop(self, x0, x1, y0, y1, pad=5):
        c = self.gray[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad]
        return cv2.copyMakeBorder(c, 2, 2, 6, 6, cv2.BORDER_CONSTANT, value=255)

    # -- rindas
    def _name_x(self):
        """Nosaukumu kolonnas sākums (precīzi izlīdzināts pa kreisi)."""
        a, b = self.X(0.112), self.X(0.150)
        xs = [l["x0"] for l in self.lines((0.122, C_NAME[1]), 12) if l["x1"] - l["x0"] > 30]
        xs = [x for x in xs if a < x < b]
        return int(np.median(xs)) if xs else self.X(0.1315)

    def rows(self):
        nx = self._name_x()
        self.name_x = nx
        rel = (nx - self.f["x0"]) / self.fw
        self.c_code = (C_CODE[0], rel - 4.0 / self.fw)
        self.c_name = (rel - 6.0 / self.fw, C_NAME[1])
        code = [l for l in self.lines(self.c_code) if l["x1"] - l["x0"] > 25]
        unit = [l for l in self.lines(C_UNIT) if l["x1"] - l["x0"] > 12]
        yc = lambda l: (l["y0"] + l["y1"]) / 2
        ys = sorted([yc(l) for l in code])
        d = np.diff(ys)
        self.pitch = float(np.median(d[d < 75])) if (d < 75).any() else 48.0
        rows = [dict(code=l, unit=None, y=yc(l)) for l in code]
        for u in unit:
            best = min(rows, key=lambda r: abs(r["y"] - yc(u)), default=None)
            if best and abs(best["y"] - yc(u)) < 0.45 * self.pitch and best["unit"] is None:
                best["unit"] = u
            else:
                rows.append(dict(code=None, unit=u, y=yc(u)))
        rows.sort(key=lambda r: r["y"])
        for r in rows:
            r["flags"] = []
            h = 14
            r["y0"], r["y1"] = int(r["y"] - h), int(r["y"] + h)
        return rows

    # -- šūnas
    def _qty_split(self, r):
        """x starp daudzuma pēdējo ciparu un mērvienības pirmo burtu."""
        mid = self.X(0.5250)
        a, b = mid - 60, mid + 45
        on = (drop_specks(self.ink[r["y0"]:r["y1"], a:b].copy(), 10) > 0).any(axis=0)
        gaps, s = [], None
        for x, o in enumerate(on):
            if not o and s is None:
                s = x
            elif o and s is not None:
                gaps.append((s, x))
                s = None
        gaps = [(p, q) for p, q in gaps if q - p >= 4 and p > 0]
        if not gaps:
            return mid
        p, q = min(gaps, key=lambda g: abs((g[0] + g[1]) / 2 + a - mid) - 1.5 * min(g[1] - g[0], 14))
        return a + (p + q) // 2

    def _digit_glyphs(self, x0, x1, y0, y1, level=None):
        if level is None:
            m = self.ink[y0:y1, x0:x1].copy()
        else:
            m = (self.norm[y0:y1, x0:x1] > level).astype(np.uint8) * 255
            m[self.pen[y0:y1, x0:x1] > 0] = 0
        m = drop_specks(m, 10)
        out = []
        for a, b in glyph_boxes(m):
            # pārrauta cipara gabali (blāva druka)
            if out and a - out[-1][1] <= 4 and b - out[-1][0] <= 19 and \
                    min(b - a, out[-1][1] - out[-1][0]) < 10:
                out[-1] = (out[-1][0], b)
            else:
                out.append((a, b))
        res = []
        for a, b in out:
            ys = np.nonzero((m[:, a:b] > 0).any(axis=1))[0]
            if ys[-1] - ys[0] >= 14:        # cipari ir ~28 px augsti
                res.append((a + x0, b + x0))
        return res

    def _second(self, gl, y0, y1):
        """Otrais lasījums: (cipari, mazākā ticamība, ticamības)."""
        if self.printed is None or not gl:
            return "", 0.0, []
        k, c = self.printed.read([glyph_vec(self.norm, a, b, y0, y1) for a, b in gl])
        return "".join(map(str, k)), float(c.min()), [float(x) for x in c]

    def _recount(self, dig, x0, x1, y0, y1):
        """Ja ciparu skaits nesakrīt, mēģina citu slieksni; der tikai pilnīga sakritība."""
        for level in (70, 110, 56, 135):
            gl = self._digit_glyphs(x0, x1, y0, y1, level)
            if len(gl) == len(dig) and self._second(gl, y0, y1)[0] == dig:
                return gl
        return None

    @staticmethod
    def _fuse(first, fs, second, conf):
        """Apvieno abus lasījumus. Atgriež (cipari, vai bija domstarpības)."""
        if not second or len(first) != len(second) or first == second:
            return first, False
        out, diff = "", False
        for a, b, c in zip(first, second, conf):
            if a != b and (c > 0.95 or c > fs):
                out, diff = out + b, True
            else:
                out += a
                diff |= a != b and c > 0.6
        return out, diff

    def read(self):
        rows = self.rows()
        if not rows:
            return [], []
        for r in rows:                  # koda malas pēc cipariem, ne pēc putekļiem un svītriņām
            c = r["code"]
            if c is None:
                continue
            gl = self._digit_glyphs(c["x0"], c["x1"], c["y0"], c["y1"])
            while len(gl) > 1 and gl[-1][0] - gl[-2][1] > 34:
                gl.pop()
                c["x1"] = gl[-1][1]
            while len(gl) > 4 and gl[1][0] - gl[0][1] > 34:
                gl.pop(0)
                c["x0"] = gl[0][0] - 2
            c["gl"] = gl
        jobs = []                       # (veids, rinda, izgriezums)
        for r in rows:
            c = r["code"] or dict(x0=self.X(0.002), x1=self.X(self.c_code[1]),
                                  y0=r["y0"], y1=r["y1"])
            jobs.append(("code", r, self.crop(c["x0"], c["x1"], c["y0"], c["y1"])))
            # daudzums: cipari pa kreisi no mērvienības, līdz pirmajai lielajai atstarpei
            split = self._qty_split(r)
            r["split"] = split
            gl = self._digit_glyphs(self.X(C_QTY[0]), split, r["y0"], r["y1"])
            grp = []
            for a, b in reversed(gl):
                lim = 16 if grp else 40
                right = grp[-1][0] if grp else split
                if right - b > lim:
                    break
                grp.append((a, b))
            r["qty_gl"] = grp[::-1]
            # pa kreisi palikusi druka = iespējams, pazaudēts cipars
            if grp:
                a0 = grp[-1][0]
                rest = self.ink[r["y0"]:r["y1"], a0 - 24:a0 - 2] > 0
                r["qty_rest"] = int(rest.sum()) > 25
            qx0 = grp[-1][0] if grp else self.X(C_QTY[0] + 0.03)
            r["qty_x0"], r["qty_x1"] = qx0, self.X(C_UNIT[1])
            jobs.append(("qty", r, self.crop(qx0, split - 3, r["y0"] - 1, r["y1"] + 1)))
            jobs.append(("unit", r, self.crop(split + 3, self.X(C_UNIT[1]),
                                              r["y0"], r["y1"] + 8)))
        lead = dict(names=[])
        for l in self.lines(self.c_name, 12):
            own = [r for r in rows if r["y"] <= (l["y0"] + l["y1"]) / 2 + 0.4 * self.pitch]
            tgt = own[-1] if own else lead
            last = tgt.get("last_y", tgt.get("y", l["y1"]))
            if own and l["y0"] - last > 1.6 * self.pitch:
                continue                # teksts zem tabulas
            tgt["last_y"] = l["y1"]
            # nosaukums nedrīkst ietvert daudzuma ciparus
            x1 = l["x1"]
            if own and l["y0"] < tgt["y1"]:
                x1 = min(x1, tgt["qty_x0"] - 6)
            jobs.append(("name", tgt, self.crop(l["x0"], x1, l["y0"], l["y1"], 4)))
        for l in self.lines(C_NOTE, 16):
            y = (l["y0"] + l["y1"]) / 2
            r = min(rows, key=lambda r: abs(r["y"] - y))
            if abs(r["y"] - y) > 0.5 * self.pitch:
                continue
            m, x0, lo = self.col(C_NOTE, l["y0"], l["y1"])
            seg = []
            for a, b in glyph_boxes(m):
                if seg and a - seg[-1][1] < 40:
                    seg[-1][1] = b
                else:
                    seg.append([a, b])
            for a, b in seg:
                if b - a > 25:
                    jobs.append(("note", r, self.crop(a + x0, b + x0, l["y0"], l["y1"], 4)))
        P = self.rd.probs([j[2] for j in jobs])
        ids = self.rd.digit_ids
        # ja šūnu šķērso pildspalva vai rezultāts ir vājš, mēģina ar neaizkrāsotu attēlu
        redo = []
        for i, (kind, r, _c) in enumerate(jobs):
            if kind in ("code", "qty"):
                t, s = self.rd._ctc(P[i], ids)
                gl = r["qty_gl"] if kind == "qty" else None
                if s < 0.80 or (gl is not None and len(gl) != len(t)):
                    redo.append(i)
        if redo:
            keep, self.gray = self.gray, self.gray_raw
            alt = []
            for i in redo:
                kind, r, _c = jobs[i]
                c = r["code"] or dict(x0=self.X(0.002), x1=self.X(self.c_code[1]), y0=r["y0"], y1=r["y1"])
                if kind == "code":
                    alt.append(self.crop(c["x0"], c["x1"], c["y0"], c["y1"], 7))
                else:
                    alt.append(self.crop(r["qty_x0"], r["split"] - 3, r["y0"] - 3, r["y1"] + 3, 7))
            self.gray = keep
            for i, p in zip(redo, self.rd.probs(alt)):
                if self.rd._ctc(p, ids)[1] > self.rd._ctc(P[i], ids)[1]:
                    P[i] = p
        for (kind, r, _c), p in zip(jobs, P):
            t, s = self.rd._ctc(p)
            if kind == "code":
                r["code_any"], r["code_dig"] = (t, s), self.rd._ctc(p, ids)
            elif kind == "qty":
                r["qty_any"], r["qty_dig"] = (t, s), self.rd._ctc(p, ids)
            elif kind == "unit":
                r["unit_any"] = (t, s)
            elif kind == "name":
                r.setdefault("names", []).append(t.strip())
            else:
                r.setdefault("notes", []).append((t.strip(), s))
        self._finish(rows)
        return rows, lead["names"]

    def _finish(self, rows):
        # ciparu solis (visi cipari fontā ir vienāda platuma)
        dist = []
        for r in rows:
            r["code_gl"] = r["code"]["gl"] if r["code"] else []
            c = [(a + b) / 2 for a, b in r["code_gl"]]
            dist += list(np.diff(c))
        dist = np.array([d for d in dist if 8 < d < 21])
        adv = float(np.median(dist)) if len(dist) else 15.0
        self.adv = adv
        for r in rows:
            self._code(r, adv)
            self._qty(r, adv)
            u, ok = fit_unit(r["unit_any"][0])
            r["unit"] = u
            if not ok:
                r["flags"].append("mērvienība?")
            r["nos"] = " ".join(t for t in r.get("names", []) if t)
            notes = [t for t, s in r.get("notes", []) if s > 0.5 and len(t) > 1]
            notes = [re.sub(r"^[lIi|]\s*(iep|kast)", r"1 \1", t) for t in notes]
            r["piez"] = " ".join(re.sub(r"(\d)\s*[il1]ep\.?$", r"\1 iep.", t) for t in notes)

    @staticmethod
    def _count(gl, adv):
        return sum(max(1, int(round((b - a + 2) / adv))) for a, b in gl)

    def _code(self, r, adv):
        any_t, any_s = r["code_any"]
        dig, ds = r["code_dig"]
        raw = re.sub(r"[^0-9A-Za-z*./-]", "", any_t)
        r["kods_score"] = ds
        if r["code"] is None and len(dig) < 4:
            r["kods"] = ""
            r["flags"].append("kods nav nolasīts")
            return
        if self.name_x - r["code"]["x1"] < 7 if r["code"] else False:
            r["flags"].append("kods? (aizsedz nosaukums)")
        gl = r["code_gl"]
        cs = [(a + b) / 2 for a, b in gl]
        if re.match(r"^.?1[.]?7[tT][xX]", raw):          # skrūvju kodi s17tx-4.5*17
            r["kods"] = "s17tx" + re.sub(r"^.{2,5}?[xX]", "", raw)
            if any_s < 0.55 or not re.match(r"^s17tx-\d(\.\d)?\*\d{2,3}$", r["kods"]):
                r["flags"].append("kods? (ar burtiem)")
            return
        letters = [c for c in raw if c.isalpha() and c not in "OoIlSBZ"]
        if letters:
            body = raw.rstrip("./-*")
            if len(gl) == len(body):                       # piem. 4455N 15 37
                out = body[0]
                for i in range(1, len(body)):
                    wide = not (body[i].isdigit() and body[i - 1].isdigit())
                    sp = (gl[i][0] - gl[i - 1][1] > 0.40 * adv) if wide else cs[i] - cs[i - 1] > 1.32 * adv
                    out += (" " if sp else "") + body[i]
                r["kods"] = out
            else:
                r["kods"] = any_t.strip()
            if len(gl) != len(body) or any_s < 0.55 or not re.match(r"^\d{4}[A-Z]( \d+)*$", r["kods"]):
                r["flags"].append("kods? (ar burtiem)")
            return
        c = r["code"]
        if c and dig and len(gl) != len(dig):
            alt = self._recount(dig, c["x0"] - 3, c["x1"] + 3, c["y0"], c["y1"])
            if alt:
                gl = alt
                cs = [(a + b) / 2 for a, b in gl]
        sec, sc, conf = self._second(gl, c["y0"], c["y1"]) if c else ("", 0, [])
        if len(gl) != len(dig):
            r["flags"].append("kods? (ciparu skaits)")
            if sc > 0.80 and len(gl) >= 5:
                dig = sec                                   # katrs cipars nolasīts atsevišķi
            else:
                r["kods"] = re.sub(r"\s+", " ", re.sub(r"[^0-9 ]", "", any_t)).strip() or dig
                return
        else:
            dig, diff = self._fuse(dig, ds, sec, conf)
            if diff:
                r["flags"].append("kods? (divi lasījumi atšķiras)")
        out = dig[0] if dig else ""
        for i in range(1, len(dig)):
            out += (" " if cs[i] - cs[i - 1] > 1.32 * adv else "") + dig[i]
        tok = out.split(" ")
        while len(tok) > 1 and len(tok[0]) < 4 and len(tok[0] + tok[1]) <= 4:
            tok = [tok[0] + tok[1]] + tok[2:]               # "5 600 5" -> "5600 5"
        r["kods"] = out = " ".join(tok)
        if len(tok[0]) != 4 or len(out) < 5:                # visi kodi sākas ar 4 cipariem
            r["flags"].append("kods? (neparasts formāts)")
        if ds < 0.55 and sc < 0.9:
            r["flags"].append(f"kods? (ticamība {ds:.0%})")

    def _qty(self, r, adv):
        dig, ds = r["qty_dig"]
        gl = r["qty_gl"]
        if dig and len(gl) != len(dig):
            alt = self._recount(dig, r["qty_x0"] - 4, r["split"], r["y0"], r["y1"])
            gl = alt or gl
        sec, sc, conf = self._second(gl, r["y0"], r["y1"])
        r["qty_score"] = ds
        sure = False
        if len(gl) == len(dig):
            dig, diff = self._fuse(dig, ds, sec, conf)
            sure = not diff and (ds >= 0.55 or sc > 0.9)
        elif sc > 0.85:
            dig = sec
        if r.get("qty_rest"):
            sure = False
        r["qty"] = int(dig) if dig else None
        if not sure:
            r["flags"].append("daudzums?")
