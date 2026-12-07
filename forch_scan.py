#!/usr/bin/env python3
"""
Pasūtījumu skenu nolasītājs -> Excel.

No skenētām pasūtījuma lapām (PDF vai attēli) nolasa:
  * drukāto kodu, nosaukumu, daudzumu, mērvienību, piezīmes;
  * ar zilu pildspalvu rakstīto vietas numuru (piem. 2-3-2), ņemot vērā
    figūriekavas / bultas / svītras, kas numuru attiecina uz vairākām rindām;
  * ar roku labotu daudzumu (ja tāds ir).
Numuriem ar tikai 2 daļām priekšā pieliek "1-" (13-3 -> 1-13-3).

Darbojas pilnībā lokāli (RapidOCR + OpenCV), bez interneta un bez Claude.

Lietošana:
    python forch_scan.py skens1.pdf skens2.pdf -o rezultats.xlsx
    python forch_scan.py mape_ar_skeniem/ -o rezultats.xlsx
    python forch_scan.py mape/ -o rez.xlsx --debug debug_mape/   (pārbaudes attēli)
"""
import argparse
import io
import re
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import pymupdf as fitz
except ImportError:  # vecākas versijas
    import fitz

from rapidocr_onnxruntime import RapidOCR

sys.path.insert(0, str(Path(__file__).resolve().parent))
from digits_common import DigitModel  # noqa: E402
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

DPI = 300
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

_ocr = None


def ocr_engine():
    global _ocr
    if _ocr is None:
        _ocr = RapidOCR()
    return _ocr


# ----------------------------------------------------------------------------
# Ievade
# ----------------------------------------------------------------------------
def iter_pages(paths):
    """Atgriež (faila_nosaukums, lapas_nr, BGR attēls) katrai lapai."""
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files += sorted(f for f in p.iterdir()
                            if f.suffix.lower() in IMG_EXT | {".pdf"})
        else:
            files.append(p)
    for f in files:
        if f.suffix.lower() == ".pdf":
            doc = fitz.open(f)
            for i, page in enumerate(doc):
                pix = page.get_pixmap(dpi=DPI)
                img = np.frombuffer(pix.samples, np.uint8).reshape(
                    pix.height, pix.width, pix.n)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR if pix.n == 3
                                   else cv2.COLOR_RGBA2BGR)
                yield f.name, i + 1, img
        else:
            img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"  ! Nevar atvērt {f}", file=sys.stderr)
                continue
            # attēli ar citu izšķirtspēju -> pielīdzinām ~A4 @300dpi platumam
            scale = 2480 / img.shape[1]
            if abs(scale - 1) > 0.15:
                img = cv2.resize(img, None, fx=scale, fy=scale,
                                 interpolation=cv2.INTER_CUBIC)
            yield f.name, 1, img


# ----------------------------------------------------------------------------
# Krāsu atdalīšana
# ----------------------------------------------------------------------------
def split_inks(img):
    """pen = zilā pildspalva (255 = tinte); print_img = tīrs drukas attēls."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    pen = ((h >= 105) & (h <= 140) & (s > 38) & (v < 240)).astype(np.uint8) * 255
    pen = cv2.morphologyEx(pen, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(pen, connectivity=8)
    small = np.where(st[:, cv2.CC_STAT_AREA] < 10)[0]
    pen[np.isin(cc, small[small > 0])] = 0
    # druka: tumšs pēc maksimālā kanāla (marķieris un zilā pildspalva kļūst gaiši)
    pen_big = cv2.dilate(pen, np.ones((5, 5), np.uint8))
    dark = (v < 160) & (pen_big == 0)
    print_img = np.where(dark, 0, 255).astype(np.uint8)
    g = v.copy()
    g[pen_big > 0] = 255
    print_gray = np.clip((g.astype(np.float32) - 60) * 255 / 140, 0, 255).astype(np.uint8)
    return pen, print_img, print_gray


def run_ocr(gray_or_bgr, **kw):
    img = gray_or_bgr
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    res, _ = ocr_engine()(img, **kw)
    out = []
    for box, txt, sc in res or []:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        out.append(dict(x0=min(xs), x1=max(xs), y0=min(ys), y1=max(ys),
                        txt=txt, score=float(sc)))
    return out


# ----------------------------------------------------------------------------
# Drukātā tabula
# ----------------------------------------------------------------------------
CODE_RE = re.compile(r"^[0-9OoIl|.,\- ]{7,}$")


def fix_digits(s):
    return (s.replace("O", "0").replace("o", "0").replace("I", "1")
             .replace("l", "1").replace("|", "1"))


def code_with_spaces(print_img, b):
    """Kodu cipari + atstarpes pēc reālajām atstarpēm skenā."""
    t = re.sub(r"[^0-9 ]", "", fix_digits(b["txt"])).strip()
    if " " in t and len(t.replace(" ", "")) >= 7:
        return re.sub(r" +", " ", t)
    digits = t.replace(" ", "")
    x0, x1 = int(b["x0"]) - 4, int(b["x1"]) + 4
    y0, y1 = int(b["y0"]), int(b["y1"])
    crop = 255 - print_img[max(y0, 0):y1, max(x0, 0):x1]
    cols = crop.sum(axis=0) > 0
    h = y1 - y0
    # tukšo kolonnu posmi
    runs, start = [], None
    for i, c in enumerate(cols):
        if not c and start is None:
            start = i
        if c and start is not None:
            runs.append((start, i))
            start = None
    ink = np.where(cols)[0]
    if len(ink) == 0 or not digits:
        return digits
    first, last = ink[0], ink[-1]
    gaps = [(a, b2) for a, b2 in runs if a > first and b2 <= last
            and (b2 - a) >= 0.33 * h]
    if not gaps:
        return digits
    # sadalām ciparus proporcionāli pēc pozīcijas
    width = last - first
    cut_pos = [((a + b2) / 2 - first) / width for a, b2 in gaps]
    n = len(digits)
    parts, prev = [], 0
    for c in cut_pos:
        k = int(round(c * n))
        if prev < k < n:
            parts.append(digits[prev:k])
            prev = k
    parts.append(digits[prev:])
    return " ".join(parts)


def find_layout(boxes, W, prev_layout):
    lay = dict(prev_layout) if prev_layout else None
    hdr = {}
    for b in boxes:
        t = b["txt"].lower().replace(" ", "")
        if t.startswith("kods"):
            hdr["kods"] = b
        elif t.startswith("nosaukums"):
            hdr["nos"] = b
        elif t.startswith("daudzums"):
            hdr["daudz"] = b
        elif t.startswith(("merv", "mērv")):
            hdr["merv"] = b
        elif t.startswith(("piezimes", "piezīmes")) and b["x0"] > W * 0.5:
            hdr["piez"] = b
    if "kods" in hdr and "daudz" in hdr:
        lay = dict(
            header_y=hdr["kods"]["y1"],
            name_x=(hdr["nos"]["x0"] - 320) if "nos" in hdr else W * 0.16,
            qty_x0=hdr["daudz"]["x0"] - 40,
            qty_x1=(hdr["merv"]["x1"] + 60) if "merv" in hdr else hdr["daudz"]["x1"] + 220,
            piez_x=(hdr["piez"]["x0"] - 650) if "piez" in hdr else W * 0.55,
        )
    if lay is None:  # noklusējums (A4, kā paraugā)
        lay = dict(header_y=0, name_x=W * 0.16, qty_x0=W * 0.43,
                   qty_x1=W * 0.58, piez_x=W * 0.55)
    else:
        lay = dict(lay)
        if "kods" not in hdr:
            lay["header_y"] = 0
    return lay


QTY_RE = re.compile(r"(\d+)\s*([A-Za-zāēīūšžčņļķģĀĒĪŪŠŽČŅĻĶĢ.]*)")


def build_rows(boxes, print_img, print_gray, lay):
    W = print_img.shape[1]
    hy = lay["header_y"]
    body = [b for b in boxes if b["y0"] > hy - 5]
    codes = [b for b in body if b["x1"] < lay["name_x"] + 40 and b["x0"] < W * 0.12
             and CODE_RE.match(b["txt"].strip())
             and len(re.sub(r"\D", "", fix_digits(b["txt"]))) >= 7]
    codes.sort(key=lambda b: b["y0"])
    rows = []
    if not codes:
        return [], 50
    for b in codes:
        yc = (b["y0"] + b["y1"]) / 2
        rows.append(dict(y=yc, y0=b["y0"], y1=b["y1"],
                         kods=code_with_spaces(print_img, b),
                         kods_score=b["score"], nos=[], qty=None, unit="",
                         piez=[], flags=[]))
    pitch = np.median(np.diff([r["y"] for r in rows])) if len(rows) > 1 else 50
    for r in rows:
        nd = len(re.sub(r"\D", "", r["kods"]))
        if nd not in (8, 9) or r["kods_score"] < 0.75:
            r["flags"].append("kods?")

    def owner_row(yc):
        """Rinda, kurai pieder teksts (ieskaitot pārnesto 2. rindiņu)."""
        best = None
        for r in rows:
            if r["y0"] - 0.35 * pitch <= yc:
                best = r
        return best

    qboxes = [b for b in body if lay["qty_x0"] <= (b["x0"] + b["x1"]) / 2 <= lay["qty_x1"]
              and re.match(r"^[0-9Iil|]{1,5}\s*[A-Za-z]", b["txt"].strip())]
    qcol = [b["x1"] for b in qboxes]
    # drošības tīkls: daudzums bez koda -> mēģinām kodu nolasīt vēlreiz
    for qb in qboxes:
        qy = (qb["y0"] + qb["y1"]) / 2
        if any(abs(r["y"] - qy) < 0.45 * pitch for r in rows):
            continue
        if qy < rows[0]["y0"] - pitch or qy > rows[-1]["y1"] + pitch:
            continue
        y0, y1 = int(max(qy - 0.6 * pitch, 0)), int(qy + 0.6 * pitch)
        crop = print_gray[y0:y1, 0:int(lay["name_x"] + 10)]
        crop = cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        crop = cv2.copyMakeBorder(crop, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        rec = [b for b in run_ocr(crop)
               if len(re.sub(r"\D", "", fix_digits(b["txt"]))) >= 7]
        if rec:
            rb = dict(rec[0])
            kods = re.sub(r" +", " ", re.sub(r"[^0-9 ]", "", fix_digits(rb["txt"]))).strip()
            flag = "kods? (nolasīts atkārtoti)"
        else:
            kods = ""
            flag = "kods nav nolasīts"
        rows.append(dict(y=qy, y0=qy - 15, y1=qy + 15, kods=kods, kods_score=0.0,
                         nos=[], qty=None, unit="", piez=[], flags=[flag]))
    rows.sort(key=lambda r: r["y"])
    qty_right = float(np.median(qcol)) if qcol else lay["qty_x1"] - 60
    for b in body:
        if b in codes:
            continue
        yc = (b["y0"] + b["y1"]) / 2
        if yc < rows[0]["y0"] - 0.4 * pitch or yc > rows[-1]["y1"] + 1.6 * pitch:
            continue
        r = owner_row(yc)
        if r is None:
            continue
        xc = (b["x0"] + b["x1"]) / 2
        if lay["name_x"] <= b["x0"] < lay["qty_x0"] and b["x1"] >= qty_right - 30:
            # OCR apvienoja nosaukumu ar daudzumu
            m = re.match(r"^(.*?)\s*([0-9Iil|]{1,5})\s*([A-Za-z.]{1,6})\s*$", b["txt"])
            if m and r["qty"] is None:
                r["nos"].append(m.group(1))
                r["qty"] = int(fix_digits(m.group(2)).replace("i", "1"))
                r["unit"] = m.group(3)
                r["qty_x1"] = b["x1"]
                r["qty_x0"] = b["x1"] - 140
            else:
                r["nos"].append(b["txt"])
        elif lay["name_x"] <= b["x0"] < lay["qty_x0"]:
            r["nos"].append(b["txt"])
        elif lay["qty_x0"] <= xc <= lay["qty_x1"]:
            tq = b["txt"].replace(" ", "")
            tq = re.sub(r"^[Iil|]", "1", tq)
            m = QTY_RE.search(tq)
            if m and r["qty"] is None:
                r["qty"] = int(m.group(1))
                r["unit"] = m.group(2)
                r["qty_x1"] = b["x1"]
                r["qty_x0"] = b["x0"]
            elif m is None and r["qty"] is not None and not r["unit"]:
                r["unit"] = b["txt"]
                r["qty_x1"] = b["x1"]
        elif xc > lay["qty_x1"]:
            r["piez"].append(b["txt"])
    for r in rows:
        r["nos"] = " ".join(r["nos"])
        r["piez"] = re.sub(r"^[Il|1]\s*[it]?ep\.?", "1 iep.", " ".join(r["piez"]))
        r["piez"] = re.sub(r"^(\d)\s*iep\.?", r"\1 iep.", r["piez"])
        if r["qty"] is None:
            r["flags"].append("daudzums?")
    return rows, pitch


# ----------------------------------------------------------------------------
# Ar roku rakstītais
# ----------------------------------------------------------------------------
LABEL_RE = re.compile(r"^\d{1,2}(-\d{1,2}){1,2}$")
_model = None


def digit_model():
    global _model
    if _model is None:
        _model = DigitModel(Path(__file__).with_name("digits_model.npz"))
    return _model


def finalize_label(t):
    """2 daļas -> priekšā 1-  (13-3 -> 1-13-3)."""
    if LABEL_RE.match(t) and t.count("-") == 1:
        return "1-" + t
    return t


def pen_glyphs(area, pitch):
    """Sadala zilo tinti: mazi glifi (cipari, svītras) un lielie savienotāji."""
    n, cc, st, _ = cv2.connectedComponentsWithStats(area, connectivity=8)
    comps = []
    for c in range(1, n):
        x, y, w, h, a = st[c]
        if a < 12:
            continue
        comps.append(dict(ids=[c], x0=x, y0=y, x1=x + w, y1=y + h))
    lim_h, lim_w = 1.15 * pitch, 1.2 * pitch
    small = [g for g in comps if g["y1"] - g["y0"] <= lim_h and g["x1"] - g["x0"] <= lim_w]
    big = [g for g in comps if not (g["y1"] - g["y0"] <= lim_h and g["x1"] - g["x0"] <= lim_w)]
    dash_h = 0.30 * pitch

    def isdash(g):
        return (g["y1"] - g["y0"]) < dash_h

    # apvienojam viena cipara daļas (piem. '4' no 2 vilcieniem)
    small.sort(key=lambda g: g["x0"])
    merged = True
    while merged:
        merged = False
        for i in range(len(small)):
            for j in range(i + 1, len(small)):
                a, b = small[i], small[j]
                ov = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
                vgap = max(a["y0"], b["y0"]) - min(a["y1"], b["y1"])
                mw = min(a["x1"] - a["x0"], b["x1"] - b["x0"])
                tot_h = max(a["y1"], b["y1"]) - min(a["y0"], b["y0"])
                if (ov > 0.4 * mw and vgap < 0.25 * pitch and not (isdash(a) and isdash(b))
                        and tot_h < lim_h):
                    a.update(ids=a["ids"] + b["ids"], x0=min(a["x0"], b["x0"]),
                             y0=min(a["y0"], b["y0"]), x1=max(a["x1"], b["x1"]),
                             y1=max(a["y1"], b["y1"]))
                    small.pop(j)
                    merged = True
                    break
            if merged:
                break
    for g in small:
        g["dash"] = isdash(g)
    # īss vilciens blakus ciparam (piem. '4' no 2 atsevišķiem vilcieniem)
    hs = [g["y1"] - g["y0"] for g in small if not g["dash"]]
    if hs:
        med = float(np.median(hs))
        changed = True
        while changed:
            changed = False
            for g in small:
                h = g["y1"] - g["y0"]
                if g["dash"] or h >= 0.62 * med:
                    continue
                best = None
                for o in small:
                    if o is g or o["dash"]:
                        continue
                    gap = o["x0"] - g["x1"]  # īsais vilciens pa kreisi
                    vov = min(o["y1"], g["y1"]) - max(o["y0"], g["y0"])
                    gyc = (g["y0"] + g["y1"]) / 2
                    upper = gyc < o["y0"] + 0.45 * (o["y1"] - o["y0"])
                    if -3 <= gap < 0.25 * pitch and vov > 0.5 * h and upper:
                        if best is None or gap < best[0]:
                            best = (gap, o)
                if best:
                    o = best[1]
                    o.update(ids=o["ids"] + g["ids"], x0=min(o["x0"], g["x0"]),
                             y0=min(o["y0"], g["y0"]), x1=max(o["x1"], g["x1"]),
                             y1=max(o["y1"], g["y1"]))
                    small.remove(g)
                    changed = True
                    break
    return cc, small, big


def cluster_lines(glyphs, pitch):
    """Glifus sagrupē horizontālās rindiņās (viens numurs = viena grupa)."""
    gs = sorted(glyphs, key=lambda g: g["x0"])
    clusters = []
    for g in gs:
        yc = (g["y0"] + g["y1"]) / 2
        best = None
        for cl in clusters:
            last = cl[-1]
            cyc = np.mean([(q["y0"] + q["y1"]) / 2 for q in cl if not q["dash"]] or
                          [(q["y0"] + q["y1"]) / 2 for q in cl])
            gap = g["x0"] - last["x1"]
            if abs(yc - cyc) < 0.45 * pitch and -5 < gap < 1.3 * pitch:
                if best is None or gap < best[0]:
                    best = (gap, cl)
        if best:
            best[1].append(g)
        else:
            clusters.append([g])
    return clusters


def read_cluster(cc, cl, pitch):
    """Nolasa vienu numuru no glifu grupas. Atgriež dict vai None."""
    model = digit_model()
    digits = [g for g in cl if not g["dash"]]
    if not digits:
        return None
    med_h = np.median([g["y1"] - g["y0"] for g in digits])
    seq = []
    for g in cl:
        if g["dash"]:
            seq.append(("-", 1.0, g))
            continue
        m = np.isin(cc[g["y0"]:g["y1"], g["x0"]:g["x1"]], g["ids"]).astype(np.uint8) * 255
        ch, p, probs = model.classify(m)
        if ch == ">" or (g["y1"] - g["y0"]) > 1.25 * med_h:
            seq.append((">", p, g))
        else:
            seq.append((ch, p, g))
    # noņemam bultas / svītras sākumā un beigās
    while seq and seq[0][0] in "->":
        seq.pop(0)
    while seq and seq[-1][0] in "->":
        seq.pop()
    if not seq:
        return None
    seq = [s for s in seq if s[0] != ">"]
    txt, confs, notes = "", [], []
    prev = None
    for ch, p, g in seq:
        if prev is not None and ch != "-" and prev[0] != "-":
            gap = g["x0"] - prev[2]["x1"]
            if gap > 0.55 * med_h:  # trūkst svītras ("2-10 2")
                txt += "-"
                notes.append("pieņemta svītra")
        if ch == "-" and txt.endswith("-"):
            continue
        txt += ch
        if ch != "-":
            confs.append(p)
        prev = (ch, p, g)
    ids = [i for g in cl for i in g["ids"]]
    return dict(
        dx0=min(g["x0"] for g in digits),
        raw=txt, value=finalize_label(txt), conf=float(min(confs)) if confs else 0.0,
        valid=bool(LABEL_RE.match(txt)), notes=notes, ids=ids,
        x0=min(g["x0"] for g in cl), x1=max(g["x1"] for g in cl),
        y0=min(g["y0"] for g in digits), y1=max(g["y1"] for g in digits))


def find_handwriting(pen, lay, rows, pitch):
    H, W = pen.shape
    y_lo = int(max(rows[0]["y0"] - pitch, 0))
    y_hi = int(min(rows[-1]["y1"] + 2 * pitch, H))
    xs = int(lay["hand_x"])
    area = np.zeros_like(pen)
    area[y_lo:y_hi, xs:] = pen[y_lo:y_hi, xs:]
    cc, small, big = pen_glyphs(area, pitch)
    labels = []
    for cl in cluster_lines(small, pitch):
        lb = read_cluster(cc, cl, pitch)
        if lb and any(ch.isdigit() for ch in lb["raw"]):
            labels.append(lb)
    # ar roku labots daudzums (daudzuma kolonnā)
    fix_area = np.zeros_like(pen)
    fx0 = int(lay["qty_x0"] - 200)
    fix_area[y_lo:y_hi, fx0:xs] = pen[y_lo:y_hi, fx0:xs]
    fcc, fsmall, _ = pen_glyphs(fix_area, pitch)
    fixes = []
    for cl in cluster_lines([g for g in fsmall if not g["dash"]], pitch):
        lb = read_cluster(fcc, cl, pitch)
        if lb and lb["raw"].replace("-", "").isdigit():
            fixes.append(lb)
    return labels, fixes, cc


def assign_labels(rows, pitch, cc, labels):
    """Katrai rindai piešķir numuru, sekojot iekavām / bultām / svītrām."""
    H, W = cc.shape
    label_ids = set(i for lb in labels for i in lb["ids"])
    n = int(cc.max()) + 1
    # komponenšu pikseļi
    comp_pix = {}
    ys_all, xs_all = np.nonzero(cc)
    order = np.argsort(cc[ys_all, xs_all], kind="stable")
    ids_sorted = cc[ys_all, xs_all][order]
    bounds = np.searchsorted(ids_sorted, np.arange(n + 1))
    for c in range(1, n):
        if c in label_ids:
            continue
        sl = order[bounds[c]:bounds[c + 1]]
        if len(sl) < 12:
            continue
        comp_pix[c] = (ys_all[sl], xs_all[sl])

    # 1) savienotājs piesaistās numuram, ja tas beidzas tieši pa kreisi no numura
    attach = {c: set() for c in comp_pix}
    for li, lb in enumerate(labels):
        band0, band1 = lb["y0"] - 0.25 * pitch, lb["y1"] + 0.25 * pitch
        lx0 = lb["dx0"]
        for c, (ys, xs) in comp_pix.items():
            sel = (ys >= band0) & (ys <= band1)
            if not sel.any():
                continue
            mx = xs[sel].max()
            if lx0 - 1.2 * pitch <= mx <= lb["x1"]:
                attach[c].add(li)
    # 2) ķēdes: savienotājs, kas pieskaras piesaistītam savienotājam
    near = max(6, int(0.25 * pitch))
    kernel = np.ones((2 * near + 1, 2 * near + 1), np.uint8)
    changed = True
    while changed:
        changed = False
        for c, ls in attach.items():
            if not ls:
                continue
            ys, xs = comp_pix[c]
            y0, y1 = max(ys.min() - near, 0), min(ys.max() + near + 1, H)
            x0, x1 = max(xs.min() - near, 0), min(xs.max() + near + 1, W)
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            m[ys - y0, xs - x0] = 1
            dil = cv2.dilate(m, kernel)
            sub = cc[y0:y1, x0:x1]
            for c2 in np.unique(sub[(dil > 0) & (sub > 0)]):
                c2 = int(c2)
                if c2 in attach and not attach[c2] >= ls and c2 not in label_ids:
                    attach[c2] |= ls
                    changed = True

    # 3) apgabali; kopīgās komponentes dalām pa y pie iekavu galiem
    spans = [[float(lb["y0"]), float(lb["y1"])] for lb in labels]
    for c, ls in attach.items():
        if not ls:
            continue
        ys, xs = comp_pix[c]
        ls = sorted(ls, key=lambda i: (labels[i]["y0"] + labels[i]["y1"]) / 2)
        lo_c, hi_c = float(ys.min()), float(ys.max())
        cuts = []
        if len(ls) > 1:
            leftmost = np.full(H, 10 ** 9)
            np.minimum.at(leftmost, ys, xs)
            for a, b in zip(ls, ls[1:]):
                ya = (labels[a]["y0"] + labels[a]["y1"]) / 2
                yb = (labels[b]["y0"] + labels[b]["y1"]) / 2
                seg = leftmost[int(ya):int(yb)]
                if len(seg) == 0 or seg.min() >= 10 ** 9:
                    cut = (ya + yb) / 2
                else:
                    idx = np.where(seg <= seg.min() + 3)[0]
                    cut = int(ya) + float(np.mean(idx))
                cuts.append(cut)
        edges = [lo_c] + cuts + [hi_c]
        for k, li in enumerate(ls):
            spans[li][0] = min(spans[li][0], edges[k])
            spans[li][1] = max(spans[li][1], edges[k + 1])
        # ja kopīga, kaimiņu apgabalus apgriežam pie griezuma
        for k in range(len(cuts)):
            a, b = ls[k], ls[k + 1]
            spans[a][1] = min(spans[a][1], cuts[k])
            spans[b][0] = max(spans[b][0], cuts[k])

    for r in rows:
        r["cands"] = []
    for li, lb in enumerate(labels):
        lo, hi = spans[li]
        lb["span"] = (lo, hi)
        hit = [r for r in rows if lo - 0.30 * pitch <= r["y"] <= hi + 0.30 * pitch]
        if not hit:
            yc = (lb["y0"] + lb["y1"]) / 2
            r = min(rows, key=lambda r: abs(r["y"] - yc))
            if abs(r["y"] - yc) < 1.0 * pitch:
                hit = [r]
        for r in hit:
            inside = max(lo - r["y"], r["y"] - hi, -min(r["y"] - lo, hi - r["y"]))
            r["cands"].append((inside, li))
    for r in rows:
        if not r["cands"]:
            r["label_idx"] = None
            continue
        r["cands"].sort()
        r["label_idx"] = r["cands"][0][1]
        if len(r["cands"]) > 1 and r["cands"][1][0] - r["cands"][0][0] < 0.15 * pitch:
            r["flags"].append("vieta? (robeža starp 2 numuriem)")


# ----------------------------------------------------------------------------
# Galvenā apstrāde
# ----------------------------------------------------------------------------
def process_page(img, prev_layout, debug_path=None):
    H, W = img.shape[:2]
    pen, print_img, print_gray = split_inks(img)
    boxes = run_ocr(print_gray)
    lay = find_layout(boxes, W, prev_layout)
    order = ""
    for b in boxes:
        m = re.search(r"Nr\.?\s*:?\s*(TR-?\s*\d+\w*)", b["txt"].replace(" ", ""), re.I)
        if m:
            order = m.group(1)
            break
    rows, pitch = build_rows(boxes, print_img, print_gray, lay)
    if not rows:
        return [], lay, order
    # rokraksta zona sākas aiz drukātās mērvienības
    qx = [r["qty_x1"] for r in rows if r.get("qty_x1")]
    lay["hand_x"] = (float(np.median(qx)) - 60) if qx else lay["qty_x1"] - 120
    labels, fixes, cc = find_handwriting(pen, lay, rows, pitch)
    for lb in labels:
        pad = 8
        y0, y1 = max(lb["y0"] - pad, 0), lb["y1"] + pad
        x0, x1 = max(lb["x0"] - pad, 0), lb["x1"] + pad
        lb["crop"] = pen[y0:y1, x0:x1].copy()
    if labels:
        assign_labels(rows, pitch, cc, labels)
    else:
        for r in rows:
            r["label_idx"] = None

    # ar roku labots daudzums
    for fb in fixes:
        yc = (fb["y0"] + fb["y1"]) / 2
        r = min(rows, key=lambda r: abs(r["y"] - yc))
        if abs(r["y"] - yc) < 0.7 * pitch:
            d = re.sub(r"\D", "", fb["raw"])
            if d:
                r["qty_hand"] = int(d)
                r["flags"].append("daudzums labots ar roku")

    for r in rows:
        li = r.get("label_idx")
        if li is None:
            r["vieta"] = ""
            r["vieta_raw"] = ""
            r["crop"] = None
            r["flags"].append("nav numura")
            continue
        lb = labels[li]
        r["vieta"] = lb["value"]
        r["vieta_raw"] = lb["raw"]
        r["crop"] = lb["crop"]
        if not lb["valid"]:
            r["flags"].append("numurs nesalasāms")
        elif lb["conf"] < 0.80:
            r["flags"].append(f"numurs? (ticamība {lb['conf']:.0%})")
        if lb["notes"]:
            r["flags"].append("numurs? (" + ", ".join(lb["notes"]) + ")")

    if debug_path:
        dbg = img.copy()
        colors = [(0, 0, 255), (0, 160, 0), (255, 0, 0), (0, 140, 255),
                  (160, 0, 160), (0, 160, 160)]
        for li, lb in enumerate(labels):
            col = colors[li % len(colors)]
            cv2.rectangle(dbg, (int(lb["x0"]), int(lb["y0"])),
                          (int(lb["x1"]), int(lb["y1"])), col, 3)
            cv2.putText(dbg, lb["value"], (int(lb["x1"]) + 10, int(lb["y0"]) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)
            for r in rows:
                if r.get("label_idx") == li:
                    cv2.line(dbg, (20, int(r["y"]) + 14), (int(lay["hand_x"]), int(r["y"]) + 14), col, 2)
                    cv2.putText(dbg, lb["value"], (int(lay["qty_x0"]) - 180, int(r["y"]) + 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        for r in rows:
            if r["flags"]:
                cv2.circle(dbg, (12, int(r["y"])), 10, (0, 255, 255), -1)
        cv2.imwrite(str(debug_path), dbg)
    return rows, lay, order


def write_excel(all_rows, out, with_images=True):
    wb = Workbook()
    ws = wb.active
    ws.title = "Pasūtījumi"
    cols = ["Kods", "Vieta", "Daudzums", "Mērv.", "Labotais daudzums (ar roku)",
            "Nosaukums", "Piezīmes", "Pārbaudīt", "Rokraksts",
            "Fails", "Lapa", "Pasūtījums", "Nolasīts (bez 1-)"]
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDEBF7")
        c.alignment = Alignment(wrap_text=True, vertical="center")
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for i, r in enumerate(all_rows, start=2):
        ws.append([r["kods"], r["vieta"], r["qty"], r["unit"], r.get("qty_hand"),
                   r["nos"], r["piez"], "; ".join(r["flags"]), None,
                   r["file"], r["page"], r["order"], r["vieta_raw"]])
        if r["flags"]:
            for c in ws[i]:
                c.fill = yellow
        if with_images and r.get("crop") is not None and r["crop"].size:
            crop = 255 - r["crop"]
            sc = min(36 / max(crop.shape[0], 1), 1.0)
            small = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".png", small)
            if ok:
                ws.add_image(XLImage(io.BytesIO(buf.tobytes())), f"I{i}")
        ws.row_dimensions[i].height = 30
    widths = [14, 10, 10, 7, 12, 50, 14, 34, 22, 22, 6, 14, 12]
    for k, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(k)].width = w
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(vertical="center", wrap_text=(c.column in (6, 8)))
    wb.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ievade", nargs="+", help="PDF/attēlu faili vai mapes")
    ap.add_argument("-o", "--out", default="pasutijumi.xlsx", help="Excel fails")
    ap.add_argument("--debug", help="mape pārbaudes attēliem (iezīmētas grupas)")
    ap.add_argument("--bez-attēliem", dest="noimg", action="store_true",
                    help="neievietot rokraksta izgriezumus Excel failā")
    a = ap.parse_args()

    if a.debug:
        Path(a.debug).mkdir(parents=True, exist_ok=True)
    all_rows, lay = [], None
    for fname, pno, img in iter_pages(a.ievade):
        dbg = Path(a.debug) / f"{Path(fname).stem}_lapa{pno}.jpg" if a.debug else None
        rows, lay, order = process_page(img, lay, dbg)
        flagged = sum(1 for r in rows if r["flags"])
        print(f"{fname} lapa {pno}: {len(rows)} rindas, pārbaudāmas {flagged}")
        for r in rows:
            r.update(file=fname, page=pno, order=order)
        all_rows += rows
    write_excel(all_rows, a.out, with_images=not a.noimg)
    print(f"Saglabāts: {a.out}  ({len(all_rows)} rindas)")


if __name__ == "__main__":
    main()
