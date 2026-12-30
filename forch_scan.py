#!/usr/bin/env python3
"""
Pasūtījumu skenu nolasītājs -> Excel.

No skenētām pasūtījuma lapām (PDF vai attēli) nolasa:
  * drukāto kodu, nosaukumu, daudzumu, mērvienību, piezīmes;
  * ar zilu pildspalvu rakstīto vietas numuru (piem. 2-3-2), ņemot vērā
    figūriekavas / bultas / svītras, kas numuru attiecina uz vairākām rindām;
  * ar roku labotu daudzumu (ja tāds ir).
Drukāto tabulu apstrādā print_table.py, pildspalvas pierakstus - handwriting.py.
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

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from rapidocr_onnxruntime import RapidOCR

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import handwriting as hw  # noqa: E402
import print_table as pt  # noqa: E402
from digits_common import DigitModel  # noqa: E402

DPI = 300
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

_ocr = _reader = _model = _printed = None


def ocr_engine():
    global _ocr
    if _ocr is None:
        _ocr = RapidOCR()
    return _ocr


def load_models():
    global _reader, _model, _printed
    if _reader is None:
        _reader = pt.LineReader(ocr_engine())
        _printed = pt.PrintedDigits(HERE / "printed_model.npz")
    if _model is None:
        _model = DigitModel(HERE / "digits_model.npz")
    return _reader, _printed, _model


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
                if abs(2480 / img.shape[1] - 1) > 0.03:     # moduļi rēķina A4 @300dpi pikseļos
                    s = 2480 / img.shape[1]
                    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
                yield f.name, i + 1, img
        else:
            img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"  ! Nevar atvērt {f}", file=sys.stderr)
                continue
            # attēli ar citu izšķirtspēju -> pielīdzinām ~A4 @300dpi platumam
            scale = 2480 / img.shape[1]
            if scale > 1.2:
                print(f"  ! {f.name}: zema izšķirtspēja (~{300 / scale:.0f} dpi), iespējamas kļūdas. "
                      "Skenē ar 300 dpi.", file=sys.stderr)
            if abs(scale - 1) > 0.03:
                img = cv2.resize(img, None, fx=scale, fy=scale,
                                 interpolation=cv2.INTER_CUBIC)
            yield f.name, 1, img


# ----------------------------------------------------------------------------
# Lapas apstrāde
# ----------------------------------------------------------------------------
def finalize_label(t):
    """2 daļas -> priekšā 1-  (13-3 -> 1-13-3)."""
    return "1-" + t if re.match(r"^\d{1,2}-\d{1,2}$", t) else t


def prepare(img, prev_frame):
    """Iztaisno lapu un atrod tabulas galveni. Atgriež (attēls, rāmis, vai atrasta)."""
    f = pt.find_frame(pt.value_gray(img))
    if f is None or f["y"] > 0.6 * img.shape[0]:    # varbūt lapa ieskenēta otrādi
        turned = cv2.rotate(img, cv2.ROTATE_180)
        g = pt.find_frame(pt.value_gray(turned))
        if g is not None:
            img, f = turned, g
    if f is None:
        H, W = img.shape[:2]
        f = dict(prev_frame) if prev_frame else dict(x0=0.045 * W, x1=0.953 * W)
        f.update(slope=0.0, y=0.02 * H)
        return img, f, False
    img = pt.deskew(img, f["slope"])
    return img, pt.find_frame(pt.value_gray(img)) or f, True


def read_order(img, frame):
    """Pasūtījuma numurs no 1. lapas galvas (TR-001072es)."""
    y = int(frame["y"])
    if y < 0.12 * img.shape[0]:
        return ""
    res, _ = ocr_engine()(img[:y])
    for _box, txt, _s in res or []:
        m = re.search(r"Nr\.?:?(TR-?\d+\w*)", txt.replace(" ", ""), re.I)
        if m:
            return m.group(1)
    return ""


def process_page(img, prev_frame, debug_path=None):
    """Atgriež (rindas, rāmis, pasūtījuma nr., iepriekšējās lapas nosaukuma turpinājums)."""
    reader, printed, model = load_models()
    img, frame, found = prepare(img, prev_frame)
    order = read_order(img, frame) if found else ""
    pen = hw.pen_mask(img)
    table = pt.Table(img, frame, hw.pen_mask(img, plain=True), reader, printed)
    rows, lead = table.read()
    if not rows:
        return [], frame, order, []
    p = table.pitch
    ys = [r["y"] for r in rows]
    y_end = int(min(table.y1, ys[-1] + 1.6 * p))
    labels, owner, notes = hw.read_page(pen, table.X(pt.C_HAND), table.y0, y_end, p, ys, model)
    fixes = hw.read_quantities(pen, table.pen, table.X(0.36), table.X(pt.C_HAND),
                               [(r["y"], r["qty_x0"], r["split"]) for r in rows], p, model)

    for lb in labels:
        y0, y1 = max(lb["y0"] - 8, 0), lb["y1"] + 8
        x0, x1 = max(lb["x0"] - 8, 0), lb["x1"] + 8
        lb["crop"] = pen[y0:y1, x0:x1].copy()
        lb["value"] = finalize_label(lb["raw"])

    for i, r in enumerate(rows):
        fl = r["flags"]
        if not found:
            fl.append("tabulas galvene nav atrasta")
        if i in fixes:
            n, strike, dash = fixes[i]
            if n is not None:
                r["qty_hand"] = n
                fl.append("daudzums labots ar roku")
            elif strike:
                fl.append("daudzums pārsvītrots")
            elif dash:
                fl.append("svītriņa pie daudzuma")
            else:
                fl.append("pieraksts pie daudzuma")
        li = owner[i]
        r["label_idx"] = li
        if li is None:
            r.update(vieta="", vieta_raw="", crop=None)
            fl.append("nav numura")
            continue
        lb = labels[li]
        r.update(vieta=lb["value"], vieta_raw=lb["raw"], crop=lb["crop"])
        if not lb["valid"]:
            fl.append("numurs nesalasāms")
        elif lb["conf"] < 0.75 or lb["margin"] < 2 or lb["forced"]:
            fl.append(f"numurs? (ticamība {min(lb['conf'], 0.74):.0%})")
        if lb["notes"]:
            fl.append("numurs? (" + ", ".join(lb["notes"]) + ")")
        fl += notes[i]

    if debug_path:
        draw_debug(img, table, rows, labels, debug_path)
    return rows, frame, order, lead


def draw_debug(img, table, rows, labels, path):
    dbg = img.copy()
    colors = [(0, 0, 255), (0, 160, 0), (255, 0, 0), (0, 140, 255), (160, 0, 160), (0, 160, 160)]
    xh, xq = table.X(pt.C_HAND), table.X(0.40)
    for li, lb in enumerate(sorted(range(len(labels)), key=lambda i: labels[i]["y0"])):
        col, lab = colors[li % len(colors)], labels[lb]
        cv2.rectangle(dbg, (lab["x0"] - 4, lab["y0"] - 4), (lab["x1"] + 4, lab["y1"] + 4), col, 3)
        cv2.putText(dbg, lab["value"], (lab["x1"] + 14, lab["y1"]), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)
        for r in rows:
            if r["label_idx"] == lb:
                y = int(r["y"])
                cv2.line(dbg, (20, y + 18), (xh, y + 18), col, 2)
                cv2.putText(dbg, lab["value"], (xq, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    for r in rows:
        if r["flags"]:
            cv2.circle(dbg, (12, int(r["y"])), 10, (0, 200, 255), -1)
    ok, buf = cv2.imencode(".jpg", dbg, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok:
        Path(path).write_bytes(buf.tobytes())       # strādā arī ar garumzīmēm ceļā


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
    try:
        wb.save(out)
    except PermissionError:                         # fails ir atvērts Excel
        p = Path(out)
        for n in range(2, 100):
            alt = p.with_name(f"{p.stem}_{n}{p.suffix}")
            try:
                wb.save(alt)
            except PermissionError:
                continue
            print(f"! {p.name} ir atvērts Excel, tāpēc saglabāju kā {alt.name}")
            return str(alt)
        raise
    return str(out)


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
    all_rows, frame, order = [], None, ""
    for fname, pno, img in iter_pages(a.ievade):
        dbg = Path(a.debug) / f"{Path(fname).stem}_lapa{pno}.jpg" if a.debug else None
        rows, frame, new_order, lead = process_page(img, frame, dbg)
        order = new_order or order                  # numurs ir tikai pasūtījuma 1. lapā
        if lead and all_rows and not new_order:     # nosaukums turpinās no iepriekšējās lapas
            all_rows[-1]["nos"] += " " + " ".join(lead)
        flagged = sum(1 for r in rows if r["flags"])
        print(f"{fname} lapa {pno}: {len(rows)} rindas, pārbaudāmas {flagged}", flush=True)
        if not rows:
            print(f"  !!! {fname} lapa {pno}: NAV NOLASĪTA NEVIENA RINDA - pārbaudi skenu", flush=True)
        for r in rows:
            r.update(file=fname, page=pno, order=order)
        all_rows += rows
    if not all_rows:
        print("Nav nolasīta neviena rinda. Vai mapē ir skeni (PDF/JPG/PNG)?")
        return
    saved = write_excel(all_rows, a.out, with_images=not a.noimg)
    print(f"Saglabāts: {saved}  ({len(all_rows)} rindas, "
          f"pārbaudāmas {sum(1 for r in all_rows if r['flags'])})")


if __name__ == "__main__":
    main()
