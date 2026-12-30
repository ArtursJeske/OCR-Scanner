"""Zilās pildspalvas pieraksti: vietu numuri, figūriekavas, bultas, svītras."""
import cv2
import numpy as np


def pen_mask(img, plain=False):
    """Zilā pildspalva = 255. Marķieris un druka uz marķiera netiek ņemti.

    Divi sliekšņi: vāja tinte paliek tikai tad, ja tā turpina izteiktu tinti
    (citādi pazūd plānās domuzīmes un "1"). plain=True: bez tintes, kas iet pāri
    marķierim - drukātajām šūnām, kur marķiera tumšās malas citādi izskatās pēc tintes.
    """
    im = cv2.GaussianBlur(img, (3, 3), 0.7)
    b, g, r = [im[..., i].astype(np.int16) for i in range(3)]
    d = np.minimum(b - r, b - g)
    strong = (d > 30) & (g - r < 28) & (b < 238)
    # pildspalva pāri zilajam marķierim: sarkanais kanāls jau tumšs, izšķir zaļais
    over = (b - g > 34) & (b > 140) & (b - r > 40)
    if plain:
        over[:] = False
    strong |= over & (b - g > 50) & (b > 155)
    weak = ((d > 15) & (g - r < 24) & (b < 246)) | over | strong
    m = cv2.morphologyEx(weak.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    hits = np.bincount(cc[strong], minlength=n)
    keep = (st[:, cv2.CC_STAT_AREA] >= 18) & (hits >= 6)
    keep[0] = False
    return keep[cc].astype(np.uint8) * 255


def components(pen, x0, y0, y1):
    area = np.zeros_like(pen)
    area[y0:y1, x0:] = pen[y0:y1, x0:]
    n, cc, st, _ = cv2.connectedComponentsWithStats(area, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = [int(t) for t in st[i]]
        if a >= 18:
            comps.append(dict(ids=[i], x0=x, y0=y, x1=x + w, y1=y + h, area=a))
    return cc, comps


def _join(a, b):
    a.update(ids=a["ids"] + b["ids"], x0=min(a["x0"], b["x0"]), y0=min(a["y0"], b["y0"]),
             x1=max(a["x1"], b["x1"]), y1=max(a["y1"], b["y1"]), area=a["area"] + b["area"])


def is_dash(g, p):
    return g["y1"] - g["y0"] < 0.32 * p


def split_small_big(comps, p):
    small, big = [], []
    for g in comps:
        w, h = g["x1"] - g["x0"], g["y1"] - g["y0"]
        (small if h <= 1.48 * p and w <= 1.7 * p else big).append(dict(g))
    # viena cipara atsevišķie vilcieni ('5' jumtiņš, '4' no diviem vilcieniem)
    changed = True
    while changed:
        changed = False
        small.sort(key=lambda g: g["x0"])
        for i, a in enumerate(small):
            for j in range(len(small)):
                b = small[j]
                if a is b or is_dash(a, p):
                    continue
                ov = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
                wb, hb = b["x1"] - b["x0"], b["y1"] - b["y0"]
                vgap = max(a["y0"], b["y0"]) - min(a["y1"], b["y1"])
                tot = max(a["y1"], b["y1"]) - min(a["y0"], b["y0"])
                top = b["y1"] < a["y0"] + 0.5 * (a["y1"] - a["y0"])
                ok = ov > 0.45 * wb and vgap < 0.12 * p and tot < 1.15 * p
                # '4' kreisais āķis tieši pa kreisi no kāta, augšējā daļā
                gap = a["x0"] - b["x1"]
                hook = (-4 <= gap < 0.16 * p and 0.25 * p < hb < 0.75 * (a["y1"] - a["y0"])
                        and b["y0"] < a["y0"] + 0.35 * (a["y1"] - a["y0"]) and not is_dash(b, p)
                        and b["y1"] < a["y1"] - 0.12 * p and a["x1"] - a["x0"] < 0.45 * p
                        and b["y1"] > a["y0"] + 0.15 * p and tot < 1.3 * p)
                if (ok and (top or not is_dash(b, p))) or hook:
                    _join(a, b)
                    small.pop(j)
                    changed = True
                    break
            if changed:
                break
    return small, big


def split_stacked(cc, big, p, model):
    """Divu rindu cipari, kas saskaras vertikāli (7 virs 7), -> divi simboli."""
    keep, extra = [], []
    for g in big:
        w, h = g["x1"] - g["x0"], g["y1"] - g["y0"]
        done = False
        if 1.4 * p < h < 2.3 * p and 0.3 * p < w < 0.95 * p and len(g["ids"]) == 1:
            m = glyph_mask(cc, g)
            prof = (m > 0).sum(axis=1)
            lo, hi = int(0.35 * h), int(0.65 * h)
            for c in sorted(range(lo, hi), key=lambda y: (prof[y], abs(y - h / 2)))[:12]:
                q = [model.classify(t)[:2] for t in (m[:c], m[c:])]
                if all(d not in "1>" and s > 0.85 for d, s in q):
                    new = int(cc.max()) + 1
                    sub = cc[g["y0"] + c:g["y1"], g["x0"]:g["x1"]]
                    sub[sub == g["ids"][0]] = new
                    for i, a, b in ((g["ids"][0], 0, c), (new, c, h)):
                        xs = np.nonzero((m[a:b] > 0).any(axis=0))[0]
                        ys = np.nonzero((m[a:b] > 0).any(axis=1))[0]
                        extra.append(dict(ids=[i], x0=g["x0"] + int(xs[0]), x1=g["x0"] + int(xs[-1]) + 1,
                                          y0=g["y0"] + a + int(ys[0]), y1=g["y0"] + a + int(ys[-1]) + 1,
                                          area=int((m[a:b] > 0).sum())))
                    done = True
                    break
        if not done:
            keep.append(g)
    return keep, extra


def chains(small, p):
    """Sasaista simbolus rindiņās: katram simbolam tuvākais kaimiņš pa labi."""
    for i, g in enumerate(small):
        w, h = g["x1"] - g["x0"], g["y1"] - g["y0"]
        # aizkrāsots svītrojums numura vidū darbojas kā domuzīme
        g["scrib"] = w > 0.85 * p and h > 0.32 * p and g["area"] > 0.42 * w * h
        g["dash"], g["i"] = is_dash(g, p) or g["scrib"], i

    def link(a, b):
        gap = b["x0"] - a["x1"]
        if not -0.2 * p < gap < 1.05 * p or b["x0"] <= a["x0"]:
            return None
        ca, cb = (a["y0"] + a["y1"]) / 2, (b["y0"] + b["y1"]) / 2
        if a["dash"] and b["dash"]:
            dy = abs(ca - cb)
            return gap + 3 * dy if dy < 0.25 * p else None
        if a["dash"] or b["dash"]:
            d, o = (a, b) if a["dash"] else (b, a)
            cd = (d["y0"] + d["y1"]) / 2
            if not o["y0"] - 0.05 * p <= cd <= o["y1"] + 0.12 * p:
                return None
            return gap + 0.8 * abs(ca - cb)
        ov = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
        if ov < 0.45 * min(a["y1"] - a["y0"], b["y1"] - b["y0"]):
            return None
        return gap + 0.8 * abs(ca - cb)

    best_r, best_l = {}, {}
    for a in small:
        for b in small:
            if a is b:
                continue
            c = link(a, b)
            if c is None:
                continue
            if a["i"] not in best_r or c < best_r[a["i"]][0]:
                best_r[a["i"]] = (c, b["i"])
            if b["i"] not in best_l or c < best_l[b["i"]][0]:
                best_l[b["i"]] = (c, a["i"])
    nxt = {i: j for i, (c, j) in best_r.items() if best_l.get(j, (0, -1))[1] == i}
    starts = set(range(len(small))) - set(nxt.values())
    out = []
    for s in sorted(starts):
        ch, i = [], s
        while i is not None:
            ch.append(small[i])
            i = nxt.get(i)
        out.append(ch)
    return out


def glyph_mask(cc, g):
    return np.isin(cc[g["y0"]:g["y1"], g["x0"]:g["x1"]], g["ids"]).astype(np.uint8) * 255


# ---------------------------------------------------------------- numura nolasīšana
# Pirmā daļa -> (lielākā otrā daļa, lielākā trešā daļa). Numuri ārpus šiem
# rāmjiem netiek mainīti klusām: tie parādās kā "pārbaudīt".
PLAUKTI = {1: (18, 4), 2: (12, 4)}


def label_ok(parts):
    """Vai (d, dd, d) ir iespējama vieta noliktavā."""
    if len(parts) == 2:
        parts = [1] + list(parts)
    if len(parts) != 3 or parts[0] not in PLAUKTI:
        return False
    a, b = PLAUKTI[parts[0]]
    return 1 <= parts[1] <= a and 0 <= parts[2] <= b


def _pieces(cc, g, p):
    """Iespējamie sadalījumi: [(maskas saraksts)], pirmais = vesels simbols."""
    m = glyph_mask(cc, g)
    h, w = m.shape
    opts = [[(m, False)]]
    if w > 0.40 * p:                       # platam simbolam mēģina griezt
        narrow = w <= 0.62 * p
        prof = (m > 0).sum(axis=0).astype(float)
        lo, hi = int(0.18 * w), int(0.82 * w)
        cand = sorted(range(lo, hi), key=lambda x: prof[max(x - 1, 0):x + 2].sum())
        cuts = []
        for x in cand:
            if all(abs(x - c) > 0.10 * p for c in cuts):
                cuts.append(x)
            if len(cuts) == 6:
                break
        for x in cuts:
            parts = []
            for q in (m[:, :x], m[:, x:]):
                ys = np.nonzero(q.any(axis=1))[0]
                if len(ys) == 0:
                    parts = None
                    break
                parts.append((q[ys[0]:ys[-1] + 1], ys[-1] + 1 - ys[0] < 0.32 * p))
            if parts and (not narrow or parts[0][1] != parts[1][1]):
                opts.append(parts)          # šauram simbolam: tikai "-1" vai "1-"
        if w > 0.80 * p:                    # cipars-domuzīme-cipars vienā gabalā
            for x in sorted(cuts):
                for z in sorted(cuts):
                    if not 0.12 * p < z - x < 0.6 * p:
                        continue
                    parts = []
                    for q in (m[:, :x], m[:, x:z], m[:, z:]):
                        ys = np.nonzero(q.any(axis=1))[0]
                        if len(ys):
                            parts.append((q[ys[0]:ys[-1] + 1], ys[-1] + 1 - ys[0] < 0.32 * p))
                    if len(parts) == 3 and [d for _, d in parts] == [False, True, False]:
                        opts.append(parts)
    return opts


def read_chain(cc, ch, p, model):
    """Nolasa vienu simbolu rindiņu. Atgriež dict vai None, ja tas nav numurs."""
    digits = [g for g in ch if not g["dash"]]
    if len(digits) < 2 and not (digits and digits[0]["x1"] - digits[0]["x0"] > 0.62 * p):
        return None
    lp = lambda x: float(np.log(max(x, 1e-4)))
    # stari: (punkti, teksts, min ticamība, pirmā cipara indekss, piezīmes)
    beams = [(0.0, "", 1.0, None, ())]
    for n, g in enumerate(ch):
        new = []
        if g["dash"]:
            for s, t, c, f, nt in beams:
                if t == "" or t.endswith("-"):
                    new.append((s - (0.3 if t else 0), t, c, f, nt))
                else:
                    new.append((s, t + "-", c, f, nt))
                    new.append((s - 5.0, t, c, f, nt))
        else:
            for k, opt in enumerate(_pieces(cc, g, p)):
                pr = [None if d else model.classify(m)[2] for m, d in opt]
                if k == 0:
                    whole = float(pr[0][:10].max())
                part = [(0.0 if k == 0 else -0.7 - 3.5 * whole, "", 1.0)]
                for (m, d), q in zip(opt, pr):
                    nx = []
                    for s, t, c in part:
                        if d:
                            nx.append((s, t + "-", c))
                            continue
                        for z in np.argsort(-q[:10])[:4]:
                            nx.append((s + lp(q[z]), t + str(z), min(c, float(q[z]))))
                    part = sorted(nx, reverse=True)[:12]
                junk = lp(pr[0][10]) if k == 0 else None
                prev = ch[n - 1] if n else None
                gap = (g["x0"] - prev["x1"]) / p if prev and not prev["dash"] else None
                for s, t, c, f, nt in beams:
                    if junk is not None and t == "":     # bulta / iekavas gals priekšā
                        new.append((s + junk, "", c, None, nt))
                    for s2, t2, c2 in part:
                        if t and t[-1].isdigit() and t2[0].isdigit():
                            # divi cipari bez domuzīmes: maza sprauga = viens skaitlis
                            wide = gap is not None and gap > 0.45
                            new.append((s + s2 - (2.0 if wide else 0), t + t2, min(c, c2), f, nt))
                            new.append((s + s2 - (0.7 if wide else 5.0), t + "-" + t2,
                                        min(c, c2), f, nt + ("trūkst svītras",)))
                        elif t2[0] == "-" and (t == "" or t.endswith("-")):
                            continue
                        else:
                            new.append((s + s2, t + t2, min(c, c2), n if f is None else f, nt))
        new.sort(key=lambda b: -b[0])
        beams = new[:160]
    free = None
    good = {}
    for s, t, c, f, nt in beams:
        t = t.strip("-")
        if not t or f is None:
            continue
        if free is None:
            free = (s, t, c, f, nt)
        parts = t.split("-")
        if len(parts) in (2, 3) and all(1 <= len(q) <= 2 for q in parts) \
                and not any(len(q) == 2 and q[0] == "0" for q in parts) \
                and label_ok([int(q) for q in parts]):
            if t not in good or s > good[t][0]:
                good[t] = (s, t, c, f, nt)
    if not free:
        return None
    rank = sorted(good.values(), key=lambda b: -b[0])
    pick, valid = (rank[0], True) if rank else (free, False)
    if valid and free[0] - pick[0] > 9:
        valid, pick = False, free          # formāts neatbilst tam, kas uzrakstīts
    margin = pick[0] - rank[1][0] if valid and len(rank) > 1 else 9.0
    if any(g["scrib"] for g in ch):
        pick = pick[:4] + (pick[4] + ("svītrojums",),)
    first = ch[pick[3]]
    body = [g for g in ch[pick[3]:]]
    dg = [g for g in body if not g["dash"]]
    return dict(raw=pick[1], valid=valid, conf=pick[2], margin=margin,
                forced=valid and free[1] != pick[1], free=free[1], notes=list(dict.fromkeys(pick[4])),
                lead=ch[:pick[3]], glyphs=body,
                ids=[i for g in body for i in g["ids"]],
                x0=first["x0"], x1=max(g["x1"] for g in body),
                y0=min(g["y0"] for g in dg), y1=max(g["y1"] for g in dg))


# ---------------------------------------------------------------- numurs -> rindas
class Piece:
    """Savienotāja gabals: iekava, bulta vai svītra (viss, kas nav numurs)."""

    def __init__(self, cc, g):
        m = np.isin(cc[g["y0"]:g["y1"], g["x0"]:g["x1"]], g["ids"])
        ys, xs = np.nonzero(m)
        self.ys, self.xs = ys + g["y0"], xs + g["x0"]
        self.x0, self.x1, self.y0, self.y1 = g["x0"], g["x1"], g["y0"], g["y1"]
        self.h, self.w = self.y1 - self.y0, self.x1 - self.x0

    def band(self, a, b):
        s = (self.ys >= a) & (self.ys <= b)
        return self.xs[s], self.ys[s]

    def end(self, top):
        """Gala punkts (x, y) un vai gals ir vertikāls (pārrauta iekava, nevis āķis)."""
        s = self.ys <= self.y0 + 10 if top else self.ys >= self.y1 - 11
        return float(self.xs[s].mean()), (self.y0 if top else self.y1), np.ptp(self.xs[s]) < 14


def _spine_links(pieces, p):
    """Savieno pārrautas iekavas gabalus."""
    adj = {i: set() for i in range(len(pieces))}
    for i, a in enumerate(pieces):
        if a.h < 0.12 * p:
            continue
        ax, ay, av = a.end(False)
        for j, b in enumerate(pieces):
            if i == j or b.h < 0.12 * p or max(a.h, b.h) < 0.9 * p:
                continue
            bx, by, bv = b.end(True)
            if min(a.h, b.h) < 0.45 * p:        # mazs atlūzis pie iekavas gala
                big_v = av if a.h > b.h else bv
                near = abs(by - ay) + abs(ax - bx) < 0.55 * p
                if (big_v or near) and -0.2 * p <= by - ay < 0.4 * p \
                        and abs(ax - bx) < 0.35 * p:
                    adj[i].add(j)
                    adj[j].add(i)
                continue
            if -0.2 * p <= by - ay <= 1.1 * p and abs(ax - bx) < 0.45 * p and (
                    av and bv or (av or bv) and by - ay < 0.5 * p):
                adj[i].add(j)
                adj[j].add(i)
    return adj


def assign(cc, comps_left, labels, rows_y, p):
    """Katram numuram atrod rindas. Atgriež rindu -> numura indekss (vai None) un piezīmes."""
    pieces = [Piece(cc, g) for g in comps_left]
    adj = _spine_links(pieces, p)
    rows_y = np.asarray(rows_y, float)
    owner = {c: i for i, g in enumerate(comps_left) for c in g["ids"]}
    single, spans, groups = {}, {}, {}

    def nearest_left(x, ya, yb, skip=()):
        best = None
        for i, q in enumerate(pieces):
            if i in skip:
                continue
            xs, _ = q.band(ya, yb)
            xs = xs[xs <= x + 0.25 * p]
            if len(xs) and x - xs.max() < 2.4 * p and (best is None or xs.max() > best[1]):
                best = (i, int(xs.max()))
        return best

    for li, lb in enumerate(labels):
        yc = (lb["y0"] + lb["y1"]) / 2
        ya, yb = lb["y0"] - 0.30 * p, lb["y1"] + 0.30 * p
        hit = nearest_left(lb["x0"], ya, yb)
        if lb["lead"]:                          # rindiņā pašā priekšā jau ir svītra
            i = owner.get(lb["lead"][-1]["ids"][0])
            if i is not None:
                hit = (i, pieces[i].x1)
        lb["how"] = "bez svītras"
        if hit is None:
            single[li] = yc
            continue
        i, tipx = hit
        q = pieces[i]
        near, _ = q.band(lb["y0"], lb["y1"])
        near = near[near < lb["x0"] + 0.3 * p]
        if q.h > 0.6 * p and len(near) and near.max() > lb["x0"] - 0.22 * p:
            lb["touch"] = True
        # svītrojums / pārsvītrots numurs / svītra starp iekavu un numuru: lec pa kreisi
        if q.h < 1.4 * p:
            ex = q.x0
            ey = float(q.ys[q.xs <= q.x0 + 4].mean())
            for j, b in enumerate(pieces):
                if j == i or b.h < 0.9 * p:
                    continue
                xs, _ = b.band(ey - 0.35 * p, ey + 0.35 * p)
                wide, _ = b.band(ey - 1.1 * p, ey + 1.1 * p)
                above, _ = b.band(ey - 1.0 * p, ey - 0.4 * p)
                below, _ = b.band(ey + 0.4 * p, ey + 1.0 * p)
                if not (len(above) and len(below)):
                    continue                    # tas ir iekavas gals, nevis smaile
                if len(xs) and -0.4 * p < ex - xs.max() < 1.2 * p and xs.max() >= wide.max() - 3 \
                        and xs.max() > b.x0 + 0.25 * p:
                    i, q, tipx = j, b, int(xs.max())
                    break
        if q.h < 0.32 * p:                                     # svītra
            single[li] = float(q.ys[q.xs <= q.x0 + 5].mean())
            lb["how"] = "svītra"
            continue
        # svītra, kas šķērso iekavu (vienas rindas izņēmums lielas iekavas vidū)
        xs, ys = q.band(yc - 0.35 * p, yc + 0.35 * p)
        up, _ = q.band(yc - 1.0 * p, yc - 0.55 * p)
        dn, _ = q.band(yc + 0.55 * p, yc + 1.0 * p)
        if len(xs) and len(up) and q.h > 1.6 * p:
            spine = min(np.median(up), np.median(dn) if len(dn) else np.median(up))
            arm = min(up.min(), dn.min() if len(dn) else up.min())
            if xs.min() < min(spine - 0.17 * p, arm - 0.08 * p) and xs.max() > max(np.median(up), spine) + 0.17 * p \
                    and xs.max() - xs.min() > 0.6 * p:
                single[li] = float(ys[xs <= xs.min() + 5].mean())
                lb["how"] = "svītra pāri iekavai"
                continue
        # kreisā mala: viens punkts (slīpa svītra) vai divi zari / iekava
        left = q.ys[q.xs <= q.x0 + max(6, 0.35 * q.w)]
        if q.h < 1.3 * p and np.ptp(left) < 0.42 * p and not adj[i]:
            single[li] = float(q.ys[q.xs <= q.x0 + 5].mean())
            lb["how"] = "svītra"
            continue
        grp, todo = {i}, [i]
        while todo:
            for j in adj[todo.pop()]:
                if j not in grp:
                    grp.add(j)
                    todo.append(j)
        groups[li] = grp
        spans[li] = [min(pieces[j].y0 for j in grp), max(pieces[j].y1 for j in grp)]
        lb["how"] = "iekava"

    for lb in labels:       # "16-3", kura vieninieks saplūdis ar svītru, izskatās pēc "6-3"
        if lb.get("touch") and len(lb["raw"]) == 3:
            lb["notes"].append("pieskaras iekavai, var trūkt 1 priekšā")

    # vairāki numuri pie saaugušām iekavām: griež vietā, kur iekavas satiekas (galējais x pa kreisi)
    br = sorted(spans, key=lambda i: labels[i]["y0"])
    for a, b in zip(br, br[1:]):
        if not groups[a] & groups[b]:
            continue
        ya = int((labels[a]["y0"] + labels[a]["y1"]) / 2)
        yb = int((labels[b]["y0"] + labels[b]["y1"]) / 2)
        lm = np.full(yb - ya + 1, 10 ** 6)
        for j in groups[a] | groups[b]:
            q = pieces[j]
            s = (q.ys >= ya) & (q.ys <= yb)
            np.minimum.at(lm, q.ys[s] - ya, q.xs[s])
        cut = ya + float(np.mean(np.nonzero(lm <= lm.min() + 3)[0])) if lm.min() < 10 ** 6 else (ya + yb) / 2
        spans[a][1] = min(spans[a][1], cut)
        spans[b][0] = max(spans[b][0], cut)

    out = [None] * len(rows_y)
    notes = [[] for _ in rows_y]
    # svītras: katrai sava rinda, saglabājot secību
    sl = sorted(single, key=lambda i: single[i])
    if sl and len(rows_y):
        n, m = len(sl), len(rows_y)
        INF = 1e9
        D = np.full((n + 1, m + 1), INF)
        D[0] = 0
        take = np.zeros((n + 1, m + 1), int)
        for i in range(1, n + 1):
            for j in range(m + 1):
                D[i, j], take[i, j] = D[i - 1, j] + 3.0, 2      # numurs paliek bez rindas
                if j and D[i, j - 1] < D[i, j]:
                    D[i, j], take[i, j] = D[i, j - 1], 0
                if j:
                    d = abs(single[sl[i - 1]] - rows_y[j - 1]) / p
                    c = D[i - 1, j - 1] + d ** 1.5
                    if d < 1.1 and c < D[i, j]:
                        D[i, j], take[i, j] = c, 1
        i, j = n, m
        while i:
            if take[i, j] == 1:
                out[j - 1] = sl[i - 1]
                d = abs(single[sl[i - 1]] - rows_y[j - 1]) / p
                if d > 0.62:
                    notes[j - 1].append("vieta? (numurs starp rindām)")
                i, j = i - 1, j - 1
            elif take[i, j] == 2:
                i -= 1
            else:
                j -= 1
    for r, y in enumerate(rows_y):
        if out[r] is not None:
            continue
        c = []
        for li, (lo, hi) in spans.items():
            d = max(lo - y, y - hi)                 # <0 = iekšā
            if d < 0.36 * p:
                c.append((d / p, li))
        c.sort()
        if not c:
            continue
        out[r] = c[0][1]
        if len(c) > 1 and c[1][0] < 0 and labels[c[1][1]]["raw"] != labels[c[0][1]]["raw"]:
            notes[r].append("vieta? (robeža starp 2 numuriem)")
        elif c[0][0] > 0.24:
            notes[r].append("vieta? (iekavas mala)")
    for li, (lo, hi) in spans.items():
        labels[li]["span"] = (float(lo), float(hi))
    return out, notes


def read_page(pen, x0, y0, y1, p, rows_y, model):
    """Pilna rokraksta apstrāde. Atgriež (numuri, rinda->numurs, piezīmes)."""
    cc, comps = components(pen, x0, y0, y1)
    small, big = split_small_big(comps, p)
    big, extra = split_stacked(cc, big, p, model)
    small += extra
    labels, used = [], set()
    for ch in chains(small, p):
        lb = read_chain(cc, ch, p, model)
        if lb is None:
            continue
        if not lb["valid"] and "-" not in lb["raw"]:
            continue
        labels.append(lb)
        used |= set(lb["ids"])
    left = [g for g in small + big if not set(g["ids"]) & used]
    out, notes = assign(cc, left, labels, rows_y, p)
    return labels, out, notes


def read_quantities(pen, plain, x0, x1, rows, p, model):
    """Ar roku rakstīts daudzums pa kreisi no drukātā un pārsvītrots drukātais.

    rows: [(y, daudzuma x0, daudzuma x1)]. Atgriež {rinda: (skaitlis vai None, pārsvītrots, svītriņa)}.
    """
    area = np.zeros_like(pen)
    ys = [r[0] for r in rows]
    a, b = int(ys[0] - p), int(ys[-1] + p)
    area[a:b, x0:x1] = pen[a:b, x0:x1]
    cc, comps = components(area, x0, a, b)
    res = {}
    strike = set()
    for i, (y, q0, q1) in enumerate(rows):
        zone = plain[int(y - 0.34 * p):int(y + 0.34 * p), int(q0) - 6:int(q1)] > 0
        if zone.any(axis=0).sum() > 0.55 * (q1 - q0):
            strike.add(i)
    cand = []
    for g in comps:
        i = int(np.argmin([abs((g["y0"] + g["y1"]) / 2 - y) for y in ys]))
        if abs((g["y0"] + g["y1"]) / 2 - ys[i]) < 0.6 * p and (g["x0"] + g["x1"]) / 2 < rows[i][1] - 2 \
                and (plain[g["y0"]:g["y1"], g["x0"]:g["x1"]] > 0).sum() > 0.4 * g["area"]:
            cand.append((i, g))
    for i in set(c[0] for c in cand) | strike:
        gs = sorted((g for j, g in cand if j == i and g["y1"] - g["y0"] > 0.32 * p
                     and g["x1"] - g["x0"] < 1.1 * p), key=lambda g: g["x0"])
        dash = any(j == i and is_dash(g, p) and g["x1"] - g["x0"] > 0.2 * p for j, g in cand)
        txt, conf = "", 1.0
        for g in gs:
            best = None
            for k, opt in enumerate(_pieces(cc, g, p)):
                t, c = "", 1.0
                for m, d in opt:
                    if d:
                        c = 0.0
                        break
                    z = model.classify(m)[2]
                    t, c = t + str(int(z[:10].argmax())), min(c, float(z[:10].max()))
                c -= 0.15 * (k > 0)
                if best is None or c > best[1]:
                    best = (t, c)
            txt, conf = txt + best[0], min(conf, best[1])
        n = int(txt) if txt and conf > 0.35 else None
        if n is not None or i in strike or dash or gs:
            res[i] = (n, i in strike, dash)
    return res
