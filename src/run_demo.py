"""Toy illustration on synthetic data.

Constrained beam search over a Semantic ID (SID) trie, and a per-request check
built from the prefixes that beam search prunes.

Inspired by Chaudhari, Speculative Decoding for Semantic-ID-Based Generative
Recommendations (arXiv:2611.32855). This is NOT an implementation of that
paper's method. It only illustrates the problem it discusses (beam search can
miss true top-K items, more so for flatter models, with no signal) and the
simple fact that a prefix probability upper-bounds every item under it.

All numbers (catalog size, codebook, temperatures, widths) are this toy's own.

Dependencies: none beyond the Python 3 standard library. All computation uses
the standard library with fixed seeds, so results.json is identical on every
machine. If matplotlib is installed it is used for the figure; otherwise a
built-in minimal PNG renderer draws an equivalent (greyscale) figure.

Run from the repo root:  python3 src/run_demo.py
"""
import heapq
import json
import math
import os
import random
import struct
import zlib

try:  # optional, only for a nicer figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:  # pragma: no cover - environment dependent
    HAVE_MPL = False

# ---- toy configuration (all choices are the toy's own) ----
L = 3            # SID length (levels)
V = 16           # codebook size per level
N_ITEMS = 1500   # catalog size, drawn from V**L possible codes
D = 8            # user vector dimension
K = 10           # size of the list to retrieve
N_REQ = 200      # number of synthetic requests
TEMPS = [0.5, 1.0, 2.0, 4.0, 8.0]   # higher T means a flatter model
WIDTHS = [10, 20, 40]               # beam widths (all >= K)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results")


# ---------------------------------------------------------------------------
# Trie, scorer, beam search (pure standard library)
# ---------------------------------------------------------------------------
def build_catalog(rng):
    """Draw N_ITEMS distinct SIDs. Returns a list of L-tuples of codes."""
    codes = rng.sample(range(V ** L), N_ITEMS)
    return [tuple((c // V ** (L - 1 - l)) % V for l in range(L)) for c in codes]


def build_trie(digits):
    """Build the trie level by level.

    Level l holds the distinct prefixes of length l + 1 (sorted). Each node
    stores its last token and its parent id at level l - 1 (the root is
    parent 0 for level 0). children[p] lists the node ids under parent p.
    Since SIDs are distinct, the last level's nodes are exactly the items.
    """
    levels = []
    prev_index = {(): 0}
    for l in range(L):
        prefixes = sorted({d[: l + 1] for d in digits})
        children = [[] for _ in range(len(prev_index))]
        token, parent = [], []
        for i, p in enumerate(prefixes):
            par = prev_index[p[:-1]]
            token.append(p[-1])
            parent.append(par)
            children[par].append(i)
        levels.append({"token": token, "parent": parent,
                       "children": children, "n": len(prefixes)})
        prev_index = {p: i for i, p in enumerate(prefixes)}
    return levels


def raw_logits(levels, emb, bias, u):
    """Synthetic scorer: edge logit = token embedding . user vector + edge bias."""
    out = []
    for l, lev in enumerate(levels):
        tok = [sum(e * x for e, x in zip(emb[l][v], u)) for v in range(V)]
        b = bias[l]
        out.append([tok[t] + b[i] for i, t in enumerate(lev["token"])])
    return out


def prefix_logprobs(levels, raw, temp):
    """Log probability of every prefix node at temperature temp.

    Conditionals are a softmax over the valid children of each parent (the
    trie constraint). A prefix log prob is the parent's plus the conditional.
    Since each conditional is at most 1, a prefix probability is an upper
    bound on the probability of every full SID below it.
    """
    out = []
    parent_lp = [0.0]
    for l, lev in enumerate(levels):
        r = raw[l]
        lp = [0.0] * lev["n"]
        for p, ch in enumerate(lev["children"]):
            if not ch:
                continue
            z = [r[c] / temp for c in ch]
            m = max(z)
            log_s = m + math.log(sum(math.exp(v - m) for v in z))
            base = parent_lp[p] - log_s
            for c, v in zip(ch, z):
                lp[c] = base + v
        out.append(lp)
        parent_lp = lp
    return out


def beam_search(levels, lps, width, k):
    """Constrained beam search over the trie.

    Returns the top-k leaf ids (sorted by score), their log probs, and the
    largest log prob among all prefixes that were scored and then pruned at
    any level.
    """
    beam = [0]
    max_pruned = -math.inf
    for l, lev in enumerate(levels):
        lp = lps[l]
        cand = [c for b in beam for c in lev["children"][b]]
        cand.sort(key=lambda c: (-lp[c], c))
        keep, pruned = cand[:width], cand[width:]
        if pruned:  # sorted, so the first pruned one is the largest
            max_pruned = max(max_pruned, lp[pruned[0]])
        beam = keep
    top = beam[:k]
    return top, [lps[-1][i] for i in top], max_pruned


def run():
    """Run the sweep over temperatures and widths and collect metrics."""
    rng_cat = random.Random(0)
    digits = build_catalog(rng_cat)
    levels = build_trie(digits)
    emb = [[[rng_cat.gauss(0.0, 1.0) for _ in range(D)] for _ in range(V)]
           for _ in range(L)]
    bias = [[rng_cat.gauss(0.0, 1.0) for _ in range(lev["n"])]
            for lev in levels]

    rng_req = random.Random(1)
    users = [[rng_req.gauss(0.0, 1.0) for _ in range(D)] for _ in range(N_REQ)]

    nt, nw = len(TEMPS), len(WIDTHS)
    recall = [[0.0] * nw for _ in range(nt)]
    exact = [[0] * nw for _ in range(nt)]
    cert = [[0] * nw for _ in range(nt)]
    false_cert = 0
    leaves = range(levels[-1]["n"])

    for u in users:
        raw = raw_logits(levels, emb, bias, u)
        for ti, temp in enumerate(TEMPS):
            lps = prefix_logprobs(levels, raw, temp)
            leaf_lp = lps[-1]
            # exact top K by scoring every item
            true_top = set(heapq.nsmallest(K, leaves,
                                           key=lambda i: (-leaf_lp[i], i)))
            for wi, width in enumerate(WIDTHS):
                top, scores, max_pruned = beam_search(levels, lps, width, K)
                hit = len(true_top & set(top))
                is_exact = (hit == K) and (len(top) == K)
                # The check: every missed item lies under a pruned prefix, so
                # its prob is <= max_pruned. If that is <= the K-th returned
                # score, no missed item can enter the top K.
                is_cert = (len(top) == K) and (scores[-1] >= max_pruned)
                recall[ti][wi] += hit / K
                exact[ti][wi] += int(is_exact)
                cert[ti][wi] += int(is_cert)
                false_cert += int(is_cert and not is_exact)

    recall = [[v / N_REQ for v in row] for row in recall]
    exact = [[v / N_REQ for v in row] for row in exact]
    cert = [[v / N_REQ for v in row] for row in cert]
    return recall, exact, cert, false_cert, levels


# ---------------------------------------------------------------------------
# Figure: matplotlib if available, else a minimal built-in PNG renderer
# ---------------------------------------------------------------------------
def column(table, wi):
    return [row[wi] for row in table]


def make_figure_mpl(recall, exact, cert, path):
    """Two panels: recall vs temperature, exact vs certified rate vs temperature."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.5), dpi=120)
    markers = ["o", "s", "^"]
    greys = ["0.0", "0.35", "0.6"]
    for wi, width in enumerate(WIDTHS):
        axes[0].plot(TEMPS, column(recall, wi), marker=markers[wi],
                     color=greys[wi], label=f"width {width}")
        axes[1].plot(TEMPS, column(exact, wi), marker=markers[wi],
                     color=greys[wi], linestyle="-",
                     label=f"exact, width {width}")
        axes[1].plot(TEMPS, column(cert, wi), marker=markers[wi],
                     color=greys[wi], linestyle="--", mfc="white",
                     label=f"certified, width {width}")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("temperature T (higher is flatter)")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"mean recall of exact top-{K}")
    axes[0].set_title("Beam search recall", fontsize=10)
    axes[0].legend(fontsize=7)
    axes[1].set_ylabel("fraction of requests")
    axes[1].set_title("List exact (solid) vs provably exact (dashed)",
                      fontsize=10)
    axes[1].legend(fontsize=6)
    fig.suptitle("Toy SID trie, constrained beam search (synthetic data)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# 3x5 bitmap font; each row is 3 bits (4 = left, 2 = middle, 1 = right).
FONT = {
    " ": (0, 0, 0, 0, 0), ".": (0, 0, 0, 0, 2), ",": (0, 0, 0, 2, 4),
    "-": (0, 0, 7, 0, 0), "=": (0, 7, 0, 7, 0), "/": (1, 1, 2, 4, 4),
    "(": (1, 2, 2, 2, 1), ")": (4, 2, 2, 2, 4),
    "0": (7, 5, 5, 5, 7), "1": (2, 6, 2, 2, 7), "2": (7, 1, 7, 4, 7),
    "3": (7, 1, 7, 1, 7), "4": (5, 5, 7, 1, 1), "5": (7, 4, 7, 1, 7),
    "6": (7, 4, 7, 5, 7), "7": (7, 1, 1, 1, 1), "8": (7, 5, 7, 5, 7),
    "9": (7, 5, 7, 1, 7),
    "A": (2, 5, 7, 5, 5), "B": (6, 5, 6, 5, 6), "C": (7, 4, 4, 4, 7),
    "D": (6, 5, 5, 5, 6), "E": (7, 4, 6, 4, 7), "F": (7, 4, 6, 4, 4),
    "G": (7, 4, 5, 5, 7), "H": (5, 5, 7, 5, 5), "I": (7, 2, 2, 2, 7),
    "J": (1, 1, 1, 5, 7), "K": (5, 5, 6, 5, 5), "L": (4, 4, 4, 4, 7),
    "M": (5, 7, 7, 5, 5), "N": (6, 5, 5, 5, 5), "O": (7, 5, 5, 5, 7),
    "P": (7, 5, 7, 4, 4), "Q": (7, 5, 5, 7, 1), "R": (6, 5, 6, 5, 5),
    "S": (7, 4, 7, 1, 7), "T": (7, 2, 2, 2, 2), "U": (5, 5, 5, 5, 7),
    "V": (5, 5, 5, 5, 2), "W": (5, 5, 7, 7, 5), "X": (5, 5, 2, 5, 5),
    "Y": (5, 5, 2, 2, 2), "Z": (7, 1, 2, 4, 7),
}


class Canvas:
    """Tiny greyscale raster with rects, polylines, markers, text, PNG output."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray(b"\xff" * (w * h))

    def rect(self, x0, y0, x1, y1, c):
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(self.w - 1, int(x1)), min(self.h - 1, int(y1))
        if x1 < x0 or y1 < y0:
            return
        row = bytes([c]) * (x1 - x0 + 1)
        for y in range(y0, y1 + 1):
            i = y * self.w + x0
            self.px[i:i + len(row)] = row

    def polyline(self, pts, c, thick=2, dash=None):
        dist = 0.0
        h = thick // 2
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            dx, dy = x1 - x0, y1 - y0
            length = math.hypot(dx, dy)
            n = max(1, int(length))
            for i in range(n + 1):
                t = i / n
                if dash and ((dist + t * length) % (dash[0] + dash[1])) >= dash[0]:
                    continue
                x, y = int(round(x0 + t * dx)), int(round(y0 + t * dy))
                self.rect(x - h, y - h, x - h + thick - 1, y - h + thick - 1, c)
            dist += length

    def marker(self, x, y, kind, c, hollow, r=5):
        x, y = int(round(x)), int(round(y))

        def inside(dx, dy, rr):
            if kind == "o":
                return dx * dx + dy * dy <= rr * rr
            if kind == "s":
                return abs(dx) <= rr and abs(dy) <= rr
            return -rr <= dy <= rr and abs(dx) <= (dy + rr) / 2  # triangle

        inner = r - 3 if kind == "^" else r - 2
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if inside(dx, dy, r):
                    col = 255 if (hollow and inside(dx, dy, inner)) else c
                    self.rect(x + dx, y + dy, x + dx, y + dy, col)

    @staticmethod
    def text_width(s, scale=2):
        return (len(s) * 4 - 1) * scale

    def text(self, x, y, s, c=0, scale=2):
        for k, ch in enumerate(s.upper()):
            glyph = FONT.get(ch, FONT[" "])
            for r, bits in enumerate(glyph):
                for col in range(3):
                    if bits & (4 >> col):
                        X = x + (k * 4 + col) * scale
                        Y = y + r * scale
                        self.rect(X, Y, X + scale - 1, Y + scale - 1, c)

    def save_png(self, path):
        w, h = self.w, self.h
        raw = b"".join(b"\x00" + bytes(self.px[y * w:(y + 1) * w])
                       for y in range(h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data +
                    struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n" +
               chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) +
               chunk(b"IDAT", zlib.compress(raw, 9)) +
               chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


def make_figure_builtin(recall, exact, cert, path):
    """Same two panels as the matplotlib version, drawn without dependencies."""
    W, H = 1000, 560
    cv = Canvas(W, H)
    greys = [0, 90, 155]
    markers = ["o", "s", "^"]
    title = "TOY SID TRIE, CONSTRAINED BEAM SEARCH (SYNTHETIC DATA)"
    cv.text((W - cv.text_width(title)) // 2, 12, title)

    lx0 = math.log2(TEMPS[0]) - 0.25
    lx1 = math.log2(TEMPS[-1]) + 0.25
    ylo, yhi = -0.03, 1.03
    panels = [
        (f"MEAN RECALL OF EXACT TOP-{K}", [(recall, None, "W%d")]),
        ("FRACTION EXACT (SOLID) VS CERTIFIED (DASHED)",
         [(exact, None, "EXACT W%d"), (cert, (7, 5), "CERT W%d")]),
    ]
    for pi, (ptitle, series) in enumerate(panels):
        x0, x1, y0, y1 = pi * 500 + 70, pi * 500 + 480, 75, 470

        def fx(t, x0=x0, x1=x1):
            return x0 + (math.log2(t) - lx0) / (lx1 - lx0) * (x1 - x0)

        def fy(v, y0=y0, y1=y1):
            return y1 - (v - ylo) / (yhi - ylo) * (y1 - y0)

        cv.text(x0 + (x1 - x0 - cv.text_width(ptitle)) // 2, 48, ptitle)
        for j in range(6):
            v = j / 5
            y = int(round(fy(v)))
            cv.rect(x0, y, x1, y, 225)
            lab = f"{v:.1f}"
            cv.text(x0 - 8 - cv.text_width(lab), y - 5, lab)
        for t in TEMPS:
            x = int(round(fx(t)))
            cv.rect(x, y0, x, y1, 225)
            lab = f"{t:g}"
            cv.text(x - cv.text_width(lab) // 2, y1 + 10, lab)
        cv.rect(x0, y0, x1, y0, 0)
        cv.rect(x0, y1, x1, y1, 0)
        cv.rect(x0, y0, x0, y1, 0)
        cv.rect(x1, y0, x1, y1, 0)
        xl = "TEMPERATURE T (HIGHER IS FLATTER)"
        cv.text(x0 + (x1 - x0 - cv.text_width(xl)) // 2, y1 + 34, xl)

        legend = []
        for data, dash, fmt in series:
            for wi, width in enumerate(WIDTHS):
                pts = [(fx(t), fy(data[ti][wi])) for ti, t in enumerate(TEMPS)]
                cv.polyline(pts, greys[wi], 2, dash)
                for x, y in pts:
                    cv.marker(x, y, markers[wi], greys[wi], dash is not None)
                legend.append((fmt % width, greys[wi], markers[wi], dash))

        lh = 16
        bw = 44 + max(cv.text_width(lab) for lab, _, _, _ in legend)
        bh = len(legend) * lh + 8
        bx, by = x0 + 8, y1 - 8 - bh
        cv.rect(bx, by, bx + bw, by + bh, 255)
        cv.rect(bx, by, bx + bw, by, 120)
        cv.rect(bx, by + bh, bx + bw, by + bh, 120)
        cv.rect(bx, by, bx, by + bh, 120)
        cv.rect(bx + bw, by, bx + bw, by + bh, 120)
        for k, (lab, g, mk, dash) in enumerate(legend):
            yy = by + 9 + k * lh
            cv.polyline([(bx + 6, yy), (bx + 30, yy)], g, 2, dash)
            cv.marker(bx + 18, yy, mk, g, dash is not None, r=4)
            cv.text(bx + 38, yy - 5, lab)
    cv.save_png(path)


def make_figure(recall, exact, cert, path):
    """Use matplotlib when it works; otherwise the built-in renderer."""
    if HAVE_MPL:
        try:
            make_figure_mpl(recall, exact, cert, path)
            return "matplotlib"
        except Exception:  # pragma: no cover - environment dependent
            pass
    make_figure_builtin(recall, exact, cert, path)
    return "built-in renderer"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    recall, exact, cert, false_cert, levels = run()

    print("Toy illustration on synthetic data")
    print(f"trie nodes per level: {[lev['n'] for lev in levels]}, "
          f"K={K}, requests={N_REQ}")
    print(f"{'T':>5} {'width':>6} {'recall':>7} {'exact':>6} {'certified':>10}")
    for ti, temp in enumerate(TEMPS):
        for wi, width in enumerate(WIDTHS):
            print(f"{temp:>5} {width:>6} {recall[ti][wi]:>7.3f} "
                  f"{exact[ti][wi]:>6.3f} {cert[ti][wi]:>10.3f}")
    print(f"false certificates (certified but not exact): {false_cert}")

    t1, t8 = TEMPS.index(1.0), TEMPS.index(8.0)
    w10, w40 = WIDTHS.index(10), WIDTHS.index(40)
    results = {
        "K": K,
        "n_requests": N_REQ,
        "false_certificates": int(false_cert),
        "recall_W10_T1": round(float(recall[t1][w10]), 4),
        "recall_W10_T8": round(float(recall[t8][w10]), 4),
        "recall_W40_T1": round(float(recall[t1][w40]), 4),
        "recall_W40_T8": round(float(recall[t8][w40]), 4),
        "cert_W10_T1": round(float(cert[t1][w10]), 4),
        "exact_W10_T8": round(float(exact[t8][w10]), 4),
        "cert_W10_T8": round(float(cert[t8][w10]), 4),
        "exact_W40_T8": round(float(exact[t8][w40]), 4),
        "cert_W40_T8": round(float(cert[t8][w40]), 4),
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    backend = make_figure(recall, exact, cert,
                          os.path.join(OUT_DIR, "figure.png"))
    print(f"wrote results/results.json and results/figure.png ({backend})")


if __name__ == "__main__":
    main()
