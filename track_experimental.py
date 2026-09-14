"""Link the shipped detections into the track tables the figures read.

Reads experimental/detections/ and writes experimental/tracks/:

    clips.csv          one row per clip
    chains.csv         one row per linked chain
    depth_profile.csv  detected and tracked depth histograms at 1 um

The detection step above this one is not reproducible here: it runs the network
over 2000 frames of each clip, and only 100 frames of each ship.
experimental/detections/ is that step's output and this one's input, in world
micrometres on all three axes.

Chains down to a single pair survive into chains.csv;
make_figures_experimental.MIN_TRACK decides which of them count as tracks.

Usage:
    python track_experimental.py
"""
import os
import csv

import numpy as np


REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.join(REPO_ROOT, "experimental")
DET_DIR = os.path.join(EXP_DIR, "detections")
TRACK_DIR = os.path.join(EXP_DIR, "tracks")

# ----------------------------------------------------------------------------
# The linking rule
# ----------------------------------------------------------------------------
#: Declared position uncertainty (sigma_x, sigma_y, sigma_z) in micrometres,
#: keyed by nominal concentration. Quoted to one significant figure: these are
#: estimates, and set the relative weight of the three axes in the metric.
SIGMA_UM = {
    1:  (0.3, 0.3, 3.0),
    2:  (0.3, 0.3, 3.0),
    4:  (0.3, 0.3, 3.0),
    8:  (0.3, 0.3, 3.0),
    16: (0.3, 0.3, 3.0),
}

#: Link acceptance radius, in standard deviations after the axes have been
#: scaled by SIGMA_UM.
GATE_SIGMA = 6.0


def sigma_um(concentration):
    """The declared (sigma_x, sigma_y, sigma_z) for a clip, micrometres."""
    try:
        return SIGMA_UM[int(concentration)]
    except KeyError:
        raise KeyError(f"no declared sigma for concentration {concentration}; "
                       f"have {sorted(SIGMA_UM)}") from None


def link_frames(frames, concentration, gate=GATE_SIGMA):
    """Mutual nearest-neighbour links between consecutive frames.

    A pair is kept when each detection is the other's nearest neighbour and
    the distance is within ``gate``. Distance is Mahalanobis with a diagonal
    covariance: each axis is divided by its ``sigma_um`` first, so ``gate`` is
    a number of standard deviations rather than a length. There is no motion
    model and no gap closing; a detection missing for one frame ends its chain.

    Args:
        frames: ``K`` arrays of ``[M_k, 3]`` detections, (x, y, z) in um.
        concentration: which row of ``SIGMA_UM`` applies.
        gate: acceptance radius in standard deviations.

    Returns:
        ``K - 1`` integer arrays of ``(i, j)``: row ``i`` of frame ``k`` is the
        same particle as row ``j`` of frame ``k + 1``.
    """
    w = 1.0 / np.asarray(sigma_um(concentration), dtype=np.float64)
    out = []
    for k in range(len(frames) - 1):
        a = np.asarray(frames[k], dtype=np.float64) * w
        b = np.asarray(frames[k + 1], dtype=np.float64) * w
        if len(a) == 0 or len(b) == 0:
            out.append(np.zeros((0, 2), dtype=np.int64))
            continue
        d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
        fwd = d.argmin(1)
        back = d.argmin(0)
        i = np.arange(len(a))
        keep = (back[fwd] == i) & (d[i, fwd] <= gate)
        out.append(np.stack([i[keep], fwd[keep]], 1).astype(np.int64))
    return out


# ----------------------------------------------------------------------------
# The clips
# ----------------------------------------------------------------------------
#: Clip label and nominal concentration.  The frame step each was decimated by
#: is stored in its detection file.
SERIES = [("C_01", 1), ("C_02", 2), ("C_04", 4), ("C_08", 8), ("C_16", 16)]
#: Acquisition rate, Hz.  A clip's own rate is this divided by its frame step.
RAW_FPS = 1485.0
#: Bins of depth_profile.csv, micrometres.
DEPTH_EDGES = np.arange(-70.0, 6.001, 1.0)
#: A chain of more than this many detections contributes to the tracked column
#: of depth_profile.csv.  Matches make_figures_experimental.MIN_TRACK.
MIN_TRACK = 15


def components(cnt, links):
    """Chains as index arrays into the detection list, in frame order.

    Args:
        cnt: detections per frame.
        links: ``K - 1`` arrays of ``(i, j)`` from link_frames.

    Returns:
        A list of ``int64`` arrays, one per chain of two or more frames,
        each holding that chain's rows of the detection list sorted by frame.
    """
    off = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    n = int(off[-1])
    parent = np.arange(n, dtype=np.int64)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for k, ij in enumerate(links):
        for i, j in ij:
            ra, rb = find(off[k] + i), find(off[k + 1] + j)
            if ra != rb:
                parent[ra] = rb

    root = np.array([find(i) for i in range(n)], dtype=np.int64)
    frame = np.repeat(np.arange(len(cnt), dtype=np.int64), cnt)

    o = np.lexsort((frame, root))
    r_s, k_s = root[o], frame[o]
    head = np.empty(n, bool)
    head[0] = True
    head[1:] = r_s[1:] != r_s[:-1]
    # A chain is named on its count of DISTINCT frames, not of detections.
    new_frame = head.copy()
    new_frame[1:] |= k_s[1:] != k_s[:-1]
    starts = np.flatnonzero(head)
    ends = np.append(starts[1:], n)
    spans = np.add.reduceat(new_frame.astype(np.int64), starts)
    return [o[a:b] for a, b, s in zip(starts, ends, spans) if s >= 2]


def chain_rows(lab, xyz, cnt, fps, chains):
    """One tuple per chain, in the column order of chains.csv."""
    frame = np.repeat(np.arange(len(cnt), dtype=np.int64), cnt)
    out = []
    for idx in chains:
        k = frame[idx].astype(float)
        # float64: the detections are stored float32, and the straight-line
        # fit below is differenced against its own residual.
        P = xyz[idx].astype(np.float64)
        p = np.polyfit(k, P[:, 0], 1)
        ss = np.sum((P[:, 0] - np.polyval(p, k)) ** 2)
        st = np.sum((P[:, 0] - P[:, 0].mean()) ** 2)
        m = len(k)
        r2 = 1.0 - ss / st if st > 0 else np.nan
        resid = np.sqrt(ss / (m - 2)) if m > 2 else np.nan
        sk = k.std()
        sev = resid / (sk * np.sqrt(m)) * fps if m > 2 and sk > 0 else np.nan
        out.append((lab, m, int(k[-1] - k[0] + 1), float(p[0] * fps),
                    float(np.median(P[:, 2])), float(P[:, 2].std()),
                    float(abs(P[:, 2].mean() - np.median(P[:, 2]))),
                    r2, resid, sev))
    return out


def num(v, fmt="%.4f"):
    """A number for the CSV, or an empty field where it is not finite."""
    return "" if not np.isfinite(v) else fmt % v


def main():
    os.makedirs(TRACK_DIR, exist_ok=True)
    clip_rows, chains_all, prof = [], [], []

    for lab, conc in SERIES:
        path = os.path.join(DET_DIR, f"det_{lab}.npz")
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found")
        with np.load(path) as d:
            xyz, cnt = d["xyz"], d["cnt"]
            step = int(d["step"])
            thrs = d["count_thresholds"]
            counts = d["counts_per_frame"]
        n_frames = len(cnt)
        fps = RAW_FPS / step

        off = np.concatenate([[0], np.cumsum(cnt)])
        frames = [xyz[off[k]:off[k + 1]] for k in range(n_frames)]
        links = link_frames(frames, conc)
        chains = components(cnt, links)
        rows = chain_rows(lab, xyz, cnt, fps, chains)
        chains_all.extend(rows)
        print(f"{lab}: {len(xyz)} detections, {sum(len(l) for l in links)} "
              f"links, {len(chains)} chains", flush=True)

        clip_rows.append([lab, conc, step, "%.4f" % fps, n_frames]
                         + ["%.4f" % (counts[i].sum() / n_frames)
                            for i in range(len(thrs))]
                         + [len(xyz), "%.4f" % float(np.median(xyz[:, 2]))])

        tracked = np.concatenate([c for c in chains if len(c) > MIN_TRACK]) \
            if any(len(c) > MIN_TRACK for c in chains) else np.empty(0, int)
        hd = np.histogram(xyz[:, 2], DEPTH_EDGES)[0]
        ht = np.histogram(xyz[tracked, 2], DEPTH_EDGES)[0]
        lost = (len(xyz) - hd.sum(), len(tracked) - ht.sum())
        if any(lost):
            print(f"  warning: {lost[0]} detected / {lost[1]} tracked outside "
                  f"{DEPTH_EDGES[0]:.1f}..{DEPTH_EDGES[-1]:.1f} um")
        prof.append((lab, hd, ht))

    cen = 0.5 * (DEPTH_EDGES[1:] + DEPTH_EDGES[:-1])

    p = os.path.join(TRACK_DIR, "clips.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "concentration", "frame_step", "fps", "n_frames",
                    "det_per_frame_thr0.3", "det_per_frame_thr0.5",
                    "det_per_frame_thr0.7", "detections_total",
                    "z_median_detected_um"])
        w.writerows(clip_rows)
    print("wrote", p)

    p = os.path.join(TRACK_DIR, "chains.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "n_det", "span_frames", "vx_um_per_s", "z_med_um",
                    "z_std_um", "abs_z_mean_minus_med_um", "r2_streamwise",
                    "fit_resid_um", "sigma_vx_um_per_s"])
        for r in chains_all:
            w.writerow([r[0], r[1], r[2], num(r[3]), num(r[4]), num(r[5]),
                        num(r[6]), num(r[7], "%.6f"), num(r[8]), num(r[9])])
    print(f"wrote {p} ({len(chains_all)} chains)")

    p = os.path.join(TRACK_DIR, "depth_profile.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "z_um", "n_detected", "n_tracked"])
        for lab, hd, ht in prof:
            for c, a, b in zip(cen, hd, ht):
                w.writerow([lab, "%.1f" % c, int(a), int(b)])
    print(f"wrote {p} ({len(cen)} bins x {len(prof)} clips)")


if __name__ == "__main__":
    main()
