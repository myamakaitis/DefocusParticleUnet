"""Publication figures for the experimental results section.

Reads the tables under experimental/ and nothing else:

    tracks/clips.csv          one row per clip -- concentration, frame rate,
                              detection counts at three thresholds, median depth
    tracks/chains.csv         one row per linked chain -- length, span,
                              streamwise velocity, depth statistics, fit quality
    tracks/depth_profile.csv  detected and tracked depth histograms at 1 um,
                              re-binned here to whatever a figure displays
    patches/<clip>/*.tif      background-subtracted 288 px frames, int16

The qualitative panel runs the shipped network on those patches rather than
reading experimental/detections/, whose coordinates are world micrometres and
cannot be placed on a pixel image without the magnification law.

Produces:

    fig_exp_stats       (a) image density vs concentration at three
                            thresholds, against a slope-1 guide
                        (b) depth histogram, detected and tracked, both
                            against the detected total
    fig_exp_qual        one frame per concentration, network detections as
                        crosses coloured by predicted depth
    fig_vel_profile     velocity profile heat map, one panel per
                        concentration, 3 x 2 with the colour bar in the
                        empty sixth cell
    summary_table       the yield table, printed and as a single-column
                        LaTeX table with the concentrations across

Channel walls are drawn at z_c +- 25 um, the machined half-width, where z_c is
the vertex of each clip's length-weighted parabolic fit of |u| against z.
U_c is the mode of |u| in the centreline slice.

Usage:
    python make_figures_experimental.py
    python make_figures_experimental.py --fig stats,qual
"""
import os
import re
import glob
import shutil
import argparse
import subprocess
from collections import deque

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# torch and pcnn are only needed for fig_qual's live network inference;
# imported lazily there so the other figures and the table run without them.

# ----------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.join(REPO_ROOT, "experimental")
TRACK_DIR = os.path.join(EXP_DIR, "tracks")
PATCH_DIR = os.path.join(EXP_DIR, "patches")
#: The network the shipped detections and tracks were produced with.
CKPT = os.path.join(REPO_ROOT, "network",
                    "Experimental_PCNN_net00_Epoch00100.pth")
FIGS_DIR = os.path.join(REPO_ROOT, "results", "figures")

# LaTeX text rendering when available, otherwise mathtext.
#: Grid grey, opaque.  Every artist in these figures is opaque: PostScript
#: has no alpha, and save() flattens the page to a bitmap if it meets any.
GRID_GREY = "0.907"

_USETEX = shutil.which("latex") is not None
plt.rcParams.update({"text.usetex": _USETEX, "font.family": "serif",
                     "font.size": 12, "mathtext.fontset": "stix",
                     "legend.framealpha": 1.0, "grid.alpha": 1.0,
                     "grid.color": GRID_GREY})
PCT = r"\%" if _USETEX else r"%"
#: pdftops, if it is on PATH.
_PDFTOPS = shutil.which("pdftops")

SERIES = [("C_01", 1), ("C_02", 2), ("C_04", 4), ("C_08", 8), ("C_16", 16)]
SHOW_B = ("C_01", "C_04", "C_16")       # clips drawn in the depth histogram
SHOW_QUAL = ("C_01", "C_04", "C_16")    # and in the qualitative panel
#: Cross size and weight, as make_figures.fig_qualitative sets them.
QUAL_MS, QUAL_LW = 44, 1.4
#: Type sizes inside the qualitative panels.
QUAL_BAR_FS = 11        # scale-bar caption
QUAL_CB_FS = 13         # colour-bar label
QUAL_CB_TK = 11         # colour-bar ticks
#: Pixels displayed per panel, centred in the patch, as
#: make_figures.fig_qualitative displays.
QUAL_DISPLAY = 128
#: Scale-bar length, um.
SCALE_UM = 25.0
THRS = (0.3, 0.5, 0.7)

WD, WS = -59.2, -9.2                    # machined walls, um; the fit window only
H_CH = 50.0                             # machined channel depth, um
SIDE = 288                              # crop side, px
APIX = SIDE * SIDE
#: Micrometres per pixel at the channel centreline.  The scale varies with
#: depth across the channel, so this is used for the scale bar and the transit
#: estimate only, never to put a coordinate on the world scale.
UM_PER_PX_CL = 0.9368
FOV = SIDE * UM_PER_PX_CL               # streamwise extent of the crop, um
TRAIN_PPP = (0.001, 0.005, 0.025)       # densities the network was trained at
#: A track is a chain of at least 16 detections, i.e. more than this many.
#: Applied here, not in the linker, which keeps chains down to 2.  Discards
#: 74% of the chains and 13% of the detections.
MIN_TRACK = 15
DZ = 5.0                                # depth histogram bin for display, um
THR = 0.5                               # the operating point

#: Per-clip colours for the depth histogram.
COL = plt.cm.viridis(np.linspace(0.05, 0.75, len(SERIES)))
#: Threshold colours, bright to dark for decreasing threshold.
THR_COL = plt.cm.magma(np.linspace(0.25, 0.75, len(THRS)))
#: Marker set, shared by both panels of fig_exp_stats.
MARKERS = ("^", "o", "s")
#: Colour of the horizontal bars marking the training densities.
TRAIN_BAR = "#52C9E8"
#: Concentration axis limits.
C_XLIM = (0.8, 21.0)
#: Slope-1 guide in panel (a): the span of C it runs over, and its value at
#: the left end.
TREND_C = (2.2, 16.0)
TREND_Y0 = 5.5e-4
#: Velocity map ramp.  Empty bins are masked and drawn white, rather than
#: whitened at the bottom of the ramp, which would also take the sparsest
#: non-empty bins.
CMAP = plt.get_cmap("magma_r").copy()
CMAP.set_bad("white")
#: Depth colouring for the qualitative panel.  Reversed: depth runs negative.
ZCMAP = "rainbow"

# Single-column figure metrics, matching make_figures.py's metric figures.
LABEL_FS, TK_FS, LEG_FS = 11, 9, 8

#: Colour-bar width when the bar sits inside a panel cell, as a
#: fraction of the figure width.
CBAR_W = 0.055
#: Panel letters, at the size and weight make_figures.fig_labels sets them.
PANEL_FS, PANEL_WT = 14, "bold"
#: Half-width of the centreline slice U_c is measured in, um.
CL_BAND = 2.5
#: Minimum tracks in that slice before it is widened.
CL_MIN = 40


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
#: Track-quality cuts, all off by default and set from the command line.
R2_MIN = 0.0
RESID_MAX_UM = 0.0
SV_MAX = 0.0


def _column(chains, name):
    """One of the fit-quality columns, with a usable message if it is absent."""
    if name not in chains.columns:
        raise KeyError(f"chains.csv has no '{name}' column; regenerate "
                       f"the tables to use this cut.")
    return chains[name].values


def velocity_error_um_s(chains, clips=None):
    """Standard error of each track's fitted speed, micrometres per second.

    ``residual / (std(k) sqrt(n))``, converted to um/s.  Read from the table;
    the trajectories it is computed over are not shipped.
    """
    return _column(chains, "sigma_vx_um_per_s")


def fit_residual_um(chains, clips=None):
    """Scatter of a track about its own straight line, micrometres.

    Unlike ``1 - R^2``, which is this residual divided by the distance the
    particle travelled, it does not scale with the speed.  Read from the
    table; the trajectories it is computed over are not shipped.
    """
    return _column(chains, "fit_resid_um")


def load():
    need = ("clips.csv", "chains.csv", "depth_profile.csv")
    missing = [f for f in need if not os.path.exists(os.path.join(TRACK_DIR, f))]
    if missing:
        raise FileNotFoundError(
            f"{TRACK_DIR}: missing {', '.join(missing)}. These are distributed "
            f"with the repository; see the README's experimental section.")
    clips = pd.read_csv(os.path.join(TRACK_DIR, "clips.csv")).set_index("clip_id")
    chains = pd.read_csv(os.path.join(TRACK_DIR, "chains.csv"))
    depth = pd.read_csv(os.path.join(TRACK_DIR, "depth_profile.csv"))
    if R2_MIN > 0.0 or RESID_MAX_UM > 0.0 or SV_MAX > 0.0:
        n0 = len(chains)
        if R2_MIN > 0.0:
            chains = chains[chains.r2_streamwise >= R2_MIN]
        if RESID_MAX_UM > 0.0:
            chains = chains[fit_residual_um(chains) <= RESID_MAX_UM]
        if SV_MAX > 0.0:
            chains = chains[velocity_error_um_s(chains) <= SV_MAX]
        print(f"  [cut] {len(chains)} of {n0} chains kept "
              f"({100 * len(chains) / n0:.1f}%)"
              + (f", R2 >= {R2_MIN:g}" if R2_MIN > 0 else "")
              + (f", residual <= {RESID_MAX_UM:g} um" if RESID_MAX_UM > 0 else "")
              + (f", sigma_v <= {SV_MAX:g} um/s" if SV_MAX > 0 else "")
              )
    return clips, chains, depth


def load_patch(path):
    """Read a signed 16-bit TIFF via tifffile, falling back to cv2.  PIL has
    no int16 mode and cannot."""
    try:
        import tifffile
        return tifffile.imread(path).astype(np.float32)
    except ImportError:
        pass
    import cv2
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    return a.astype(np.float32)


def rebin(cen, counts, edges):
    """Sum fine bins into coarse ones by which coarse bin each centre falls in.

    The shipped profile is at 1 um and the figures display 5 um, so the coarse
    bins are an exact union of fine ones.
    """
    idx = np.digitize(cen, edges) - 1
    out = np.zeros(len(edges) - 1, float)
    ok = (idx >= 0) & (idx < len(out))
    np.add.at(out, idx[ok], np.asarray(counts, float)[ok])
    return out


def mode_of(v, w, scale):
    """The mode of a length-weighted speed sample.

    Histogram at 2% of ``scale``, smoothed over three bins, then a 3-point
    parabolic interpolation for a sub-bin answer.
    """
    bw = 0.02 * scale
    edges = np.arange(0.0, 1.8 * scale + bw, bw)
    h = np.histogram(v, edges, weights=w)[0].astype(float)
    h = np.convolve(h, np.ones(3) / 3.0, mode="same")
    k = int(h.argmax())
    c = 0.5 * (edges[k] + edges[k + 1])
    if 0 < k < len(h) - 1:                      # sub-bin vertex of the 3 points
        a, b_, cc = h[k - 1], h[k], h[k + 1]
        den = a - 2 * b_ + cc
        if den < 0:
            c += bw * 0.5 * (a - cc) / den
    return float(c)


def parab(chains, lab):
    """The channel from the velocity: z_c and thickness from a length-weighted
    parabolic fit, U_c from the mode of |u| in the centreline slice."""
    s = chains[chains.clip_id == lab]
    z, v, n = s.z_med_um.values, np.abs(s.vx_um_per_s.values), s.n_det.values
    m = (z > WD) & (z < WS) & (n > MIN_TRACK)
    z, v, w = z[m], v[m], n[m].astype(float)
    p = np.polyfit(z, v, 2, w=np.sqrt(w))
    zc = float(-p[1] / (2 * p[0]))
    pk_fit = float(np.polyval(p, zc))
    band = CL_BAND
    while band < 12.0 and int((np.abs(z - zc) <= band).sum()) < CL_MIN:
        band += 2.5
    sl = np.abs(z - zc) <= band
    pk = mode_of(v[sl], w[sl], pk_fit)
    res = v - np.polyval(p, z)
    sd = float(np.sqrt(np.sum(w * res ** 2) / w.sum()))
    r = np.sort(np.roots(p).real)
    return dict(p=p, zc=zc, peak=pk, peak_fit=pk_fit, sd=sd, rel=sd / pk,
                band=band, n_cl=int(sl.sum()),
                wall=(zc - H_CH / 2, zc + H_CH / 2),
                thick=float(r[1] - r[0]), n=int(m.sum()))


def fits(chains):
    return {lab: parab(chains, lab) for lab, _ in SERIES}


# ----------------------------------------------------------------------------
# fig_exp_stats -- single column, two rows
# ----------------------------------------------------------------------------
def fig_stats():
    clips, chains, depth = load()
    FIT = fits(chains)
    x = np.array([c for _, c in SERIES], float)

    fig, ax = plt.subplots(2, 1, figsize=(3.6, 5.0), dpi=600)

    # (a) implied image density against concentration ------------------------
    a = ax[0]
    # Across the axis limits, not a wider span: hlines counts toward
    # autoscaling.
    a.set_xlim(*C_XLIM)
    slopes = []
    a.hlines(TRAIN_PPP, *C_XLIM, color=TRAIN_BAR, linewidth=2.2, zorder=-1)
    tc = np.array(TREND_C)
    a.plot(tc, TREND_Y0 * tc / tc[0], "--", color="0.45", lw=1.0, zorder=1)
    # Label at 78% along the guide, clear of the 0.001 training bar.
    xl = float(tc[0] * (tc[1] / tc[0]) ** 0.78)
    a.text(xl, 0.78 * TREND_Y0 * xl / tc[0],
           r"$N_i \propto C$", fontsize=LEG_FS, color="0.35",
           ha="center", va="top")
    for t, mk, c in zip(THRS, MARKERS, THR_COL):
        y = np.array([clips.loc[lab, f"det_per_frame_thr{t:.1f}"]
                      for lab, _ in SERIES]) / APIX
        sl = np.polyfit(np.log(x), np.log(y), 1)[0]
        slopes.append((t, float(sl)))
        a.plot(x, y, mk + "-", ms=3.4, lw=1.2, color=c, zorder=3,
               label=rf"${t:.1f}$")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(*C_XLIM)
    a.set_ylim(5e-4, 4e-2)
    a.set_xticks(x)
    a.set_xticklabels([f"{int(v)}" for v in x])
    a.set_xticks([], minor=True)      # log minor ticks, unlabelled clutter
    a.set_xlabel(r"$C$", fontsize=LABEL_FS)
    a.set_ylabel(r"$N_i$ [ppp]", fontsize=LABEL_FS)
    a.tick_params(labelsize=TK_FS)
    # Panel letter as a left-aligned title, outside the frame.
    a.set_title("a)", loc="left", fontsize=PANEL_FS,
                fontweight=PANEL_WT, pad=3)
    a.legend(frameon=True, loc="upper left", handlelength=1.5,
             fontsize=LEG_FS, labelspacing=0.25, title=r"$p_{\mathrm{thr}}$",
             title_fontsize=LEG_FS)
    a.grid(True, which="major")

    # (b) depth histogram, detected and tracked ------------------------------
    # Depth is the ordinate, as in fig_vel_profile.
    b = ax[1]
    edges = np.arange(-72.0, 2.1, DZ)
    cen = 0.5 * (edges[1:] + edges[:-1])
    fine = np.linspace(-72, 2, 2001)
    w_lo = np.mean([FIT[l]["wall"][0] for l in SHOW_B])
    w_hi = np.mean([FIT[l]["wall"][1] for l in SHOW_B])
    # The uniform-density step's edges go on bin boundaries: snapped to the
    # nearest bin centre, then shifted half a bin right.  Both edges move
    # together, so the 50 um width is unchanged.
    w_lo = float(cen[np.abs(cen - w_lo).argmin()]) + DZ / 2
    w_hi = float(cen[np.abs(cen - w_hi).argmin()]) + DZ / 2
    b.plot(np.where((fine >= w_lo) & (fine <= w_hi),
                    DZ / (w_hi - w_lo), 0.0), fine, "-",
           color="k", lw=1.3, zorder=5)
    # Both curves share one denominator, the detected total, so the gap
    # between a pair is the fraction of detections lost at that depth.
    handles = []
    shown = 0
    for (lab, conc), c in zip(SERIES, COL):
        if lab not in SHOW_B:
            continue
        mk = MARKERS[shown % len(MARKERS)]
        shown += 1
        d = depth[depth.clip_id == lab]
        hd = rebin(d.z_um.values, d.n_detected.values, edges)
        ht = rebin(d.z_um.values, d.n_tracked.values, edges)
        tot = hd.sum()
        b.plot(hd / tot, cen, "-", marker=mk, ms=3.4, lw=1.2, color=c)
        b.plot(ht / tot, cen, "--", lw=1.1, color=c)
        handles.append(Line2D([0], [0], color=c, lw=1.2, marker=mk, ms=3.4,
                              label=rf"$C = {conc}$"))
    # Colour keys the concentration, dash keys the population, so the legend
    # is two lists of three rather than one of six.
    handles += [Line2D([0], [0], color="0.35", lw=1.2, label="detected"),
                Line2D([0], [0], color="0.35", lw=1.1, ls="--",
                       label="tracked")]
    b.set_xlabel("fraction", fontsize=LABEL_FS)
    b.set_ylabel(r"$\hat{z}$ [$\mu$m]", fontsize=LABEL_FS)
    b.set_xlim(0, 0.23)
    b.set_ylim(-72, 2)
    b.tick_params(labelsize=TK_FS)
    b.set_title("b)", loc="left", fontsize=PANEL_FS,
                fontweight=PANEL_WT, pad=3)
    # Bottom right: past the far wall, where every curve is at zero.
    b.legend(handles=handles, frameon=True, loc="lower right",
             fontsize=LEG_FS, handlelength=1.5, labelspacing=0.25)
    b.grid(True, which="major")

    fig.tight_layout()
    save(fig, "fig_exp_stats")

    print()
    print("image density against concentration, fitted exponent N_i ~ C^n")
    for t, sl in slopes:
        print(f"  threshold {t:.1f}: n = {sl:.3f}")

    tr = np.mean([FOV / (FIT[lab]["peak"] / float(clips.loc[lab, "fps"]))
                  for lab, _ in SERIES])
    report(clips, chains, depth, FIT, tr)


# ----------------------------------------------------------------------------
# fig_exp_qual -- one frame per concentration, detections coloured by depth
# ----------------------------------------------------------------------------
#: Origin of the displayed window inside the 288 px patch, centred.  Display
#: only: the network ran on the whole patch and the detections are filtered
#: to the window afterwards.
QUAL_LO = (SIDE - QUAL_DISPLAY) // 2
FRAME = 0                                 # index within the shipped patches


_NET = None


def detect_patch(img, thr=THR):
    """Run the shipped network on one patch.

    Returns ``(pq, z_um)``: ``pq`` column 0 the sub-pixel column and column 1
    the sub-pixel row, in patch pixels, as get_peaks_z_nms emits them; depth in
    micrometres, scaled by the checkpoint's own z_range.
    """
    import torch
    from pcnn import PeakCNN_UNet_4level_ConvNeXt, get_peaks_z_nms
    global _NET
    if _NET is None:
        _NET = PeakCNN_UNet_4level_ConvNeXt.load_checkpoint(CKPT).eval()
    x = torch.from_numpy(np.asarray(img, np.float32))
    x = (x - x.mean()) / x.std().clamp(min=1e-8)
    with torch.no_grad():
        out = _NET(x[None, None])[0]
    pq, _, zn = get_peaks_z_nms(out, thr=thr)
    z0, z1 = _NET.meta["z_range"]
    return pq.numpy(), (zn * (z1 - z0) + z0).numpy()


def fig_qual():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), dpi=600,
                             constrained_layout=True)
    norm = Normalize(vmin=WD, vmax=WS)
    
    hex_theta = np.linspace(0, 2*np.pi, 7) + np.pi/6
    hex_x = np.cos(hex_theta)
    hex_y = np.sin(hex_theta)
    
    hex_scale = 50 / (2*(5-(-68)))
    hex_min = 2.0
    
    hi_list = (950, 1500, 5000)

    for i, (ax, lab) in enumerate(zip(axes, SHOW_QUAL)):
        conc = dict(SERIES)[lab]
        img = load_patch(os.path.join(PATCH_DIR, lab, f"frame_{FRAME:04d}.tif"))
        if os.path.exists(CKPT):
            pq, z = detect_patch(img)
        else:
            print(f"  [{lab}] {CKPT} absent -- drawing the frame without "
                  f"overlays")
            pq, z = np.empty((0, 2)), np.empty(0)

        w0, w1 = QUAL_LO, QUAL_LO + QUAL_DISPLAY
        v = img[w0:w1, w0:w1].astype(np.float32)
        lo, hi = np.percentile(v, [2.0, 99])
        print(lo, hi)
        
        lo, hi = 200, hi_list[i]
        ax.imshow(v, cmap="gray", vmin=lo, vmax=hi, origin="upper",
                  interpolation="nearest")
        # The network ran on the whole patch: keep the peaks inside the
        # displayed window, then shift.
        inw = ((pq[:, 0] >= w0) & (pq[:, 0] < w1)
               & (pq[:, 1] >= w0) & (pq[:, 1] < w1))
        pqw, zw = pq[inw] - w0, z[inw]
        
        zw_norm = norm(zw)
        
        
        ax.scatter(pqw[:, 0], pqw[:, 1], s=QUAL_MS, marker="x",
                   linewidth=QUAL_LW, zorder=4,
                   color=plt.get_cmap(ZCMAP)(zw_norm))
                   
        hex_outline_r = (hex_scale * zw + hex_min)
        hex_outline_x = pqw[:, 0, None] + hex_outline_r[:, None] * hex_x[None, :]
        hex_outline_y = pqw[:, 1, None] + hex_outline_r[:, None] * hex_y[None, :]
        
        for i in range(pqw[:,0].size):
            ax.plot(hex_outline_x[i], hex_outline_y[i], lw=1, color=plt.get_cmap(ZCMAP)(zw_norm[i]))

        side = QUAL_DISPLAY
        ax.set_title(rf"$C = {conc}$", fontsize=LABEL_FS)
        ax.set_xlim(-0.5, side - 0.5)
        ax.set_ylim(side - 0.5, -0.5)
        ax.set_xticks(())
        ax.set_yticks(())
        ax.set_frame_on(False)
        # Scale bar over the crosses, on an opaque dark backing.
        bl = SCALE_UM / UM_PER_PX_CL
        ax.add_patch(Rectangle((3, side - 22), bl + 12, 20, facecolor="black",
                               edgecolor="none", zorder=5))
        ax.plot([9, 9 + bl], [side - 5.0, side - 5.0], "-", color="w",
                lw=2.0, zorder=6, solid_capstyle="butt")
        ax.text(9 + bl / 2, side - 9.0, rf"${SCALE_UM:.0f}$ $\mu$m",
                color="w", fontsize=QUAL_BAR_FS, va="bottom", ha="center",
                zorder=6)

    # Create the bar so the layout reserves room, settle, freeze, then match
    # it to the image height: the images are square and the cells are not.
    sm = plt.cm.ScalarMappable(norm=norm, cmap=ZCMAP)
    cb = fig.colorbar(sm, ax=list(axes), pad=0.012, aspect=26)
    # Colour bar solids are rasterized by default; the usetex EPS distiller
    # drops them.
    if cb.solids is not None:
        cb.solids.set_rasterized(False)
    fig.draw_without_rendering()
    p, c = axes[0].get_position(), cb.ax.get_position()
    fig.set_layout_engine("none")
    cb.ax.set_position([c.x0, p.y0, c.width, p.height])
    cb.set_label(r"$\hat{z}$ [$\mu$m]", fontsize=QUAL_CB_FS)
    cb.ax.tick_params(labelsize=QUAL_CB_TK)
    save(fig, "fig_exp_qual")


# ----------------------------------------------------------------------------
# fig_vel_profile -- one panel per concentration, page width
# ----------------------------------------------------------------------------
Z0, Z1, V0, V1 = -70.0, 0.0, -0.15, 1.35
DZ_BIN, DV_BIN = 1.5, 0.025
# Bin width follows the sample size: the sparser clips are binned coarser.
BINSCALE = {"C_01": 2.5, "C_02": 2.0, "C_04": 1.5, "C_08": 1.0, "C_16": 1.0}


def _vel_grids(lab):
    s = BINSCALE[lab]
    nz = max(int(round((Z1 - Z0) / (DZ_BIN * s))), 4)
    nv = max(int(round((V1 - V0) / (DV_BIN * s))), 4)
    return np.linspace(Z0, Z1, nz + 1), np.linspace(V0, V1, nv + 1)


def _vel_sample(chains, FIT, lab):
    f = FIT[lab]
    s = chains[chains.clip_id == lab]
    z = s.z_med_um.values
    v = np.abs(s.vx_um_per_s.values) / f["peak"]
    n = s.n_det.values
    m = n > MIN_TRACK
    return z[m], v[m], n[m].astype(float)


def fig_vel(stem="fig_vel_profile", figsize=(3.45, 4.9)):
    """Three rows of two, square panels, sized for one column.

    Five maps fill the grid row-major; the empty sixth cell becomes the
    colour bar.  Panels are squared with set_box_aspect, since their width
    comes from the column.  The axes share nothing -- a share with the sixth
    cell would put the maps' limits on the bar -- and tick labels are turned
    off by hand, the left column keeping the depth labels and every row the
    speed labels, which is what holds the row pitch equal.
    """
    clips, chains, _ = load()
    FIT = fits(chains)

    HH = {}
    for lab, _ in SERIES:
        zb, vb = _vel_grids(lab)
        z, v, n = _vel_sample(chains, FIT, lab)
        H, _, _ = np.histogram2d(z, v, bins=[zb, vb], weights=n)
        HH[lab] = H / H.max()
    GAMMA = float(os.environ.get("VEL_GAMMA", "1.0"))
    NORM = (Normalize(vmin=0.0, vmax=1.0) if GAMMA == 1.0
            else PowerNorm(GAMMA, vmin=0.0, vmax=1.0))

    fig, axg = plt.subplots(3, 2, figsize=figsize, dpi=600,
                            constrained_layout=True)
    axs = axg.ravel()
    im = None
    for axi, (lab, conc) in zip(axs, SERIES):
        f = FIT[lab]
        zb, vb = _vel_grids(lab)
        im = axi.pcolormesh(vb, zb, np.ma.masked_equal(HH[lab], 0.0),
                            cmap=CMAP, norm=NORM)
        for u in (0.0, 1.0):
            axi.axvline(u, color="0.45", lw=0.5, zorder=3)
        for w in f["wall"]:
            axi.axhline(w, color="0.45", lw=0.7, ls=":")
        axi.set_xlim(V0, V1)
        axi.set_ylim(Z0, Z1)
        axi.set_xticks([0.0, 0.5, 1.0])
        axi.set_yticks([0, -20, -40, -60])
        axi.set_box_aspect(1.0)
        # Concentration in the top right corner, hard against the top: the
        # near wall sits about a tenth of the way down.
        axi.text(0.96, 0.975, rf"$C = {conc}$", transform=axi.transAxes,
                 ha="right", va="top", fontsize=LEG_FS, zorder=6,
                 bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        axi.tick_params(labelsize=7)
    # Reserved as a square like its neighbours while the layout settles;
    # becomes the colour bar below.
    cbax = axg[2, 1]
    cbax.set_box_aspect(1.0)
    for axi in (axg[0, 1], axg[1, 1]):
        axi.tick_params(labelleft=False)
    axg[1, 0].set_ylabel(r"$z$ [$\mu$m]", fontsize=LEG_FS)

    # Square panels in unequally decorated rows leave interior slack no bbox
    # crop can reach.  Measure it -- granted height against drawn height,
    # both in inches -- take it off the figure, and let the engine run again.
    for _ in range(4):
        fig.draw_without_rendering()
        h = float(fig.get_size_inches()[1])
        slack = sum((a_.get_position(original=True).height
                     - a_.get_position(original=False).height) * h
                    for a_ in axg[:, 0])
        if slack < 0.02:
            break
        fig.set_size_inches(float(fig.get_size_inches()[0]), h - slack)

    # The bar sits in the left of the sixth cell at the height of the row,
    # the rest of the cell holding its label.  The cell's box aspect is
    # cleared below, before the draw, or the bar shrinks to a square.
    cb = fig.colorbar(im, cax=cbax, ticks=[0.0, 0.5, 1.0])
    if cb.solids is not None:
        cb.solids.set_rasterized(False)
    fig.draw_without_rendering()
    fig.set_layout_engine("none")

    # Snap to one exact row pitch: the engine pads the outermost row against
    # the figure edge and the inner ones against each other, which are not
    # the same number.  Both gaps are measured off the top row and the lower
    # two rows move up to the tighter of them.
    pos = [axg[r, 0].get_position() for r in range(3)]
    pitch = min(pos[0].y1 - pos[1].y1, pos[1].y1 - pos[2].y1)
    for r in (1, 2):
        for c in range(2):
            q = axg[r, c].get_position()
            axg[r, c].set_position([q.x0, pos[0].y1 - r * pitch - q.height,
                                    q.width, q.height])

    row, cell = axg[2, 0].get_position(), cbax.get_position(original=True)
    cbax.set_box_aspect(None)
    cbax.set_position([cell.x0, row.y0, CBAR_W, row.height])
    cb.set_label("relative frequency", fontsize=LEG_FS)
    cb.ax.tick_params(labelsize=7)

    # The abscissa label once, under the bottom panel, against the underside
    # of its tick labels.  Figure text, so it perturbs no layout above it.
    fig.draw_without_rendering()
    p = axg[2, 0].get_position()
    bb = (axg[2, 0].get_tightbbox(fig.canvas.get_renderer())
          .transformed(fig.transFigure.inverted()))
    fig.text(p.x0 + p.width / 2, bb.y0 - 0.006, r"$u / U_c$",
             ha="center", va="top", fontsize=LEG_FS)
    save(fig, stem)


# ----------------------------------------------------------------------------
# The yield table
# ----------------------------------------------------------------------------
def summary_table():
    """Printed, and as a single-column LaTeX table.

    Every column is computed over chains of more than MIN_TRACK detections.
    Track length is quoted as the mean in the table and as both the mean and
    the median in the printed version, the length distribution being a power
    law.
    """
    clips, chains, _ = load()
    R = []
    for lab, conc in SERIES:
        s = chains[chains.clip_id == lab]
        n = s.n_det.values
        span = s.span_frames.values
        nfr = int(clips.loc[lab, "n_frames"])
        tot = int(clips.loc[lab, "detections_total"])
        keep = n > MIN_TRACK
        R.append(dict(
            lab=lab, conc=conc, nfr=nfr, det=tot, dpf=tot / nfr,
            ppp=tot / nfr / APIX, chains=len(n), tracks=int(keep.sum()),
            tdet=int(n[keep].sum()), tpf=n[keep].sum() / nfr,
            frac=n[keep].sum() / tot, mean=float(n[keep].mean()),
            med=float(np.median(n[keep])), p90=float(np.quantile(n[keep], 0.9)),
            mspan=float(span[keep].mean()),
            ms=1e3 * span[keep].mean() / float(clips.loc[lab, "fps"]),
            # Per track, not per detection: z_std is the scatter of one
            # track's depth estimates about its own median, r2 the quality
            # of that same track's straight-line streamwise fit.
            zstd=float(np.mean(s.z_std_um.values[keep])),
            r2=float(np.mean(s.r2_streamwise.values[keep])),
            # Printed but not tabulated.  R^2 is bounded above with a long
            # tail downwards, so the mean and median differ.
            r2med=float(np.median(s.r2_streamwise.values[keep]))))

    print(f"{'C':>4s} {'det/frame':>10s} {'tracked/frame':>14s} "
          f"{'mean N':>7s} {'med N':>6s} {'z_std um':>9s} {'mean R2':>8s} "
          f"{'med R2':>7s}")
    for r in R:
        print(f"{r['conc']:3d}x {r['dpf']:10.1f} {r['tpf']:14.1f} "
              f"{r['mean']:7.1f} {r['med']:6.0f} {r['zstd']:9.2f} "
              f"{r['r2']:8.3f} {r['r2med']:7.3f}")

    print("")
    # Transposed to fit one column: concentration across, metrics down, the
    # metric names carrying the linebreaks via \makecell.
    print("LaTeX (single column; needs \\usepackage{makecell})")
    print(r"\begin{table}[tb]")
    print(r"    \centering")
    print(r"    \caption{Detection and tracking yield against particle "
          r"concentration $C$. Each clip contributes 2000 frames after "
          rf"decimation. A track is a chain of at least {MIN_TRACK + 1} "
          r"detections; $\overline{s_z}$ is the mean scatter of a single "
          r"track's depth estimates about its own median, and "
          r"$\overline{R^2}$ the mean quality of its straight-line "
          r"streamwise fit.}")
    print(r"    \label{tab:yield}")
    print(r"    \begin{tabular}{l" + "r" * len(R) + "}")
    print(r"        \hline")
    print("        $C$ & " + " & ".join(rf"${r['conc']}\times$"
                                        for r in R) + r" \\")
    print(r"        \hline")
    #: (top line, bottom line, formatter).  An empty bottom line collapses
    #: to a single-line cell.
    ROWS = (
        ("detections", "per frame", lambda r: f"{r['dpf']:.1f}"),
        ("tracked", "per frame", lambda r: f"{r['tpf']:.1f}"),
        ("tracked", r"(\%)", lambda r: f"{100 * r['frac']:.1f}"),
        ("mean length", r"$\bar{N_i}$", lambda r: f"{r['mean']:.0f}"),
        ("depth scatter", r"$\overline{s_z}$ [$\mu$m]",
         lambda r: f"{r['zstd']:.2f}"),
        ("streamwise fit", r"$\overline{R^2}$",
         lambda r: f"{r['r2']:.3f}"),
    )
    for top, bot, fmt in ROWS:
        name = (rf"\makecell[l]{{{top}\\{bot}}}" if bot else top)
        print(f"        {name} & "
              + " & ".join(fmt(r) for r in R) + r" \\")
    print(r"        \hline")
    print(r"    \end{tabular}")
    print(r"\end{table}")


# ----------------------------------------------------------------------------
def report(clips, chains, depth, FIT, tr):
    """The numbers quoted in the text, alongside the figure they come from."""
    print("U_c: the fitted vertex against the MODE of the centreline slice")
    print(f"  {'clip':6s} {'fit vertex':>11s} {'mode':>6s} {'ratio':>6s} "
          f"{'slice':>7s} {'n in slice':>11s}")
    for lab, conc in SERIES:
        f = FIT[lab]
        bnd = "+-%.1f" % f["band"]
        print(f"  {lab:6s} {f['peak_fit']:11.0f} {f['peak']:6.0f} "
              f"{f['peak'] / f['peak_fit']:6.3f} {bnd:>7s} {f['n_cl']:11d}")
    print("")
    print("the channel located from the VELOCITY, against the machining")
    print(f"  {'clip':6s} {'U_c':>6s} {'z_c':>7s} {'walls from u':>18s} "
          f"{'fitted thk':>11s} {'median det z':>13s} {'offset':>7s}")
    for lab, conc in SERIES:
        f = FIT[lab]
        wl = f"{f['wall'][0]:.1f} .. {f['wall'][1]:.1f}"
        zmed = float(clips.loc[lab, "z_median_detected_um"])
        print(f"  {lab:6s} {f['peak']:6.0f} {f['zc']:7.1f} {wl:>18s} "
              f"{f['thick']:11.1f} {zmed:13.1f} {zmed - f['zc']:+7.1f}")
    print(f"  machined: centre {0.5 * (WD + WS):.1f}, walls {WD:.1f} .. {WS:.1f}")
    print("")
    print(f"  {'clip':6s} {'wtd sd':>7s} {'% of U_c':>9s} {'mean z_std':>11s} "
          f"{'mean R2':>8s} {'transit':>8s}")
    for lab, conc in SERIES:
        f = FIT[lab]
        s = chains[chains.clip_id == lab]
        m = s.n_det.values > MIN_TRACK
        print(f"  {lab:6s} {f['sd']:7.1f} {100 * f['rel']:9.1f} "
              f"{s.z_std_um.values[m].mean():11.2f} "
              f"{np.nanmean(s.r2_streamwise.values[m]):8.4f} "
              f"{FOV / (f['peak'] / float(clips.loc[lab, 'fps'])):8.0f}")
    print("")
    zs, r2 = [], []
    for lab, _ in SERIES:
        s = chains[chains.clip_id == lab]
        m = s.n_det.values > MIN_TRACK
        zs.append(s.z_std_um.values[m].mean())
        r2.append(np.nanmean(s.r2_streamwise.values[m]))
    print(f"  pooled: sigma_z {np.mean(zs):.2f} um, R^2 {np.mean(r2):.4f}, "
          f"weighted sd {np.mean([FIT[l]['rel'] for l, _ in SERIES]) * 100:.1f}% "
          f"of U_c, transit {tr:.0f} frames")
    print("")


def eps_is_flattened(path):
    """Did the conversion rasterise the whole page instead of writing vectors?

    pdftops does that when it meets transparency, which PostScript cannot
    express.  The signature is an embedded image the size of the page; an
    image smaller than the page is not one -- fig_exp_qual embeds three.
    """
    bb, last = None, deque(maxlen=6)
    try:
        with open(path, "r", encoding="latin-1") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("%%BoundingBox:"):
                    v = line.split()[1:5]
                    try:
                        v = [float(t) for t in v]
                    except ValueError:
                        return False
                    bb = (v[2] - v[0], v[3] - v[1])
                elif "/ImageType" in line and bb:
                    for p in last:
                        m = re.match(r"\[\s*([0-9.]+)\s+0\s+0\s+([0-9.]+)", p)
                        if m and (float(m.group(1)) > 0.9 * bb[0] and
                                  float(m.group(2)) > 0.9 * bb[1]):
                            return True
                if line:
                    last.append(line)
    except OSError:
        return False
    return False


def save(fig, stem, tight=True):
    """EPS, as make_figures.py writes, plus a PNG for quick inspection.

    With usetex on, the EPS goes out through PDF and pdftops: matplotlib's
    own EPS path distils through Ghostscript's ps2write, which drops artists.
    Without pdftops, or without LaTeX, this falls back to a direct save.
    """
    os.makedirs(FIGS_DIR, exist_ok=True)
    out = os.path.join(FIGS_DIR, stem + ".eps")
    kw = dict(bbox_inches="tight") if tight else {}
    fig.savefig(out.replace(".eps", ".png"), dpi=300, **kw)
    via_pdf = False
    if _USETEX and _PDFTOPS:
        pdf = out.replace(".eps", ".pdf")
        fig.savefig(pdf, **kw)
        try:
            subprocess.run([_PDFTOPS, "-eps", pdf, out], check=True,
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            via_pdf = True
        except (OSError, subprocess.CalledProcessError):
            pass
        finally:
            if os.path.exists(pdf):
                os.remove(pdf)
    if not via_pdf:
        fig.savefig(out, **kw)
    plt.close(fig)
    print("wrote", out, "(+ .png)" + ("  [eps via pdftops]" if via_pdf else ""))
    if via_pdf and eps_is_flattened(out):
        print("  !! THE EPS IS ONE BITMAP, NOT VECTORS -- "
              "something in this figure is transparent, and "
              "PostScript has no alpha.  Find the alpha and "
              "paint the blended colour instead.")


FIGS = {
    "stats": fig_stats,
    "qual": fig_qual,
    "vel": fig_vel,
    "table": summary_table,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default="all",
                    help=f"comma list of {list(FIGS)} or 'all'")
    # Default to the repository's own tables; set to render one set of
    # tables against another.
    ap.add_argument("--tracks", default=TRACK_DIR, help="tracks/ to read")
    ap.add_argument("--out", default=FIGS_DIR, help="where figures go")
    ap.add_argument("--r2min", type=float, default=0.0,
                    help="drop tracks below this streamwise R^2; scales "
                         "with the speed, see fit_residual_um()")
    ap.add_argument("--residmax", type=float, default=0.0,
                    help="drop tracks whose straight-line residual exceeds "
                         "this many um")
    ap.add_argument("--minlen", type=int, default=MIN_TRACK,
                    help=f"a track is a chain longer than this, i.e. at "
                         f"least this many plus one (default {MIN_TRACK})")
    ap.add_argument("--svmax", type=float, default=0.0,
                    help="drop tracks whose fitted speed is less certain "
                         "than this, um/s")
    args = ap.parse_args()
    R2_MIN, RESID_MAX_UM, SV_MAX = args.r2min, args.residmax, args.svmax
    MIN_TRACK = args.minlen
    TRACK_DIR, FIGS_DIR = args.tracks, args.out
    which = list(FIGS) if args.fig == "all" else args.fig.split(",")
    for name in which:
        print(f"\n=== {name} ===")
        FIGS[name]()
    print("\nDone ->", FIGS_DIR)
