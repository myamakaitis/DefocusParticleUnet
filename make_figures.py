"""Publication figures.

Reproduces every figure from the repository contents:

    fig_calstack.eps      — both calibration stacks, five planes each
    fig_density_range.eps — 4 densities, low-noise top / high-noise bottom
    fig_input_patch.eps  — example network input (grayscale, pixel-crisp)
    fig_labels.eps       — ground-truth label channels with a detail view
    fig_qualitative.eps  — detections vs ground truth at 3 densities
    fig_detection.eps    — P / R / F1 vs density, low-/high-noise rows   (needs evaluate.py)
    fig_localization.eps — lateral (xy) & depth (z) error vs density,
                            RMSE + median, both noise levels              (needs evaluate.py)
    fig_pthr.eps         — best-F1 threshold vs density, both noise levels (needs evaluate.py)
    fig_zdetect.eps      — recall vs depth, training densities, both noise levels (needs evaluate.py)
    fig_zdetect_f1.eps   — F1 vs depth, same layout

Usage:
    python make_figures.py               # all figures
    python make_figures.py --fig density_range,labels
"""
import os
import glob
from itertools import combinations
import shutil
import argparse

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, ConnectionPatch, Circle
from mpl_toolkits.axes_grid1 import make_axes_locatable
from PIL import Image

import generate_synthetic as gen
import evaluate as ev
from pcnn import PeakCNN_UNet_4level_ConvNeXt, match_peaks

# ----------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR  = os.path.join(REPO_ROOT, "results", "figures")

# LaTeX text rendering when available, otherwise mathtext.  fontset "stix" is
# the serif math-italic for the labels that bypass usetex -- the multi-line
# fig_labels titles.
_USETEX = shutil.which("latex") is not None
plt.rcParams.update({"text.usetex": _USETEX, "font.family": "serif", "font.size": 12,
                     "mathtext.fontset": "stix"})
PCT = r"\%" if _USETEX else r"%"

DENS       = [0.002, 0.005, 0.01, 0.02]        # densities for the image panels
LN, HN     = gen.NOISE_LOW, gen.NOISE_HIGH
SIGMA_ADD  = float(np.sqrt(HN ** 2 - LN ** 2)) # extra noise: LN image → HN image
SEED       = 1234
CPU        = torch.device("cpu")
TRAIN_DENS = list(gen.TRAIN_PPPS.numpy())      # vlines marking training densities

XLABEL_FS = 17
TICK_FS   = 14


def render_patch(tile, n_peaks, device, seed):
    """Matched low-/high-noise patch with shared particle layout + 5-ch GT.

    Returns (img_ln, img_hn, gt, peaks); `peaks` is the exact (N, 4)
    [x, y, z, I] particle list, which — unlike `gt` — keeps close pairs.
    """
    torch.manual_seed(seed)
    psf = gen.build_psf_interpolator(device)
    img_ln, gt, peaks = gen.GenSampledPSFTile(psf, tile_size=tile, n_peaks=int(n_peaks),
                                              noise_sigma=LN, device=device, n_peak_std=0.0)
    img_hn = img_ln + SIGMA_ADD * torch.randn_like(img_ln)
    return img_ln, img_hn, gt, peaks


def _split_show(ax, img_ln, img_hn, vmax):
    """Top half = low noise, bottom half = high noise."""
    ax.imshow(img_ln, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
    hn = np.ma.masked_array(img_hn, mask=np.zeros(img_hn.shape, bool))
    hn.mask[: img_hn.shape[0] // 2, :] = True
    ax.imshow(hn, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")


# ----------------------------------------------------------------------------
# Calibration z-stack GIF
# ----------------------------------------------------------------------------
#: Half-width of the synthetic crop, in template pixels.
CAL_SYN_HALF = 64
#: Image-pixel ticks per row, symmetric about the particle.  Each panel is
#: scaled to its own maximum, linearly.
CAL_TICKS_SYN = (-32, 0, 32)
CAL_TICKS_EXP = (-20, 0, 20)
#: Where the experimental stack lives, and how many planes across to show.
EXP_CAL_DIR = os.path.join(REPO_ROOT, "templates", "Channel_cal")
CAL_NCOL = 5


def _synthetic_stack():
    """The MicroSIG stack, area-averaged down to image pixels.  Not cropped.

    The templates are rendered at PSF_XY_SCALE template pixels per image pixel;
    the experimental stack is already at one pixel per pixel.
    """
    stack = np.zeros((gen.NZ, gen.PSF_TILE_SIZE, gen.PSF_TILE_SIZE), np.float32)
    for i in range(gen.NZ):
        stack[i] = np.asarray(Image.open(
            os.path.join(gen.PSF_DIR, f"B{i + 1:05d}.tif")))
    n = int(round(gen.PSF_TILE_SIZE / gen.PSF_XY_SCALE))
    # Image.BOX is area averaging.
    out = np.stack([np.asarray(Image.fromarray(p).resize((n, n), Image.BOX))
                    for p in stack]).astype(np.float32)
    return out, np.linspace(0, 1, gen.NZ)


def _experimental_stack():
    """The measured stack, already at one template pixel per image pixel."""
    csv_path = os.path.join(EXP_CAL_DIR, "calibration.csv")
    if not os.path.exists(csv_path):
        return None, None
    z = pd.read_csv(csv_path).z_um.values.astype(np.float32)
    stack = np.stack([np.asarray(Image.open(
        os.path.join(EXP_CAL_DIR, f"B{i + 1:05d}.tif")))
        for i in range(len(z))]).astype(np.float32)
    # The shipped stack runs past the trained range by a bracketing plane,
    # which no particle is ever generated in.
    try:
        import generate_experimental as gexp
        lo, hi = gexp.Z_TRAINED_UM
        keep = (z >= lo - 1e-6) & (z <= hi + 1e-6)
        stack, z = stack[keep], z[keep]
    except Exception:
        pass
    return stack, z


def fig_calstack():
    """The two calibration stacks, sampled across depth.

    Top row the synthetic case, bottom row the experimental one, five planes
    each, evenly spaced through the depth range that case is trained over.
    Both rows are in image pixels, centred on the particle, each at its own
    extent; only the vertical axis is ticked.
    """
    syn, z_syn = _synthetic_stack()
    exp, z_exp = _experimental_stack()
    rows = [(syn, z_syn, r"$\mu$SIG", lambda v: rf"$z = {v:.2f}$",
             CAL_TICKS_SYN)]
    if exp is not None:
        rows.append((exp, z_exp, "experimental",
                     lambda v: rf"$z = {v:+.0f}$ $\mu$m", CAL_TICKS_EXP))
    else:
        print("  [calstack] templates/Channel_cal absent -- synthetic row only")

    fig, ax = plt.subplots(len(rows), CAL_NCOL, figsize=(7.16, 3.3), dpi=600,
                           squeeze=False, constrained_layout=True)
    for r, (stack, z, label, fmt, ticks) in enumerate(rows):
        idx = np.linspace(0, len(z) - 1, CAL_NCOL).round().astype(int)
        h = stack.shape[-1] / 2.0
        lim = max(abs(t) for t in ticks)
        for c, i in enumerate(idx):
            a = ax[r, c]
            im = stack[i]
            im = im / max(float(im.max()), 1e-12)
            a.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest",
                     extent=(-h, h, h, -h))
            # Frame the ticks, not the whole stored stamp.
            a.set_xlim(-lim, lim)
            a.set_ylim(lim, -lim)
            a.set_title(fmt(float(z[i])), fontsize=9, pad=3)
            a.set_xticks(())
            if c:
                a.set_yticks(())
            else:
                a.set_yticks(ticks)
                a.tick_params(labelsize=8)
        ax[r, 0].set_ylabel(label, fontsize=11)
        # Panel letter inside the frame; the title slot carries the depth.
        ax[r, 0].text(0.04, 0.96, f"({chr(97 + r)})", transform=ax[r, 0].transAxes,
                      color="w", fontsize=12, fontweight="bold",
                      va="top", ha="left")
    out = os.path.join(FIGS_DIR, "fig_calstack.eps")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".eps", ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out, "(+ .png)")


# ----------------------------------------------------------------------------
# Density-range panel (1 × 4)
# ----------------------------------------------------------------------------
def fig_density_range():
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), dpi=600)
    for i, (ax, ppp) in enumerate(zip(axes, DENS)):
        n = round(ppp * 128 * 128)
        img_ln, img_hn, _, _ = render_patch(128, n, CPU, SEED + i)
        ln, hn = img_ln.cpu().numpy(), img_hn.cpu().numpy()
        _split_show(ax, ln, hn, float(np.quantile(ln, 0.999)))
        ax.set_title(rf"$N_i = {ppp:g}$")
        ax.set_xticks(()); ax.set_yticks(())
    fig.tight_layout()
    out = os.path.join(FIGS_DIR, "fig_density_range.eps")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


# ----------------------------------------------------------------------------
# Example input patch + label channels (with a detail-view zoom)
# ----------------------------------------------------------------------------
PAN_TO = (0.70, 0.45)       # where the triplet goes, as a fraction of the patch
BS, SS = 20, 7              # closeup window sizes [px]: images / offsets row
BS_SHIFT = (4, -3)          # offset of the larger windows from the triplet centre [px]
DOT_R = 0.12                # radius of the true-centre dot in the offsets row [px]


def _tightest_triplet(peaks):
    """Centroid of the three particles with the smallest mutual separation."""
    xy = peaks[:, :2].cpu().numpy()
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    t = min(combinations(range(len(xy)), 3),
            key=lambda t: max(d[t[0], t[1]], d[t[0], t[2]], d[t[1], t[2]]))
    return xy[list(t)].mean(0)


def pan_patch(peaks, shift, tile, device, seed):
    """Re-render a patch with its particles moved by `shift` (integer px).

    Particles that leave the frame are dropped; the strip the original patch no
    longer covers is filled with fresh particles at the same density, so the
    panned view has no blank margin.  Same renderer and labels as
    generate_synthetic.GenSampledPSFTile (noise at LN).

    Returns (img, gt, peaks), as render_patch does.
    """
    hi = tile - 1
    n = peaks.shape[0]
    p = peaks.clone().to(device)
    p[:, :2] += torch.as_tensor(shift, dtype=p.dtype, device=device)
    p = p[(p[:, 0] >= 0) & (p[:, 0] <= hi) & (p[:, 1] >= 0) & (p[:, 1] <= hi)]

    # fresh particles outside the rectangle the original patch still covers
    x0, y0 = float(shift[0]), float(shift[1])
    ow = max(0.0, min(hi, x0 + hi) - max(0.0, x0))
    oh = max(0.0, min(hi, y0 + hi) - max(0.0, y0))
    n_new = int(round(n * (1.0 - ow * oh / hi ** 2)))
    g = torch.Generator().manual_seed(seed)
    cand = torch.rand(20 * n_new + 20, 4, generator=g)
    inside = ((cand[:, 0] * hi >= x0) & (cand[:, 0] * hi <= x0 + hi) &
              (cand[:, 1] * hi >= y0) & (cand[:, 1] * hi <= y0 + hi))
    new = cand[~inside][:n_new].to(device)
    sig = float(np.sqrt(np.log(1.0 + gen.I_STD ** 2)))
    mu = -0.5 * sig ** 2                                  # LogNormal, mean 1.0
    new = torch.stack([new[:, 0] * hi, new[:, 1] * hi, new[:, 2],
                       torch.exp(mu + sig * torch.randn(new.shape[0], generator=g).to(device))], dim=1)
    P = torch.cat([p, new])

    # accumulate interpolated PSFs, chunked (as in GenSampledPSFTile)
    psf = gen.build_psf_interpolator(device)
    yy, xx = torch.meshgrid(torch.arange(tile, device=device, dtype=torch.float32),
                            torch.arange(tile, device=device, dtype=torch.float32), indexing="ij")
    ys, xs, HW = yy.reshape(-1), xx.reshape(-1), tile * tile
    chunk = max(1, 4_000_000 // HW)
    img = torch.zeros(HW, device=device)
    with torch.no_grad():
        for s in range(0, P.shape[0], chunk):
            c = P[s:s + chunk]
            q = torch.stack([c[:, 2, None].expand(-1, HW),
                             ys[None] - c[:, 1, None], xs[None] - c[:, 0, None]], dim=-1)
            img += (c[:, 3, None] * psf(q)).sum(0)
    torch.manual_seed(seed)
    img = img.reshape(tile, tile) + LN * torch.randn(tile, tile, device=device)

    ip, iq = P[:, 0].round().long(), P[:, 1].round().long()
    gt = torch.stack(gen._make_gt_maps(P[:, 0], P[:, 1], ip, iq, P[:, 2], P[:, 3],
                                       tile, tile, gen.GT_SIGMA, gen.GT_WINDOW_SIZE, device))
    return img, gt, P


def fig_labels():
    # Slightly denser patch so a small closeup window can hold ~5 particles.
    N_PEAKS = 64
    img_ln, _, gt, peaks = render_patch(128, N_PEAKS, CPU, SEED)
    # Pan the patch so its tightest particle triplet sits where the closeups are.
    tri = _tightest_triplet(peaks)
    shift = np.round(np.array(PAN_TO) * 128 - tri)
    img_ln, gt, peaks = pan_patch(peaks, shift, 128, CPU, SEED)
    cx3, cy3 = tri + shift
    print(f"triplet at ({tri[0]:.1f},{tri[1]:.1f}) panned by {shift.astype(int).tolist()} -> ({cx3:.1f},{cy3:.1f})")
    img = img_ln.cpu().numpy()
    g = gt.cpu().numpy()
    prob, dp, dq, z = g[0], g[1], g[2], g[3]
    H, W = prob.shape
    vmax_img = float(np.quantile(img, 0.999))

    # standalone input patch (pixel-crisp) — also used as row 0 below
    fig, ax = plt.subplots(figsize=(4, 4), dpi=256)
    ax.imshow(img, cmap="gray", vmin=0, vmax=vmax_img, interpolation="nearest")
    ax.set_xticks(()); ax.set_yticks(()); ax.set_frame_on(False)
    out1 = os.path.join(FIGS_DIR, "fig_input_patch.eps")
    fig.savefig(out1, bbox_inches="tight", pad_inches=0); plt.close(fig)
    print("wrote", out1)

    THR, ACCENT, ACCENT2 = 0.15, "red", "deepskyblue"
    mask = prob > THR
    ys, xs = np.nonzero(mask)
    zcmap = plt.get_cmap("viridis").copy(); zcmap.set_bad("white")
    zm = np.ma.masked_array(z, mask=~mask)

    # Closeup windows centred on the triplet, edges on pixel edges (half-integers);
    # the offsets row (ZOOM_ROW) zooms in further.
    ZOOM_ROW = 2
    snap = lambda c, size: np.round(c - size / 2 - 0.5) + 0.5
    bx0, by0 = snap(cx3, BS) + BS_SHIFT[0], snap(cy3, BS) + BS_SHIFT[1]
    sx0, sy0 = snap(cx3, SS), snap(cy3, SS)

    def _row_window(r):
        return (sx0, sy0, SS, ACCENT2) if r == ZOOM_ROW else (bx0, by0, BS, ACCENT)

    row_titles = ("Grayscale Image\n[Input]",
                  "$p$\n[Channel 0]",
                  r"$(\Delta x, \Delta y)$" + "\n[Channels 1, 2]",   # raw math + real newline
                  "$z$\n[Channel 3]")
    letters = ("a)", "b)", "c)", "d)")

    # Pixel i is centred on coordinate i (the convention of the particle list and
    # of the offset channels), so its edges sit at i +/- 0.5.
    EXT = [-0.5, W - 0.5, H - 0.5, -0.5]

    # single column of a two-column paper: narrow, tall (4 rows x full/detail).
    fig, ax = plt.subplots(4, 2, figsize=(3.4, 6.4), dpi=300)

    def _cbar(a, mappable, show):
        cax = make_axes_locatable(a).append_axes("right", size="6%", pad=0.04)
        if show:
            cb = fig.colorbar(mappable, cax=cax); cb.ax.tick_params(labelsize=6)
        else:
            cax.axis("off")          # keep detail axes the same width across rows

    for r in range(4):
        full, det = ax[r, 0], ax[r, 1]
        wx0, wy0, ws, wc = _row_window(r)
        m = None
        for a in (full, det):
            if r == 0:
                a.imshow(img, cmap="gray", vmin=0, vmax=vmax_img, interpolation="nearest", extent=EXT)
            elif r == 1:
                m = a.imshow(prob, cmap="magma", vmin=0, vmax=1, interpolation="nearest", extent=EXT)
            elif r == 2:
                a.set_facecolor("white")
                # Arrows stop at the edge of a dot on the true centre, so tips
                # of neighbouring pixels do not touch.
                mag = np.hypot(dp[mask], dq[mask])
                keep = mag > DOT_R
                f = (mag[keep] - DOT_R) / mag[keep]
                a.quiver(xs[keep], ys[keep], dp[mask][keep] * f, dq[mask][keep] * f,
                         angles="xy", scale_units="xy", scale=1, color="k", width=0.01)
                for cx, cy in peaks[:, :2].numpy():
                    a.add_patch(Circle((cx, cy), DOT_R, facecolor="k", edgecolor="none", zorder=3))
            else:
                m = a.imshow(zm, cmap=zcmap, vmin=0, vmax=1, interpolation="nearest", extent=EXT)
            a.set_aspect("equal"); a.set_xticks(()); a.set_yticks(())
        full.set_xlim(EXT[0], EXT[1]); full.set_ylim(EXT[2], EXT[3])
        full.add_patch(Rectangle((wx0, wy0), ws, ws, fill=False, edgecolor=wc, linewidth=1.2))
        # mathtext (usetex=False) for the two-line titles: usetex does not
        # render a multi-line string.
        full.set_ylabel(row_titles[r], fontsize=9, rotation=90, labelpad=14, va="center", usetex=False)
        full.text(0.05, 0.95, letters[r], transform=full.transAxes, va="top", ha="left",
                  fontsize=14, fontweight="bold",
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1.5))
        det.set_xlim(wx0, wx0 + ws); det.set_ylim(wy0 + ws, wy0)
        if r in (ZOOM_ROW, 3):     # pixel edges: each arrow starts at a cell centre
            det.set_xticks(wx0 + np.arange(1, ws)); det.set_yticks(wy0 + np.arange(1, ws))
            det.grid(True, color="0.75" if r == ZOOM_ROW else "0.86", linewidth=0.6 if r == ZOOM_ROW else 0.25)
            det.set_axisbelow(True)
            det.tick_params(length=0, labelbottom=False, labelleft=False)
        for s in det.spines.values():
            s.set_edgecolor(wc); s.set_linewidth(1.4); s.set_visible(True)
        _cbar(det, m, show=(r in (1, 3)))

    fig.tight_layout(h_pad=0.15)
    for r in range(4):
        wx0, wy0, ws, wc = _row_window(r)
        for yc in (wy0, wy0 + ws):
            fig.add_artist(ConnectionPatch(xyA=(wx0 + ws, yc), coordsA=ax[r, 0].transData,
                                           xyB=(wx0, yc), coordsB=ax[r, 1].transData,
                                           color=wc, linewidth=0.7, zorder=5))

    out2 = os.path.join(FIGS_DIR, "fig_labels.eps")
    fig.savefig(out2, bbox_inches="tight"); plt.close(fig)
    print("wrote", out2)


# ----------------------------------------------------------------------------
# Qualitative results (256² inference, central 128² display — edge-effect free)
# ----------------------------------------------------------------------------
def _nearest_thr(det, ppp, ns):
    s = det[np.isclose(det.noise, ns)]
    i = (s.ppp - ppp).abs().idxmin()
    return float(s.loc[i, "Thr"])


def fig_qualitative():
    det = pd.read_csv(os.path.join(ev.RESULTS_DIR, "detection_metrics.csv"))
    model = PeakCNN_UNet_4level_ConvNeXt.load_checkpoint(ev.DEFAULT_CKPT, device=ev.device).to(ev.device).eval()
    lo, hi = 64, 192
    dens_q = [0.002, 0.008, 0.02]                       # 3 patches: low / medium / high density

    def central(xy):
        m = (xy[:, 0] >= lo) & (xy[:, 0] < hi) & (xy[:, 1] >= lo) & (xy[:, 1] < hi)
        return xy[m] - lo

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), dpi=600)
    for i, (ax, ppp) in enumerate(zip(axes, dens_q)):
        n = round(ppp * 256 * 256)
        img_ln, img_hn, _, peaks = render_patch(256, n, ev.device, SEED + 100 + i)

        gt_xy, _ = ev.gt_peaks_xyz(peaks.to(ev.device))
        pr_ln, _, _ = ev.pred_peaks_xyz(ev.model_predict(model, img_ln), _nearest_thr(det, ppp, LN))
        pr_hn, _, _ = ev.pred_peaks_xyz(ev.model_predict(model, img_hn), _nearest_thr(det, ppp, HN))

        gtc = central(gt_xy.cpu()); plc = central(pr_ln.cpu()); phc = central(pr_hn.cpu())
        ln = img_ln.cpu().numpy()[lo:hi, lo:hi]
        hn = img_hn.cpu().numpy()[lo:hi, lo:hi]
        _split_show(ax, ln, hn, float(np.quantile(ln, 0.999)))

        # ground truth (cyan circles) and predictions (red x); top half = low
        # noise, bottom half = high noise.
        ax.scatter(gtc[:, 0], gtc[:, 1], s=33, marker="o", facecolors="cyan",
                   edgecolors="black", linewidths=0.3, zorder=3)
        top = plc[plc[:, 1] < 64]; bot = phc[phc[:, 1] >= 64]
        ax.scatter(top[:, 0], top[:, 1], s=44, color="orangered", marker="x", linewidth=1.4, zorder=4)
        ax.scatter(bot[:, 0], bot[:, 1], s=44, color="orangered", marker="x", linewidth=1.4, zorder=4)

        ax.axhline(64, color="white", linewidth=1.5, zorder=5)    # low- / high-noise divider

        ax.set_title(rf"$N_i = {ppp:g}$")
        ax.set_xticks(()); ax.set_yticks(()); ax.set_frame_on(False)
        ax.set_xlim(0, 128); ax.set_ylim(128, 0)
    fig.tight_layout()
    out = os.path.join(FIGS_DIR, "fig_qualitative.eps")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


# ----------------------------------------------------------------------------
# Detection + localization metrics vs density
# ----------------------------------------------------------------------------
# Compact single-column journal figures: 2 rows x 1 col.
NOISE_TITLES = {
    "LN": r"low noise ($\sigma_w = 2.5\mathrm{e}{-}3$)",
    "HN": r"high noise ($\sigma_w = 6.25\mathrm{e}{-}2$)",
}
LABEL_FS, TK_FS, LEG_FS = 11, 9, 8


# Density-axis ticks: decades and their 3x multiples.  Localization has
# synthetic data only (>= 1e-3), so it drops the 3e-4 tick.
XTICKS  = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
XLABELS = [r"$3{\times}10^{-4}$", r"$10^{-3}$", r"$3{\times}10^{-3}$",
           r"$10^{-2}$", r"$3{\times}10^{-2}$"]
XTICKS_LOC, XLABELS_LOC = XTICKS[1:], XLABELS[1:]


def _density_xaxis(a, xlim, ticks=XTICKS, labels=XLABELS):
    a.set_xscale("log"); a.set_xlim(*xlim)
    a.set_xticks(ticks); a.set_xticklabels(labels)
    a.set_xticks([], minor=True)
    a.tick_params(labelsize=TK_FS)


def fig_metrics():
    det = pd.read_csv(os.path.join(ev.RESULTS_DIR, "detection_metrics.csv"))
    reg = pd.read_csv(os.path.join(ev.RESULTS_DIR, "localization_metrics.csv"))
    sig_path = os.path.join(ev.RESULTS_DIR, "microsig_metrics.csv")
    sig = pd.read_csv(sig_path).sort_values("ppp") if os.path.exists(sig_path) else None

    # ---- detection: rows = noise level; P / R / F1 together on one axis ------
    #      metric -> linestyle, noise level -> colour and marker.  The MicroSIG
    #      reference is overlaid on the high-noise panel only.  The panels share
    #      the x-axis, and only the mu-SIG points sit left of 1e-3.
    metric_styles = [("F1", "-"), ("Precision", "--"), ("Recall", ":")]
    
    noise_colors = {"LN": "navy", "HN":"darkorange"}
    noise_marker = {"LN": "o", "HN":"s"}
    
    fig, ax = plt.subplots(2, 1, figsize=(3.6, 5.0), dpi=600, sharex=True)
    for a, (tag, ns) in zip(ax, (("HN", HN), ("LN", LN))):
        a.vlines(TRAIN_DENS, 0, 2, color="#52C9E8", linewidth=2.2, zorder=-1)
        s = det[np.isclose(det.noise, ns)].sort_values("ppp")
        for metric, ls in metric_styles:
            a.plot(s.ppp, s[metric], ms=4, ls=ls, color=noise_colors[tag], marker=noise_marker[tag])
            if sig is not None and tag == "HN":
                a.plot(sig.ppp, sig[metric], marker="^", ms=4, ls=ls, color="limegreen")
        _density_xaxis(a, (1.5e-4, 0.06)); a.set_ylim(0.4, 1.01); a.grid(True)
        a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        a.set_ylabel("score", fontsize=LABEL_FS)
        #a.set_title(NOISE_TITLES[tag], fontsize=LABEL_FS)
    ax[1].set_xlabel(r"$N_i$ [ppp]", fontsize=LABEL_FS)
    handles = [
        Line2D([0], [0], color="k", ls="--", label=r"$P$"),
		Line2D([0], [0], color="k", ls="-",  label=r"$F_1$"),
        Line2D([0], [0], color="k", ls=":",  label=r"$R$"),
        Line2D([0], [0], color="limegreen", marker='^', ls="-", label=r"$\mu$SIG"),
        Line2D([0], [0], color="darkorange", marker='s', ls="-", label=r"$\sigma_w{=}6.25\mathrm{e}{-}2$"),
        Line2D([0], [0], color="navy", marker='o', ls="-", label=r"$\sigma_w{=}2.5\mathrm{e}{-}3$"),
    ]
    ax[1].legend(handles=handles, fontsize=LEG_FS, ncol=2, loc="lower left",
                 columnspacing=1.0, handlelength=1.6)
    fig.tight_layout()
    out = os.path.join(FIGS_DIR, "fig_detection.eps")
    fig.savefig(out); plt.close(fig); print("wrote", out)

    # ---- localization: row 0 = lateral (xy), row 1 = depth (z) --------------
    #      both noise levels; RMSE (solid) and median (dashed).
    noises = [(LN, "LN"), (HN, "HN")]

    fig, ax = plt.subplots(2, 1, figsize=(3.6, 5.0), dpi=600, sharex=True)
    for ns, c in noises:
        s = reg[np.isclose(reg.noise, ns)].sort_values("ppp")
        ax[0].plot(s.ppp, s.xy_rmse,       "-",  ms=3, color=noise_colors[c], marker=noise_marker[c])
        ax[0].plot(s.ppp, s.xy_median,     "--", ms=3, color=noise_colors[c], marker=noise_marker[c])
        ax[1].plot(s.ppp, 100.0 * s.z_rmse,   "-",  ms=3, color=noise_colors[c], marker=noise_marker[c])
        ax[1].plot(s.ppp, 100.0 * s.z_median, "--", ms=3, color=noise_colors[c], marker=noise_marker[c])
    ax[0].set_ylabel(r"$\varepsilon_{xy}$ [px]", fontsize=LABEL_FS)
    ax[0].set_ylim(0, 0.5); ax[0].set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax[1].set_ylabel(r"$\varepsilon_z$ [" + PCT + "]", fontsize=LABEL_FS)
    ax[1].set_ylim(0, 12.5); ax[1].set_yticks([0, 2.5, 5, 7.5, 10, 12.5])
    for a in ax:
        a.vlines(TRAIN_DENS, 0, 50, color="#52C9E8", linewidth=2.2, zorder=0)
        _density_xaxis(a, (0.0009, 0.055), XTICKS_LOC, XLABELS_LOC); a.grid(True)
    ax[1].set_xlabel(r"$N_i$ [ppp]", fontsize=LABEL_FS)
    ax[1].legend(handles=[
        Line2D([0], [0], marker='s', ms=3, color="darkorange",     ls="-", label=r"$\sigma_w{=}6.25\mathrm{e}{-}2$"),
        Line2D([0], [0], marker='o', ms=3, color="navy", ls="-", label=r"$\sigma_w{=}2.5\mathrm{e}{-}3$"),
        
        Line2D([0], [0], color="k",         ls="-", label="RMSE"),
        Line2D([0], [0], color="k",         ls="--", label="median"),
    ], fontsize=LEG_FS, ncol=2, loc="upper left")
    fig.tight_layout()
    out = os.path.join(FIGS_DIR, "fig_localization.eps")
    fig.savefig(out); plt.close(fig); print("wrote", out)


def fig_zdetect():
    """Recall and F1 against depth on the synthetic eval set, at the three
    training densities and both noise levels (low solid, high dashed).  Each
    density / noise pair uses its own best-F1 threshold.

    Per depth bin, true positives and misses are binned by true z and false
    positives by detected z; F1 = 2 TP / (2 TP + FP + FN).
    """
    det = pd.read_csv(os.path.join(ev.RESULTS_DIR, "detection_metrics.csv"))
    model = PeakCNN_UNet_4level_ConvNeXt.load_checkpoint(ev.DEFAULT_CKPT, device=ev.device).to(ev.device).eval()
    NB = 10
    edges = np.linspace(0.0, 1.0, NB + 1)
    cen = 0.5 * (edges[1:] + edges[:-1])
    dens = [float(v) for v in TRAIN_DENS]
    cols = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(dens)))
    styles = ((LN, "-", "o"), (HN, "--", "s"))

    def binned(z):
        return np.clip(np.digitize(z, edges) - 1, 0, NB - 1)

    curves = {}                                   # (ppp, noise) -> (recall, F1) per bin
    for ppp in dens:
        for ns, _, _ in styles:
            thr = _nearest_thr(det, ppp, ns)
            folder = os.path.join(ev.EVAL_DIR, f"{ppp:.3f}ppp", f"{ns:.4f}Noise")
            z_gt, z_hit, z_fp = [], [], []
            for n in range(ev.EVAL_SAMPLES):
                data = np.load(os.path.join(folder, f"case{n:04d}.npz"))
                gt_xy, gt_z = ev.gt_peaks_xyz(torch.from_numpy(data["peaks"]).float().to(ev.device))
                pr_xy, _, pr_z = ev.pred_peaks_xyz(ev.model_predict(model, torch.from_numpy(data["img"]).float()), thr)
                m = match_peaks(gt_xy, pr_xy, ev.DIST_THRESH)[4].cpu().numpy() if len(pr_xy) else np.empty((0, 2), int)
                hit = np.zeros(len(gt_z), bool); hit[m[:, 1]] = True
                fp = np.ones(len(pr_xy), bool); fp[m[:, 0]] = False
                z_gt.append(gt_z.cpu().numpy()); z_hit.append(hit)
                z_fp.append(pr_z.cpu().numpy()[fp])
            z_gt, z_hit, z_fp = map(np.concatenate, (z_gt, z_hit, z_fp))
            bg = binned(z_gt)
            tp = np.bincount(bg[z_hit], minlength=NB).astype(float)
            fn = np.bincount(bg[~z_hit], minlength=NB).astype(float)
            fpk = np.bincount(binned(z_fp), minlength=NB).astype(float)
            curves[(ppp, ns)] = (tp / (tp + fn), 2 * tp / (2 * tp + fpk + fn))
            print(f"  ppp={ppp:.3f} noise={ns:.4f} thr={thr:.3f}: R={tp.sum() / (tp + fn).sum():.3f} "
                  f"F1={2 * tp.sum() / (2 * tp.sum() + fpk.sum() + fn.sum()):.3f}")

    def draw(k, ylabel, name):
        fig, ax = plt.subplots(figsize=(3.0, 3.0), dpi=600)
        handles = []
        for ppp, c in zip(dens, cols):
            for ns, ls, mk in styles:
                ax.plot(curves[(ppp, ns)][k], cen, ls, marker=mk, ms=3.4, lw=1.2, color=c)
            handles.append(Line2D([0], [0], color=c, lw=1.2, label=rf"${ppp:g}$"))
        # Colour keys the density, symbol and dash the noise level.
        handles += [Line2D([], [], ls="none", label=r"$\sigma_w$"),
                    Line2D([0], [0], color="0.35", lw=1.2, ls="-", marker="o", ms=3.4, label=r"$2.5\mathrm{e}{-}3$"),
                    Line2D([0], [0], color="0.35", lw=1.2, ls="--", marker="s", ms=3.4, label=r"$6.25\mathrm{e}{-}2$")]
        ax.set_xlabel(ylabel, fontsize=LABEL_FS)
        ax.set_ylabel(r"$z$", fontsize=LABEL_FS)
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1)
        ax.tick_params(labelsize=TK_FS); ax.grid(True)
        ax.legend(handles=handles, fontsize=LEG_FS, loc="center left", bbox_to_anchor=(0.0, 0.6),
                  handlelength=1.5, labelspacing=0.25, title=r"$N_i$", title_fontsize=LEG_FS,
                  facecolor="white", edgecolor="none", framealpha=1.0)
        fig.tight_layout()
        out = os.path.join(FIGS_DIR, name)
        fig.savefig(out); plt.close(fig); print("wrote", out)

    draw(0, r"$R$", "fig_zdetect.eps")
    draw(1, r"$F_1$", "fig_zdetect_f1.eps")


def fig_pthr():
    """Best-F1 threshold p_thr against density, both noise levels."""
    det = pd.read_csv(os.path.join(ev.RESULTS_DIR, "detection_metrics.csv"))
    fig, ax = plt.subplots(figsize=(3.6, 2.6), dpi=600)
    ax.vlines(TRAIN_DENS, 0, 1, color="#52C9E8", linewidth=2.2, zorder=-1)
    for tag, ns, c, mk in (("LN", LN, "navy", "o"), ("HN", HN, "darkorange", "s")):
        s = det[np.isclose(det.noise, ns)].sort_values("ppp")
        ax.plot(s.ppp, s.Thr, ms=4, color=c, marker=mk, ls="-")
    _density_xaxis(ax, (0.0009, 0.055), XTICKS_LOC, XLABELS_LOC)
    ax.set_ylim(0.3, 0.5); ax.grid(True)
    ax.set_xlabel(r"$N_i$ [ppp]", fontsize=LABEL_FS)
    ax.set_ylabel(r"$p_{\mathrm{thr}}$", fontsize=LABEL_FS)
    ax.legend(handles=[
        Line2D([0], [0], marker="s", ms=3, color="darkorange", ls="-", label=r"$\sigma_w{=}6.25\mathrm{e}{-}2$"),
        Line2D([0], [0], marker="o", ms=3, color="navy", ls="-", label=r"$\sigma_w{=}2.5\mathrm{e}{-}3$"),
    ], fontsize=LEG_FS, loc="lower left")
    fig.tight_layout()
    out = os.path.join(FIGS_DIR, "fig_pthr.eps")
    fig.savefig(out); plt.close(fig); print("wrote", out)


FIGS = {
    "calstack": fig_calstack,
    "density_range": fig_density_range,
    "labels": fig_labels,
    "qualitative": fig_qualitative,
    "metrics": fig_metrics,
    "pthr": fig_pthr,
    "zdetect": fig_zdetect,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default="all", help=f"comma list of {list(FIGS)} or 'all'")
    ap.add_argument("--cpu", action="store_true", help="run the networks on the CPU")
    args = ap.parse_args()
    if args.cpu:
        ev.device = torch.device("cpu")
    os.makedirs(FIGS_DIR, exist_ok=True)
    which = list(FIGS) if args.fig == "all" else args.fig.split(",")
    for name in which:
        print(f"\n=== {name} ===")
        FIGS[name]()
    print("\nDone ->", FIGS_DIR)
