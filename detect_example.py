"""Run the network on the shipped patches and write them as detections.

The step above track_experimental.py, demonstrated on the 100 frames of each
clip that ship.  The files in experimental/detections/ cover all 2000 frames of
each clip and are shipped rather than regenerated, the patches for them being
81 MB per clip.

Writes example_data/det_<clip>.npz in the format track_experimental.py reads,
and compares each against the head of the shipped file.

Usage:
    python detect_example.py
    python detect_example.py --clip C_04
"""
import os
import glob
import argparse

import numpy as np
import torch
import tifffile

from pcnn import PeakCNN_UNet_4level_ConvNeXt, get_peaks_z_nms

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.join(REPO_ROOT, "experimental")
PATCH_DIR = os.path.join(EXP_DIR, "patches")
DET_DIR = os.path.join(EXP_DIR, "detections")
OUT_DIR = os.path.join(REPO_ROOT, "example_data")
CKPT = os.path.join(REPO_ROOT, "network",
                    "Experimental_PCNN_net00_Epoch00100.pth")

SIDE = 288              # patch side, px
THR = 0.5               # operating point; detections above it are written
THR_MIN = 0.05          # peaks are extracted down to here so the counts cover
COUNT_THRS = (0.3, 0.5, 0.7)

#: Pixel scale, micrometres per pixel:
#:     M(z) = MAG_UM_PER_PX + MAG_DZ_PER_UM * (z - MAG_Z_REF)
#: A linear fit to the calibrated map of this view, differentiated on a 9x9
#: grid over the crop at 11 depths spanning the channel: 0.9598 um/px at the
#: deep wall, 0.9378 at the centreline, 0.9110 at the shallow wall, 0.09% rms
#: about the fit.  Across the field the distortion the fit does not carry is
#: +-1.5% rms.
MAG_UM_PER_PX = 0.9368
MAG_DZ_PER_UM = -0.000983
MAG_Z_REF = -34.2


def peaks_to_world(pq, z_um):
    """Peak pixels to world micrometres, origin at the centre of the patch.

    ``pq`` column 0 is the sub-pixel column and column 1 the sub-pixel row, as
    get_peaks_z_nms emits them.  Row maps to -x, streamwise; column to -y,
    span.  Depth is the network's own and does not pass through the scale.
    """
    m = MAG_UM_PER_PX + MAG_DZ_PER_UM * (z_um - MAG_Z_REF)
    c = SIDE / 2.0
    return np.stack([-(pq[:, 1] - c) * m, -(pq[:, 0] - c) * m, z_um], axis=1)


def detect_clip(lab, model, z0, z1):
    """Detections over every shipped patch of one clip."""
    files = sorted(glob.glob(os.path.join(PATCH_DIR, lab, "frame_*.tif")))
    if not files:
        raise SystemExit(f"{os.path.join(PATCH_DIR, lab)}: no patches")
    XYZ, PR, cnt, counts = [], [], [], []
    for f in files:
        img = tifffile.imread(f).astype(np.float32)
        x = torch.from_numpy(img)
        x = (x - x.mean()) / x.std().clamp(min=1e-8)
        with torch.no_grad():
            out = model(x[None, None])[0]
        pq, prob, zn = get_peaks_z_nms(out, thr=THR_MIN)
        pq, prob = pq.numpy(), prob.numpy()
        z_um = zn.numpy() * (z1 - z0) + z0
        counts.append([int((prob > t).sum()) for t in COUNT_THRS])
        keep = prob > THR
        XYZ.append(peaks_to_world(pq[keep], z_um[keep]))
        PR.append(prob[keep])
        cnt.append(int(keep.sum()))
    return (np.concatenate(XYZ).astype(np.float32),
            np.concatenate(PR).astype(np.float32),
            np.asarray(cnt, np.int64),
            np.asarray(counts, np.int32).T)


def compare(lab, xyz, cnt):
    """Report this clip against the head of the shipped detection file."""
    path = os.path.join(DET_DIR, f"det_{lab}.npz")
    if not os.path.exists(path):
        print(f"  {path} absent -- nothing to compare against")
        return 0, 1
    with np.load(path) as d:
        ref_xyz, ref_cnt = d["xyz"], d["cnt"]
        s0, step = int(d["s0"]), int(d["step"])
    n = len(cnt)
    same = int((ref_cnt[:n] == cnt).sum())
    a = ref_xyz[:int(ref_cnt[:n].sum())]
    b = xyz[:int(cnt.sum())]
    dmax = float(np.abs(a - b).max()) if a.shape == b.shape else float("nan")
    print(f"  {same}/{n} frames match the shipped count, "
          f"max |difference| {dmax:.2e} um")
    return s0, step


def main(clips):
    os.makedirs(OUT_DIR, exist_ok=True)
    model = PeakCNN_UNet_4level_ConvNeXt.load_checkpoint(CKPT).eval()
    z0, z1 = model.meta["z_range"]
    print(f"{CKPT}\n  depth range {z0:+.2f} .. {z1:+.2f} um")

    for lab in clips:
        xyz, prob, cnt, counts = detect_clip(lab, model, z0, z1)
        print(f"{lab}: {len(cnt)} patches, {len(xyz)} detections above "
              f"{THR:.2f} ({len(xyz) / len(cnt):.1f} per frame)")
        s0, step = compare(lab, xyz, cnt)
        out = os.path.join(OUT_DIR, f"det_{lab}.npz")
        np.savez_compressed(
            out, xyz=xyz, prob=prob, cnt=cnt,
            s0=np.int64(s0), step=np.int64(step), thr=np.float32(THR),
            count_thresholds=np.array(COUNT_THRS, dtype=np.float32),
            counts_per_frame=counts)
        print(f"  wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="", help="one clip, default all five")
    args = ap.parse_args()
    labs = ([args.clip] if args.clip
            else sorted(os.path.basename(p)
                        for p in glob.glob(os.path.join(PATCH_DIR, "C_*"))))
    main(labs)
