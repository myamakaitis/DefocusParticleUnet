# Detection and three-dimensional localization of defocused particle images with convolutional U-nets

Training and evaluation code for a convolutional neural network that detects
and localizes (x, y, z) defocused particle images, using a calibration stack as
the point-spread-function model.

The network is a compact (~140k parameter) 4-level ConvNeXt-V2 U-Net that maps
a grayscale image to five output channels per pixel:

| channel | meaning |
|---|---|
| 0 | peak-probability logits |
| 1, 2 | sub-pixel offsets (dp, dq) in pixel units |
| 3 | depth z ∈ [0, 1] |
| 4 | unused |

Training targets use soft Gaussian probability labels (σ = 0.75 px) rather than
one-hot pixels, with a focal classification loss and soft-mask-weighted
regression losses.

Every generated case also stores `peaks`, the exact (N, 4) `[x, y, z, I]`
particle list that was rendered. The label maps are the training target;
`peaks` is the evaluation ground truth.

## Two cases

The network, the labels and the loss are the same in both. The imaging model
the training data is drawn from differs:

| | `synthetic` | `experimental` |
|---|---|---|
| PSF | `templates/SingleParticle_cal`, 51 planes at 256², MicroSIG-rendered at 2.5 template px per image px | `templates/Channel_cal`, 31 planes at 49², measured on one aperture of a calibration target, at image scale |
| depth | dimensionless | micrometres, −68.08 to +5.00 |
| noise | white Gaussian at two fixed levels | Poisson shot on the particles, plus a background read and fixed pattern sampled from a dark run (`templates/Channel_dark/dark_pool.npz`) |
| checkpoint | `network/Defocus_PCNN_net00_Epoch00100.pth` | `network/Experimental_PCNN_net00_Epoch00100.pth` |

Stored labels are normalized to [0, 1] in both cases. Each checkpoint records
the depth range it was trained over under `meta`, and the same network output
means a different depth under a different range:

```python
ck = torch.load("network/Experimental_PCNN_net00_Epoch00100.pth", map_location="cpu")
ck["meta"]        # {'case': 'experimental', 'z_range': [-68.08, 5.0]}
```

## Repository layout

```
pcnn/                         standalone module (network, metrics, interpolation)
templates/SingleParticle_cal/ 51-plane MicroSIG single-particle stack (B00001–B00051.tif)
templates/Channel_cal/        31-plane measured z-stack + calibration.csv (plane depths, µm)
templates/Channel_dark/       dark_pool.npz — sampled sensor read and fixed-pattern noise
network/                      the two trained checkpoints
example_data/                 one synthetic test case per noise level (.npz)
                              with a grayscale .png preview of each image,
                              and the output of detect_example.py
experimental/patches/         100-frame excerpt of each clip, 288 px, int16
experimental/detections/      network peaks over all 2000 frames of each clip (.npz)
experimental/tracks/          clips.csv, chains.csv, depth_profile.csv
results/                      metrics CSVs; figures are rendered into figures/

generate_synthetic.py         synthesize the synthetic training + evaluation datasets
generate_experimental.py      the same, from the measured PSF and dark frames
train.py                      train the network (--case synthetic | experimental)
evaluate.py                   detection / localization metrics on the synthetic eval set
detect_example.py             run the network on the shipped patches -> detections
track_experimental.py         the linking rule, and the tables it writes
make_figures.py               reproduce the synthetic publication figures
make_figures_experimental.py  reproduce the experimental figures and the yield table
```

## Setup

```
pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended for data generation and training.
Figures render with LaTeX text when a `latex` executable is on PATH, and fall
back to matplotlib's mathtext otherwise.

## Reproducing the synthetic results

```
# 1. Synthesize data
#    train: 3 densities x 2 noise levels x 5000 tiles at 256^2  (~30 GB)
#    eval : 15 densities x 2 noise levels x 32 tiles at 512^2
python generate_synthetic.py
python generate_synthetic.py --split eval   # evaluation set only
python generate_synthetic.py --examples     # refresh example_data/ only

# 2. Train (optional — the final trained network is included)
#    Loads the full training set into RAM (~47 GB); checkpoints go to network/runs/
python train.py                           # --case synthetic is the default

# 3. Evaluate on the synthetic test grid (and the MicroSIG set, if present)
#    -> results/detection_metrics.csv, results/localization_metrics.csv,
#       results/microsig_metrics.csv
python evaluate.py                        # uses network/Defocus_PCNN_net00_Epoch00100.pth
python evaluate.py --ckpt network/runs/<run>/<checkpoint>.pth

# 4. Figures -> results/figures/
python make_figures.py
```

The MicroSIG benchmark frames (DefocusTracking JP-MST01-21), are not redistributed here; download them from
<https://defocustracking.com/Datasets/JP-MST01-21.zip> and unpack them into
`data/microsig/`, or point `evaluate.py` elsewhere with the `MICROSIG_DIR`
environment variable or `--microsig-dir`. If the directory is absent, evaluation
simply skips the MicroSIG metrics and the detection figure omits the μSIG
overlay.

| file | content |
|---|---|
| `fig_calstack.eps` | both calibration stacks, five planes each across the depth that case is trained over |
| `fig_density_range.eps` | example images at 4 seeding densities (top: low noise, bottom: high noise) |
| `fig_input_patch.eps` | example network input patch |
| `fig_labels.eps` | ground-truth label channels with a detail view |
| `fig_qualitative.eps` | detections (red ×) vs ground truth (cyan ○) at 3 densities; top half low-noise, bottom half high-noise (white divider) |
| `fig_detection.eps` | precision / recall / F1 vs seeding density (low-noise / high-noise rows), with the MicroSIG results overlaid |
| `fig_localization.eps` | lateral (xy) and depth (z) localization error vs seeding density — RMSE and median, both noise levels |

The image-only figures (`calstack`, `density_range`, `labels`) need no data or
model; `qualitative` and the metric figures require steps 1 and 3.
`fig_calstack` draws its lower row from `templates/Channel_cal`, and omits it
with a warning if that stack is absent.

## Reproducing the experimental results

```
# 1. Synthesize data from the measured PSF and the dark pool
#    -> data/experimental/{train,eval}/
python generate_experimental.py
python generate_experimental.py --split eval

# 2. Train (optional — the trained network is included)
python train.py --case experimental

# 3. Link the shipped detections -> experimental/tracks/
python track_experimental.py

# 4. Figures and the yield table -> results/figures/
python make_figures_experimental.py
python make_figures_experimental.py --fig stats,table

# and, to see the step that produced the detections, on the frames that ship
#    -> example_data/det_<clip>.npz
python detect_example.py
```

| file | content |
|---|---|
| `fig_exp_stats.eps` | (a) detections per frame against concentration at three thresholds, with a slope-1 guide; (b) the depth histogram, detected and tracked |
| `fig_exp_qual.eps` | one frame per concentration, detections as crosses coloured by predicted depth |
| `fig_vel_profile.eps` | velocity profile heat map, one panel per concentration |
| *(printed)* | the yield table, as text and as a single-column LaTeX table, which needs `\usepackage{makecell}` |

Steps 3 and 4 do not depend on steps 1 and 2. The chain that produces the
experimental figures runs entirely inside the repository:

```
experimental/patches/  + network/   --(detect_example.py)--> example_data/
experimental/detections/            --(track_experimental.py)--> experimental/tracks/
experimental/tracks/   + patches/   --(make_figures_experimental.py)--> results/figures/
```

Only the first arrow is shipped rather than run: the detections cover 2000
frames of each clip and 100 frames of each ship, so `experimental/detections/`
is distributed and `detect_example.py` demonstrates the step that made it.
Running it on the frames that do ship reproduces the corresponding rows of
`experimental/detections/` exactly, to the last bit of the stored float32.

`evaluate.py` covers the synthetic grid only; there is no ground truth for the
clips, and what the yield table reports is internal consistency.

## The experimental clips

Five recordings of flow through a machined microchannel, 50 µm deep, at nominal
seeding concentrations 1×, 2×, 4×, 8× and 16×. Frames are cropped to 288 px and
background subtracted, and each clip contributes 2000 frames. The pixel scale
runs 0.911 µm/px at the shallow wall to 0.960 at the deep one, 0.937 at the
centreline.

The five were not acquired at one flow rate. The `frame_step` column of
`clips.csv` is the decimation applied to compensate, and brings the per-frame
displacement to about half a pixel at the centreline in all five. A velocity in
µm/s is therefore not comparable between clips; displacement per linked frame
pair is.

The raw recordings are not redistributed. `experimental/` holds what the
figures read:

| | |
|---|---|
| `patches/<clip>/frame_####.tif` | the first 100 frames, 288², int16 |
| `detections/det_<clip>.npz` | peaks over all 2000 frames — `xyz` in world µm (x streamwise, y span, z depth, origin at the centre of the patch), `prob`, per-frame counts `cnt`, and the extraction threshold |
| `tracks/clips.csv` | one row per clip: concentration, frame step, fps, detections per frame at three thresholds, median detected depth |
| `tracks/chains.csv` | one row per linked chain: length, span, streamwise velocity, depth median and scatter, straight-line fit R², its residual, and the standard error of the fitted speed |
| `tracks/depth_profile.csv` | detected and tracked depth histograms at 1 µm |

### Linking

`track_experimental.py` holds the rule the shipped tracks were produced under,
and writes the three tables. For each detection in frame *k*, take the nearest
detection in frame *k+1*; keep the pair if it is also the nearest one looking
backwards and within the gate.
Chains of such pairs are the tracks. There is no motion model and no gap
closing: a detection missing for one frame ends its chain.

Distances are Mahalanobis with a diagonal covariance — each axis divided by its
own σ — so the gate is a number of standard deviations rather than a length.
`SIGMA_UM` holds the values used to produce the shipped tables. They are
declared rather than measured, and quoted to one significant figure: they are
estimates, and set the relative weight of the three axes. The gate is 6σ.

`python track_experimental.py` rebuilds `clips.csv`, `chains.csv` and
`depth_profile.csv` from `experimental/detections/`; the shipped tables are its
output.

### What counts as a track

A track is a chain of at least 16 detections (`MIN_TRACK = 15`, applied as
`n > MIN_TRACK`), set in `make_figures_experimental.py` and applied there
rather than in the linker, which keeps chains down to 2. It discards 74% of
the chains and 13% of the detections. `track_experimental.MIN_TRACK` carries
the same number, for the tracked column of `depth_profile.csv`.

`--minlen` overrides it. The track-quality cuts `--r2min`, `--residmax` and
`--svmax` are off by default; `--r2min` scales with the speed, the other two do
not.

Channel walls on these figures come from the velocity, not the machining: the
vertex of each clip's length-weighted parabolic fit of |u| against z, ±25 µm.

## Example data

`example_data/` holds the output of `detect_example.py` — one `det_<clip>.npz`
per experimental clip, the 100 shipped frames of each in the format
`track_experimental.py` reads — and one full 512² evaluation-style test case
per noise level
(σₙ = 2.5e-3 and 6.25e-2) at a seeding density of 0.005 particles per pixel,
each with a grayscale preview PNG for a quick visual check. Each `.npz`
contains `img` (H × W float32), `gt` (5 × H × W float32, channels as above),
and `peaks` (N × 4 float32, `[x, y, z, I]` -- the exact particle list).
They are copied straight out of the generated evaluation set by
`python generate_synthetic.py --examples`, which also rewrites the preview PNGs.

Minimal usage:

```python
import numpy as np, torch
from pcnn import PeakCNN_UNet_4level_ConvNeXt, get_peaks_z_nms

case = np.load("example_data/case_0.005ppp_0.0025Noise_low_noise.npz")
img = torch.from_numpy(case["img"]).float()
img = (img - img.mean()) / img.std()          # per-sample z-score

model = PeakCNN_UNet_4level_ConvNeXt.load_checkpoint("network/Defocus_PCNN_net00_Epoch00100.pth").eval()
with torch.no_grad():
    out = model(img[None, None])[0]

xy, prob, z = get_peaks_z_nms(out, thr=0.5)   # [N,2] peak coords, prob, depth
```

The experimental checkpoint is loaded the same way; its `z` is in [0, 1] and is
scaled by `model.meta["z_range"]` to give micrometres.

## Notes

- Inputs are z-score normalized per image; the network is fully convolutional,
  so inference can run at any resolution. Image sizes that are not multiples of 16
  use interpolation for fallback which may degrade performance.
- Detection metrics use 3×3 non-maximum suppression on the probability map and
  greedy nearest-first matching with a 1-pixel tolerance.
- The experimental detections are stored in world micrometres on all three
  axes, and `track_experimental.link_frames` takes that array unchanged. The
  pixel scale is a function of depth, running 0.911 to 0.960 µm/px between the
  channel walls, so no single constant converts a pixel coordinate onto that
  scale. `detect_example.py` carries the linear fit that does,
  `M(z) = 0.9368 - 0.000983 (z + 34.2)`, because it is the step that produces
  world coordinates; nothing downstream needs it. `fig_exp_qual` draws on a raw
  frame and so runs the network on the patch rather than converting back.
- The `pcnn/` module is fully self-contained; this repository has no external
  dependency beyond the packages listed in `requirements.txt`.

## Citation

If you use this code or the trained networks, please cite:

> M. J. Yamakaitis, C. Fort, J. R. Rosen and P. M. Bardet, "Detection and
> three-dimensional localization of defocused particle images with convolutional
> U-nets," *Experiments in Fluids* **68**(1), 12 (2026).
> [doi:10.1007/s00348-026-04351-7](https://doi.org/10.1007/s00348-026-04351-7)

```bibtex
@article{Yamakaitis2026,
  author  = {Yamakaitis, Mark J. and Fort, Charles and Rosen, Josh R. and Bardet, Philippe M.},
  title   = {Detection and three-dimensional localization of defocused particle images with convolutional {U}-nets},
  journal = {Experiments in Fluids},
  volume  = {68},
  number  = {1},
  pages   = {12},
  year    = {2026},
  doi     = {10.1007/s00348-026-04351-7}
}
```

GitHub's "Cite this repository" reads the same reference from
[CITATION.cff](CITATION.cff).

## License

Released under the 3-clause BSD license -- see [LICENSE.md](LICENSE.md).
