# Automatic Segmentation and 3D Geometric Characterization of Molar Root Canals Using Deep Learning

**MSc Thesis (TFM)** — IIT Scholarship, ICAI, Universidad Pontificia Comillas.

Deep-learning pipeline to support endodontic planning: from a clinical cone-beam CT (CBCT) to a 3D model of the molar root canals and their geometric parameters. High-resolution micro-CT (µCT) of extracted teeth is used to obtain accurate labels.

---

## Table of contents

- [Overview](#overview)
- [Approach](#approach)
- [Repository structure](#repository-structure)
- [Documentation](#documentation)
- [Data](#data)
- [Getting started](#getting-started)
- [Current status](#current-status)
- [References and acknowledgements](#references-and-acknowledgements)

---

## Overview

Root canal anatomy is one of the main factors determining the success of endodontic treatment. Estimating geometric parameters such as **length, curvature, volume or diameter** gives the specialist valuable information to select instruments and plan the treatment.

The goal is to segment the root canals of the lower first molars (36/46) automatically from CBCT images and to compute those measurements on the resulting 3D model.

**The main difficulty is the ground truth.** A clinical CBCT (voxel ≈ 75 µm in endodontic protocols) does not show the apical part of the canal well enough to be labelled by hand, whereas a µCT of an extracted tooth (voxel 16 µm) does, and its canal can be obtained by thresholding. But µCT is only possible on extracted teeth, and its grey values are not comparable to a CBCT.

## Approach

Public CBCT data sets are not used to learn the canals (their voxels are 4× coarser than 75 µm). Pulpy3D and ToothFairy3 are explicitly not used; existing tooth-detection tools may only help to find tooth 36/46 (see `docs/PROYECTO.md` §8). Labels come from µCT and the network learns on CBCT-like images:

1. **Labels from µCT.** Each µCT volume is intensity-normalised and its canal is obtained by thresholding.
2. **Simulated CBCT.** Each µCT is degraded to look like a 75 µm CBCT (resolution, blur, noise, contrast). Since the simulated image is derived from the µCT, **the label is already aligned and no registration is needed**.
3. **Segmenter.** A 3D network is trained on simulated CBCT with µCT labels, and then applied to real 75 µm CBCT volumes.
4. **Evaluation on real CBCT**, held out from training, against manual segmentations.
5. **Measurements** (centreline, length, curvature, volume, diameter) computed on the predicted canal.

| Stage | Goal |
| :---: | --- |
| 1 | Tooth localisation and cropping in the CBCT |
| 2 | 3D segmentation of the root canals |
| 3 | 3D reconstruction of the internal anatomy |
| 4 | Geometric measurements on the 3D model |

## Repository structure

```
.
├── 1_Data_Validation/
│   ├── analysis/microct/     µCT preprocessing, canal/chamber split, CBCT simulator, diagnostics
│   │   └── medidas/          canal measurements: centreline, length, curvature, angles, diameters
│   ├── analysis/cbct_real/   script that orders and renames the real CBCT volumes
│   └── analysis/...          earlier analysis of the Pulpy3D data set (legacy, see below)
├── 2_UNet/                   training and comparison of canal-segmentation models on simulated CBCT
├── docs/                     documentation (Spanish): GUIA, PROYECTO, MEDICION, LITERATURA
├── CLAUDE.md                 working rules and project state for Claude Code
├── .gitignore
└── README.md
```

> Only the code is versioned. Data, model weights, results, virtual environments and personal documents (papers, meeting notes, reports) are kept locally and excluded through `.gitignore`.

**Legacy.** The scripts under `1_Data_Validation/analysis/` (except `microct/` and `cbct_real/`) were written for the Pulpy3D CBCT data set (0.3 mm voxel). The project **no longer uses Pulpy3D data**: that code is kept for reference. The Pulpy3D training framework that used to live in `2_UNet/` was removed on 2026-12-29 (still in git history).

### [`1_Data_Validation/analysis/microct/`](1_Data_Validation/analysis/microct/)

`preprocess_microct.py` reads a Nikon XT volume (`.raw`, uint16, described by its `.xtekVolume`), normalises it and extracts the canal. For each tooth it writes the normalised volume, the canal mask, an `info.json` and quality-control images.

- **Normalisation:** two robust anchors per volume (air and median tooth grey level) so that one threshold works across scans.
- **Canal:** the canal is air inside the tooth, so it is found as the cavity enclosed by tooth tissue in the axial slices; short cavities (pores, crown caries) are discarded.
- **Resolution:** `--downsample` trades speed for detail. Thin canals are lost at 64 µm; use a lower value for final labels. The thin-sheet filter (caries edges) is meant for voxels ≤ 32 µm.

`calibrate_cbct.py` measures a real CBCT (grey levels, noise, edge blur) and `simulate_cbct.py` turns a labelled µCT into random 75 µm CBCT-like patches with aligned soft/binary labels, using the ranges in `simulate_cbct_config.yaml`.

`split_canal.py` separates the canal (orifice to apex, the training label) from the pulp chamber and crown cavities, and measures where the canal ends relative to the root tip. `export_slicer.py` writes cropped 32 µm NRRD files (image + masks) for review in 3D Slicer.

`medidas/medir_conductos.py` computes, for each canal of a tooth, the centreline (cost-minimising path from apex to orifice, re-centred on the centroids of the cross-sections perpendicular to it), arc length and chord, curvature, angles and diameters (equivalent, major/minor by angular sweep, inscribed sphere, width/thickness). It is validated with artificial canals of known geometry (`validar_conducto_artificial.py`).

## Documentation

All in Spanish, in [`docs/`](docs/). Each fact lives in a single document:

| Document | What it is for |
| --- | --- |
| [`docs/GUIA.md`](docs/GUIA.md) | **User manual**: the problem in five lines, data flow, folder map, every script and how to run it, output files, how to repeat everything with a new tooth, FAQ, glossary. **Start here.** |
| [`docs/PROYECTO.md`](docs/PROYECTO.md) | **Technical notebook**: every step done and why, numbers, findings, limits, intended final use (whole CBCT → canals of tooth 36/46 only), what is missing, open questions, change log. |
| [`docs/MEDICION.md`](docs/MEDICION.md) | **How length, curvature, angles and diameters are measured**, explained from scratch with figures and code; validation error; results on the 3 µCT; what is left to measure. |
| [`docs/ENTRENAMIENTO.md`](docs/ENTRENAMIENTO.md) | **Training and results**: data split, what was trained and why, model comparison, parameter search, figures, limits, what is left. |
| [`docs/ACELERACION_SIMULADOR.md`](docs/ACELERACION_SIMULADOR.md) | How training went from ~17 s to under 1 s per iteration, and GPU memory limits. |
| [`docs/LITERATURA.md`](docs/LITERATURA.md) | Summary of the 10 papers reviewed and what can be reused. |
| [`docs/REUNION_DENTISTAS.md`](docs/REUNION_DENTISTAS.md) | Questions for the dentists' meeting, with figures, and how to demo the interactive 3D viewer (`1_Data_Validation/analysis/microct/visor/`). |
| [`CLAUDE.md`](CLAUDE.md) | Working rules and one-page project state for Claude Code. |

### [`2_UNet/`](2_UNet/) — Segmentation training

Training on simulated CBCT (`train_sim.py`), cross-validated model comparison by tooth (`comparar_modelos.py`: Otsu threshold, 3D U-Net, Attention U-Net, U-Net + clDice, nnU-Net) and a test on a real CBCT (`prueba_cbct_isa.py`). Details: [`README.md`](2_UNet/README.md) (in Spanish).

## Data

Data is **not** included in the repository. Expected local layout:

| Folder | Content |
| --- | --- |
| `1_Data_Validation/datasets/MicroCT/Diente_XX/` | µCT of an extracted tooth (Nikon XT, 16 µm isotropic): `.raw`, `.xtekVolume`, `.xtekct` |
| `1_Data_Validation/datasets/CBCT_75um/` | real CBCT, 75 µm isotropic, with a manual canal segmentation (NRRD), used for calibration and testing |

CBCT volumes come from patients and must not be shared or committed.

## Getting started

```bash
git clone https://github.com/ClaudiaAgromayor/tfm_dl_root_canal.git
cd tfm_dl_root_canal
```

Environment (tested with Python 3.12 and an NVIDIA RTX 5080; the CUDA build of PyTorch must match the driver):

```bash
conda create -n tfm python=3.12 -y
conda activate tfm
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install numpy scipy scikit-image matplotlib nibabel SimpleITK
pip install -r 2_UNet/requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Run the µCT preprocessing from any directory (the output location does not depend on it):

```bash
# final labels, full resolution (16 µm) -> 1_Data_Validation/results/microct/Diente_35
python 1_Data_Validation/analysis/microct/preprocess_microct.py 1_Data_Validation/datasets/MicroCT/Diente_35
# quick test at 32 µm -> 1_Data_Validation/results/microct_32um/Diente_35 (never touches the final labels)
python 1_Data_Validation/analysis/microct/preprocess_microct.py 1_Data_Validation/datasets/MicroCT/Diente_35 --downsample 2
```

The script refuses to overwrite a result folder that already has separated labels (`canal_solo_conducto.npy`, from `split_canal.py`) or that was computed at another resolution, unless `--force` is passed. After it, run `split_canal.py` on the result folder (see `docs/GUIA.md`, section 6).

## Current status

- [x] Environment on the GPU machine (CUDA PyTorch working)
- [x] µCT normalisation and canal thresholding (3 teeth)
- [ ] Review the masks against an expert segmentation (none available yet)
- [x] Canal labels at the full µCT resolution (16 µm), stable between 32 and 16 µm (to be reviewed in 3D Slicer)
- [x] CBCT simulator at 75 µm, calibrated on one real CBCT (`analysis/microct/calibrate_cbct.py`, `simulate_cbct.py`)
- [x] Geometric measurements on the µCT canals (length, curvature, angles, diameters), validated with artificial canals
- [x] Training scaffolding for the simulated data (assembly tests only, no real training yet)
- [ ] Simulator with neighbouring teeth, bone and artefacts; integration in 3D Slicer: automatic tooth detection and marking, the dentist picks 36 or 46, only that tooth's canals are segmented and measured
- [ ] Train and evaluate on real CBCT; measurements on the predicted canals

## References and acknowledgements

The training code builds on:

- [Pulpy3D-Seed](https://github.com/mahmoudgamal0/Pulpy3D-Seed) — Gamal et al., code and baseline.
- [alveolar_canal](https://github.com/AImageLab-zip/alveolar_canal) — AImageLab, ToothFairy Challenge (MICCAI 2023).

Key literature:

- Gao et al., BMC Oral Health 26:691 (2026) — root canal segmentation in CBCT guided by µCT.
- Lin et al., J Endod 47:1933–1941 (2021) — µCT-guided AI for pulp cavity and tooth segmentation on CBCT.
- Pauwels et al., Dentomaxillofac Radiol (2015) — CBCT grey values and Hounsfield units.
- Billot et al., Med Image Anal (2023) — SynthSeg: segmentation trained on synthetic images with randomised contrast and resolution.
- Milletari et al. (2016) — *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation*.
