# Automatic Segmentation and 3D Geometric Characterization of Molar Root Canals Using Deep Learning

**MSc Thesis (TFM)** — ICAI School of Engineering, Universidad Pontificia Comillas (IIT Scholarship).
Author: **Claudia Agromayor**.

A deep-learning pipeline to support endodontic planning. It takes a clinical cone-beam CT (CBCT) of the lower jaw, segments the root canals of the **lower first molar (FDI 36 / 46)** and measures their geometry: length, curvature, curve radius, volume and, with caution, diameter.

Ground truth comes from high-resolution **micro-CT (µCT)** of extracted teeth. The segmentation network is trained on **CBCT images simulated from those µCT scans**, so every training image has a perfectly aligned label and no registration is needed.

> **Status:** research in progress. The labelling, simulation, training and measurement components work and are validated on simulated data and synthetic canals. Evaluation on real clinical CBCT and the 3D Slicer integration are still to come. See [Current status](#current-status).

---

## Table of contents

- [Motivation](#motivation)
- [Method](#method)
- [Repository structure](#repository-structure)
- [Main components](#main-components)
- [Evaluation protocol](#evaluation-protocol)
- [Current status](#current-status)
- [Data](#data)
- [Getting started](#getting-started)
- [Typical workflow](#typical-workflow)
- [References](#references)

---

## Motivation

Root-canal anatomy is one of the main factors in the success of endodontic treatment. The lower first molar usually has 3 canals, and often 4, with variable curvature. Knowing each canal's **working length, curvature and curve radius** before treatment helps the clinician choose instruments and anticipate the risk of file fracture.

Getting these measurements from a clinical CBCT is hard:

- A CBCT for endodontics has an isotropic voxel of about **75 µm**. At that resolution the apical third of the canal is only a few voxels wide, blurred and noisy, so **reliable manual labels are not possible** where precision matters most.
- A **µCT of an extracted tooth** (16 µm voxel) shows the whole canal clearly, and its canal can be extracted by thresholding. But µCT is only possible on extracted teeth, and its grey values cannot be compared with a CBCT.

This project bridges the two: labels come from µCT, and the network learns on CBCT-like images derived from the same µCT.

## Method

```
 µCT of an extracted tooth (16 µm)
        │  intensity normalisation + thresholding + canal/chamber separation
        ▼
 canal label (orifice → apex), 16 µm ───────────────┐
        │  physics-inspired degradation (on the GPU)  │ same geometry:
        ▼                                             │ no registration
 simulated CBCT patch (75 µm) ◄──────────────────────┘
        │  3D segmentation network (U-Net family / nnU-Net)
        ▼
 predicted canal on a real 75 µm CBCT
        │  centreline + distance transform
        ▼
 length · curvature · Schneider and Pruett angles · curve radius · diameters · volume
```

1. **Labels from µCT.** Each µCT volume is normalised with two robust anchors (air and the median grey level of the tooth), so that one threshold works across scanners and teeth. The canal is the air enclosed by tooth tissue. It is then split from the pulp chamber at the canal orifice: the label is **canal only**, from orifice to apex.
2. **CBCT simulation.** Each µCT crop is turned into a 75 µm CBCT-like patch:
   - exact area-weighted down-sampling;
   - realistic grey values (approximate HU) and a bone/periodontal-ligament background;
   - a point-spread-function blur;
   - spatially correlated, nearly Gaussian noise;
   - low-frequency shading;
   - random contrast.

   The parameter ranges were calibrated on a real 75 µm CBCT. Patches are generated **on the fly on the GPU**, so the network never sees the same image twice.
3. **Segmentation.** 3D networks are trained on 128³ simulated patches with soft labels (the fraction of each voxel that is canal). The comparison includes:
   - an Otsu threshold baseline;
   - 3D U-Net, Attention U-Net, residual U-Net and U-Net + clDice;
   - nnU-Net.
4. **Measurement.** A centreline is extracted from the segmentation. The geometry is computed along it, and diameters come from the distance transform and from cross-sections perpendicular to the centreline.

**Intended final use.** A plug-in for **3D Slicer**, the software the clinicians already use. When a small-field CBCT is loaded, the teeth are detected and marked automatically. The dentist then picks 36 or 46, and only the canals of that tooth are segmented and measured.

## Repository structure

```
.
├── 1_Data_Validation/
│   ├── analysis/
│   │   ├── microct/               µCT → labels, CBCT simulator, export to 3D Slicer
│   │   │   ├── medidas/           canal measurements and their validation
│   │   │   ├── diagnostico/       quality-control and diagnostic scripts
│   │   │   └── visor/             interactive 3D viewer (Jupyter) for clinical meetings
│   │   ├── cbct_real/             orders and anonymises the folder of real CBCT cases
│   │   └── ...                    legacy analysis of a public CBCT data set (reference only)
│   ├── datasets/                  NOT versioned (µCT and CBCT volumes)
│   └── results/                   NOT versioned (except a few explanatory figures)
├── 2_UNet/                        training, cross-validation and evaluation of segmentation models
│   ├── dataloader/SimCBCT.py      on-the-fly simulated-CBCT dataset
│   ├── models/                    CanalUNet3D, CanalAttUNet3D, CanalResUNet3D
│   ├── losses/                    soft Dice + BCE, clDice, Tversky, focal
│   └── configs/                   one YAML per model (configs/busqueda/: hyper-parameter search)
├── test_gpu.py                    checks that PyTorch sees the GPU
└── README.md
```

Code comments and console messages are in Spanish.

## Main components

### µCT labelling — `1_Data_Validation/analysis/microct/`

| Script | What it does |
| --- | --- |
| `ordenar_microct_disco.py` | Copies the reconstructed µCT volumes from the acquisition disk into a clean `Diente_N/` layout. It sets aside scans with two teeth, invalid scans and post-operative scans. |
| `preprocess_microct.py` | Reads a Nikon XT volume (`.raw` uint16 + `.xtekVolume`), normalises it and extracts the canal. It removes pores, carious cavities and thin sheets with size, length and thickness filters. It writes the normalised volume, the masks, `info.json` and quality-control images. Refuses to overwrite final labels without `--force`. |
| `recortar_corona.py` | Removes the crown above a metal restoration, which the simulator cannot reproduce realistically. |
| `split_canal.py` | Separates the canal from the pulp chamber at the orifice (the first slice whose largest section stays ≥ 1.5 mm² for ≥ 0.1 mm). Also measures how far each canal ends from the root tip. |
| `calibrate_cbct.py` | Measures grey levels, noise and edge blur on a real CBCT. |
| `simulate_cbct.py` + `simulate_cbct_config.yaml` | The CBCT simulator: random 75 µm patches with aligned soft and binary labels. |
| `export_slicer.py`, `export_slicer_dentista.py` | Write cropped NRRD volumes, a segmentation and landmark points that open directly in 3D Slicer, so clinicians can review a label. |
| `diagnostico/auditar_datos.py` | Audits all processed teeth: normalisation anchors, grey levels, volumes, orientation and duplicate volumes. Flags outliers for manual review. |

### Training — `2_UNet/`

| Script | What it does |
| --- | --- |
| `train_sim.py` | Trains one model on simulated CBCT, with bf16 mixed precision and resumable checkpoints. |
| `comparar_modelos.py` | Cross-validated comparison **split by tooth**. The held-out test teeth are frozen in a plan file. |
| `nnunet_pliegue.py` | Adapter that trains and evaluates nnU-Net v2 on the same folds. |
| `buscar_parametros.py` | One-factor-at-a-time search over architecture, loss, optimiser, regularisation and batch size. |
| `reevaluar.py` | Re-evaluates every trained model on the same fixed bank of 48 patches per fold, for a fair comparison. |
| `metrics_canal.py` | Dice, Jaccard and HD95 for each third of the canal: coronal, middle and apical. |
| `informe_entrenamiento.py` | Learning curves, comparison plots, example patches and CSV tables. |
| `prueba_cbct_isa.py` | Applies a trained model to a real CBCT and compares it with a manual segmentation. |

### Measurement — `1_Data_Validation/analysis/microct/medidas/`

`medir_conductos.py` (built on the library `canal_medidas.py`) measures every canal of a tooth.

**Centreline.** A minimum-cost path from apex to orifice through the distance transform. It is re-centred on the centroids of the cross-sections perpendicular to it, then smoothed.

**Length and curvature:**
- arc length and chord;
- curvature κ(s) along the canal, with median and 95th percentile reported because the maximum is noise-sensitive;
- maximum turning angle.

**Angles:**
- a 3D version of the **Schneider angle**;
- the **Pruett radius and angle** (Pruett et al., 1997), computed **curve by curve**: each curve is measured against the straight segment just before it and the one after it, and gentle curves (< 10°) are ignored. Each curve gets a reliability flag.

**Diameters**, on valid perpendicular sections:
- equivalent diameter;
- major and minor diameter by angular sweep;
- largest inscribed sphere;
- width and thickness.

**Validation:**
- `validar_conducto_artificial.py` builds voxelised **artificial canals of known geometry** at 15 µm and 75 µm (soft) and checks every measurement against the analytic truth.
- `prueba_pruett.py` checks the Pruett radius on exact centrelines (single curves, double curves, S-curves, gentle curves), with and without noise.
- `degradacion_resolucion.py` repeats the measurements on real canals at 16, 32, 64 and 75 µm, to quantify the error that resolution alone introduces.

## Evaluation protocol

- **Split by tooth, never by patch.** Patches from the same tooth never appear in both training and validation, which would leak data. Four test teeth are set aside and never used to train or tune.
- **Metrics by canal third.** Errors in the apical third matter most clinically and are hidden by a global Dice, so Dice and HD95 are reported for the coronal, middle and apical thirds.
- **Clinically meaningful errors.** The final target is the error of each measurement (length, curvature, radius, distance from the predicted canal end to the true apex) against the µCT, not only overlap scores.
- **Real CBCT for testing only.** Real clinical scans are used to calibrate the simulator and to test the model. They are not used for training with unchecked pseudo-labels.

## Current status

Done:

- [x] µCT labels at full resolution (16 µm) for 25 extracted teeth. They were audited automatically and checked on quality-control images. Doubtful labels were fixed or sent for clinical review.
- [x] Canal / pulp-chamber separation at the orifice.
- [x] CBCT simulator at 75 µm, calibrated on one real CBCT, running on the GPU (under 1 s per training iteration).
- [x] Training framework with tooth-wise cross-validation: 20 teeth used (16 in 4 folds + 4 untouched test teeth).
- [x] Model comparison and hyper-parameter search on simulated patches (preliminary): nnU-Net reaches a Dice of about 0.80 and the best U-Net variant about 0.78. A confirmation round on all folds is running.
- [x] Measurement toolkit, validated on artificial canals:
  - with a perfect mask at 75 µm, length comes out about 1.7 % short;
  - the Pruett radius is within 0.2 % of the true value on artificial canals.

To do:

- [ ] Expert review of the µCT labels in 3D Slicer, and an expert-drawn reference mask.
- [ ] Simulator with neighbouring teeth, cortical bone, metal artefacts and variable orientation (needed for whole clinical scans).
- [ ] Automatic tooth detection and 36/46 selection, integrated in 3D Slicer.
- [ ] Evaluation on real 75 µm clinical CBCT, and measurements on the predicted canals.

All figures above are preliminary and obtained on **simulated** data. No result on real CBCT is claimed yet.

## Data

**No data is included in this repository.** The expected local layout is:

| Folder | Content |
| --- | --- |
| `1_Data_Validation/datasets/MicroCT/Diente_N/` | µCT of an extracted tooth (Nikon XT, 16 µm isotropic): `.raw`, `.xtekVolume`, `.xtekct` |
| `1_Data_Validation/datasets/CBCT_75um/` | Real CBCT cases (75 µm isotropic), used for calibration and testing |

Tooth numbers (`Diente_N`) are collection numbers, not FDI codes. **Clinical CBCT scans are patient data**: they are kept only on the lab machine and are never committed or shared.

## Getting started

```bash
git clone https://github.com/ClaudiaAgromayor/tfm_dl_root_canal.git
cd tfm_dl_root_canal
```

Environment (tested with Python 3.12, PyTorch 2.x with CUDA 13 and an NVIDIA RTX 5080 16 GB; the CUDA build of PyTorch must match the driver):

```bash
conda create -n tfm python=3.12 -y
conda activate tfm
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r 1_Data_Validation/analysis/requirements.txt
pip install -r 2_UNet/requirements.txt
python test_gpu.py
```

## Typical workflow

```bash
# 1. Label a µCT at full resolution -> 1_Data_Validation/results/microct/Diente_35
python 1_Data_Validation/analysis/microct/preprocess_microct.py 1_Data_Validation/datasets/MicroCT/Diente_35
python 1_Data_Validation/analysis/microct/split_canal.py 1_Data_Validation/results/microct/Diente_35

# 2. Measure its canals and validate the measurement method
python 1_Data_Validation/analysis/microct/medidas/medir_conductos.py 1_Data_Validation/results/microct/Diente_35
python 1_Data_Validation/analysis/microct/medidas/validar_conducto_artificial.py

# 3. Train and compare models with tooth-wise cross-validation (from 2_UNet/)
cd 2_UNet
python comparar_modelos.py --iterations 8000 --folds 4 --modelos unet_largo attunet_largo
python reevaluar.py
python informe_entrenamiento.py

# 4. Apply a trained model to a real CBCT
python prueba_cbct_isa.py --checkpoint results/entrenamientos_sim/<run>/last.pt
```

Every script takes the tooth folder as an argument, so the same commands apply to any new µCT.

## References

Method:
- Pruett JP, Clement DJ, Carnes DL. *A new method for determining root canal curvature.* J Endod 23(2):77–85 (1997) — this project measures its radius curve by curve.
- Schneider SW. *A comparison of canal preparations in straight and curved root canals.* Oral Surg Oral Med Oral Pathol 32(2):271–275 (1971) — this project uses a 3D version of its angle.
- Billot B et al. *SynthSeg: segmentation of brain MRI scans of any contrast and resolution without retraining.* Med Image Anal (2023) — training on synthetic images with randomised contrast and resolution.
- Isensee F et al. *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.* Nat Methods 18:203–211 (2021).
- Shit S et al. *clDice — a novel topology-preserving loss function for tubular structure segmentation.* CVPR (2021).
- Çiçek Ö et al. *3D U-Net: learning dense volumetric segmentation from sparse annotation.* MICCAI (2016).

Related work:
- Gao et al., BMC Oral Health 26:691 (2026) — root-canal segmentation in CBCT guided by µCT.
- Lin et al., J Endod 47:1933–1941 (2021) — µCT-guided AI for pulp-cavity and tooth segmentation on CBCT.
- Pauwels et al., Dentomaxillofac Radiol (2015) — CBCT grey values and Hounsfield units.
- de Pablo ÓV et al., J Endod 36(12):1919–1931 (2010) — root anatomy and canal configuration of the mandibular first molar (systematic review).

The basic 3D U-Net block (`2_UNet/models/UNet3D.py`) derives from [Pulpy3D-Seed](https://github.com/mahmoudgamal0/Pulpy3D-Seed). No Pulpy3D data or trained weights are used.
