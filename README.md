# Electron Energy Regression in the CMS High-Granularity Calorimeter Prototype

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-3D%20CNN-ee4c2c.svg)](https://pytorch.org/)
[![ROOT](https://img.shields.io/badge/CERN%20ROOT-RooFit-0053a1.svg)](https://root.cern/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7504164.svg)](https://doi.org/10.5281/zenodo.7504164)

A physics-informed **3D Convolutional Neural Network (`HGCAL_Net`)** for electron/positron energy regression in the electromagnetic section (**CE-E**) of the **CMS High-Granularity Calorimeter (HGCAL)** testbeam prototype, trained on GEANT4 simulated data. The model learns to compensate for longitudinal shower leakage and detector non-uniformities, outperforming the raw-sum energy baseline across the full beam energy range (**10–350 GeV**).

Developed as the final project for the *Machine Learning Techniques for Particle Physics* course (March 2026), inspired by [arXiv:2309.06582](https://arxiv.org/abs/2309.06582).

---

## Key Results

Evaluated on a dedicated test set of **200,000 unseen events** across 12 energy bins (10–350 GeV). Residual distributions $(E_{\text{pred}} - E_{\text{true}})$ in each bin are fitted with a **Double-Sided Crystal Ball (DSCB)** function via `RooFit` to extract $\sigma(E)$, and the energy resolution curve is parameterized as $\frac{\sigma(E)}{E} = \frac{S}{\sqrt{E}} \oplus C$:

| Model | Stochastic Term ($S$) | Constant Term ($C$) | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **3D CNN (`HGCAL_Net`)** | **20.51%** | **0.19%** | **~69% reduction in $C$**, compensating for shower leakage & non-linearities |
| **SUM Baseline** | 21.19% | 0.62% | Pronounced negative bias due to longitudinal leakage |

<p align="center">
  <img src="assets/resolution_comparison_curva.png" alt="HGCAL Energy Resolution Comparison" width="85%">
</p>

---

## Physics Context & Hexagonal Pre-processing

For the High-Luminosity LHC (HL-LHC) upgrade, the CMS endcap calorimeters will be replaced by HGCAL, a sampling calorimeter featuring hexagonal silicon sensors (128 channels/module, pitch $d = 1.12\text{ cm}$, mean Molière radius $R_M \approx 2.55\text{ cm}$) across 28 sampling layers ($26\,X_0$) in the CE-E prototype.

Each simulated event records calibrated `rechits` with position $(x, y, z)$ and deposited energy ($\ge 0.5\text{ MIP}$). Mapping hexagonal sensor centers onto a standard Cartesian grid introduces empty grid voids and geometric distortion. To preserve neighborhood relationships without voids for 3D convolutional kernels, coordinates are mapped into a **skewed axial coordinate system $(u, v)$**:

$$u = \frac{2}{\sqrt{3}}\left(\frac{x}{d}\right), \qquad v = \frac{y}{d} - \frac{x}{d\sqrt{3}}$$

* **Voxelization:** $(u, v, z)$ coordinates are discretized into a fixed **$28 \times 15 \times 15$** tensor (Depth $\times$ Height $\times$ Width), summing calibrated hit energies inside each voxel.
* **Calibration & Log-Scaling:** Hit energies are converted from MIPs to GeV ($\alpha_{\text{fix}} = 10.6\text{ MeV/MIP}$) and log-transformed via $\ln(1 + x)$ alongside target energies (`expm1` inverted at inference) to compress the 10–350 GeV dynamic range and stabilize gradient descent.

| Raw Hexagonal Layer Geometry | Post Pre-processing: Skewed Grid $(u, v)$ |
| :---: | :---: |
| <img src="assets/esagono.png" alt="Raw Hexagonal Layer Geometry" width="100%"> | <img src="assets/pre processing.png" alt="Hexagonal to Skewed Grid Pre-processing" width="100%"> |

---

## Pipeline Overview

```text
hgcal_electron_data.h5
        │
        ▼
01_converting_into_chunks.ipynb   →  parquet_chunks/chunk_*.parquet
        │
        ├──▶ 02_data_analysis.ipynb          (EDA, Longo profiles, Molière radius)
        │
        ▼
03_voxelization.ipynb             →  dataset_voxel*.npy  +  target_energy*.npy
        │
        ▼
04_cnn_training.ipynb             →  cnn3d_final_model.pth
        │
        ▼
05_inference.ipynb                →  y_pred_gev.npy  +  y_true_gev.npy  +  energies_reco.npy
        │
        ▼
scripts/resolution_fit.py         →  DSCB residual fits & resolution plots (PNG/PDF)
```

---

## Repository Structure

```text
HGCAL-Energy-Regression-and-Resolution/
├── README.md
├── requirements.txt
├── environment.yml            # Conda environment with CERN ROOT / RooFit
├── .gitignore
├── assets/                    # Architecture diagrams and evaluation plots
│   ├── energy_resolution.png
│   ├── hex_to_skewed_grid.png
│   ├── model_architecture.png
│   └── residuals_comparison.png
├── notebooks/
│   ├── 01_converting_into_chunks.ipynb
│   ├── 02_data_analysis.ipynb
│   ├── 03_voxelization.ipynb
│   ├── 04_cnn_training.ipynb
│   └── 05_inference.ipynb
├── scripts/
│   └── resolution_fit.py
└── data/
    └── README.md              # HDF5 schema description and access instructions
```

---

## Model Architecture (`HGCAL_Net`)

Input: `(B, 1, 28, 15, 15)` voxel tensor — 1 energy channel, 28 longitudinal layers, $15 \times 15$ skewed transverse grid.  
The network (**543,905 trainable parameters**) fuses learned 3D convolutional features (**1,056 dims**) with **31 explicit physics-informed observables**:

| Block | Details |
| :--- | :--- |
| **Conv1** | `Conv3d(1 → 32, k=(1,3,3), padding=(0,1,1))` + `SiLU` — captures transverse shower shape per layer |
| **Conv2** | `Conv3d(32 → 64, k=(3,1,1), padding=(1,0,0))` + `BatchNorm3d` + `SiLU` — captures longitudinal shower evolution |
| **Conv3** | `Conv3d(64 → 128, k=(3,3,3), padding=(1,2,2), dilation=(1,2,2))` + `BatchNorm3d` + `SiLU` — expands receptive field |
| **Bottleneck** | `Conv3d(128 → 32, k=(1,1,1))` — channel compression before pooling |
| **Spatial Pool** | `AdaptiveAvgPool3d((2,4,4))` $\to$ flattened to `1024` dims |
| **Global Pool** | `AdaptiveAvgPool3d((1,1,1))` $\to$ flattened to `32` dims |
| **Physics Features (31 dims)** | Log-normalized total energy (`g_sum`, 1), longitudinal center-of-gravity (`z_cg`, 1), layer-by-layer energy profile (`E_z`, 28), transverse lateral spread (`lat_spread`, 1) |
| **FC Head** | `Linear(1087 → 256 → 128 → 1)` with `SiLU` activations and `Dropout(0.2 / 0.1)` |


---

## Training & Loss Function

Due to free-tier GPU/RAM constraints, the model is trained on **210k events** and validated on **45k events** (with 200k held out for testing). To directly optimize relative energy resolution while remaining robust to asymmetric leakage outliers, training minimizes a **custom energy-weighted relative Log-Cosh loss**:

$$\mathcal{L} = \frac{1}{N} \sum_{i=1}^{N} w_i \cdot \ln\left(\cosh\left(\frac{E_{\text{pred}, i} - E_{\text{true}, i}}{E_{\text{pred}, i} + \epsilon}\right)\right), \qquad w_i = \frac{(E_{\text{reco}, i} + 1)^{0.5}}{\langle (E_{\text{reco}} + 1)^{0.5} \rangle}$$

* **Optimizer & Schedule:** `AdamW` with decoupled weight decay, `OneCycleLR` (peak LR `5e-4`, cosine annealing) for 120 epochs, and gradient clipping (`max_norm = 1.0`).

| Reco Baseline (Pre-CNN) | 3D CNN (`HGCAL_Net`) |
| :---: | :---: |
| <img src="assets/stacked_fits_reco.png" alt="Residual Distributions Reco Baseline" width="100%"> | <img src="assets/stacked_fits.png" alt="Residual Distributions CNN Model" width="100%"> |

---

## Setup

### 1. Python Environment (PyTorch & Data Processing)

```bash
pip install -r requirements.txt
```

### 2. ROOT / RooFit (Required only for `scripts/resolution_fit.py`)

ROOT is not pip-installable via PyPI. Create the dedicated Conda environment:

```bash
conda env create -f environment.yml
conda activate hgcal
```

Alternatively, install a pre-built binary from [root.cern/install](https://root.cern/install) and verify that `import ROOT` succeeds in your Python environment.

### 3. Google Colab

Notebooks `03`–`05` were developed and trained on Google Colab using an **NVIDIA T4 GPU**. Mount your Google Drive, update the directory paths at the top of each notebook, and install `awkward` if missing:

```python
!pip install awkward
```

---

## Data

The raw GEANT4 dataset is publicly available on Zenodo:

> **Bhargav Joshi, Alpana Alpana (2023).** *Electron Energy Regression in High-Granularity Calorimeter Prototype*. Zenodo. [doi:10.5281/zenodo.7504164](https://doi.org/10.5281/zenodo.7504164)

Download `hgcal_electron_data_0001.h5.gz` (2.8 GB compressed) and extract it before running the pipeline:

```bash
gunzip hgcal_electron_data_0001.h5.gz
```

The dataset contains ~648k simulated electron/positron events in the **10–350 GeV** range. In `01_converting_into_chunks.ipynb`, events are partitioned into 100k-event Parquet chunks and downcast from `float64` to `float32` to prevent RAM saturation. See [`data/README.md`](data/README.md) for the full HDF5 schema. Large binary artifacts (`.h5`, `.parquet`, `.npy`, `.pth`) are excluded via `.gitignore`.

---

## Reproducing Results

```bash
# 1. Convert HDF5 to float32 Parquet chunks (run locally, ~648k events)
jupyter nbconvert --to notebook --execute notebooks/01_converting_into_chunks.ipynb

# 2. Exploratory data analysis (Longo longitudinal profiles, Molière radius)
jupyter nbconvert --to notebook --execute notebooks/02_data_analysis.ipynb

# 3. Skewed-grid (u, v) voxelization (run on Colab / GPU)
#    Output: dataset_voxel*.npy, target_energy*.npy

# 4. Train HGCAL_Net (Colab T4 GPU, 120 epochs)
#    Output: cnn3d_final_model.pth

# 5. Run inference on the 200k test set
#    Output: y_pred_gev.npy, y_true_gev.npy, energies_reco.npy

# 6. Perform RooFit Double-Sided Crystal Ball fits and generate resolution curves
python scripts/resolution_fit.py
```

---

## Citation & Acknowledgements

This work is inspired by and uses the dataset from:
> R. Rusack, B. Joshi, A. Alpana, S. Sharma, T. Vadnais (2023). *Electron Energy Regression in the CMS High-Granularity Calorimeter Prototype*. [arXiv:2309.06582](https://arxiv.org/abs/2309.06582) [hep-ex]

The HGCAL detector design is described in the CMS Technical Design Report: [CMS-TDR-019](https://cds.cern.ch/record/2293646).

---

## Author

**Giuseppe Chiantera** — [GitHub](https://github.com/Giuseppe-Chiantera)

## Citation / acknowledgements

This work is inspired by and uses the dataset from:
> Bhargav Joshi et al. (2023). *Electron Energy Regression in High-Granularity Calorimeter Prototype*. [arXiv:2309.06582](https://arxiv.org/abs/2309.06582)

The HGCAL detector is described in the CMS Technical Design Report: [CMS-TDR-019](https://cds.cern.ch/record/2293646).
