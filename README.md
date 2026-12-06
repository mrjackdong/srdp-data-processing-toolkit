# srdp-data-processing-toolkit

A toolkit for 3D conformer generation, visualization, and molecular fingerprint calculation of molecules.

## Features

| Module | Description |
|---|---|
| `ConformerGenerator` | 3D conformer generation based on the ETKDGv3 algorithm with MMFF94 force field optimization |
| `MoleculeViewer3D` | Interactive 3D conformer visualization and static image export |
| `CalculateAngel` | Molecular structural parameter calculation |
| `ToFingerprints` | Molecular fingerprint generation and serialization |

## Installation

Project dependencies are managed via conda. The environment file is located in the repository root:

```bash
conda env create -f environment_full.yml
conda activate molecules
```
