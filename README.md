# MIDD-PD3

This repository provides the implementation and resources for the manuscript:

**Towards medical image dataset distillation: A progressive trajectory matching and dynamic diversity enhancing method**

## Overview

<p align="center">
  <img src="overview.png" width="60%">
</p>

Medical image dataset distillation application scenarios. Distilled synthetic datasets enable privacy-preserving knowledge transfer, multi-center data fusion, and lightweight storage, while supporting medical foundation model building under limited data conditions.

## Method

<p align="center">
  <img src="method.png" width="90%">
</p>

The proposed PD3 framework performs medical image dataset distillation through progressive trajectory matching and dynamic diversity enhancing.

## Data and Buffer Resources

Please download the following folders from PKU Disk.

| Resource | Download | Extraction Code |
|---|---|---|
| `covid_data` | [PKU Disk](https://disk.pku.edu.cn/link/AA49ECBEAF0D88482D8B9C98EEBC03A1B2) | `CSr4` |
| `covid_model` | [PKU Disk](https://disk.pku.edu.cn/link/AAC7835545FE51458A91CDEC053A7DBE64) | `P0AC` |
| `path_data` | [PKU Disk](https://disk.pku.edu.cn/link/AADEF0066394394E27BCD266183FD3E5D9) | `qZjG` |
| `path_model` | [PKU Disk](https://disk.pku.edu.cn/link/AAFF4A236597A049EA9BD67D646E88BB11) | `SutT` |


## Running the Code

The overall workflow is:

```text
Download data resources
        ↓
Expert buffer generation
        ↓
Dataset distillation
        ↓
Evaluation / results
```

### 1. Download the resources

Download dataset from the links in the project root directory.

### 2. Generate expert trajectories

Expert trajectories should be generated before dataset distillation.

```bash
cd buffer
python <buffer_script>.py
```

### 3. Run dataset distillation

After the expert trajectories have been generated:

```bash
cd ../distill
python <distillation_script>.py
```

### 4. Evaluation and outputs

During distillation, the synthetic dataset is periodically evaluated using randomly initialized evaluation networks.

Evaluation results are written to the output path specified by the corresponding distillation script.

## Notes

- Check dataset and buffer paths before execution.
- GPU execution is recommended for trajectory generation and dataset distillation.
