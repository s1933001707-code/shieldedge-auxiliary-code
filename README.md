# Auxiliary Code

This repository contains the scripts used to extract multi-view video features, generate bandwidth traces, train ShieldEdge, evaluate baselines, and plot the paper figures.

## Setup

```bash
pip install -r requirements.txt
```

## 1. Generate network traces

```bash
python generate_network_trace.py
```

## 2. Extract dataset features

```bash
python extract_nuscenes.py --dataroot /path/to/nuscenes --version v1.0-trainval --output results/nuscenes_sync_features.csv --covis-output results/nuscenes_covis.npy
python extract_av2.py --data-root /path/to/av2/val --output results/av2_features.csv
python extract_aicity.py --data-root /path/to/aicity/train --output results/aicity_features.csv
python extract_uavdt.py --data-root /path/to/visdrone_or_uavdt/val --output results/uavdt_features.csv
```

## 3. Train

```bash
python train.py --trace-path results/nuscenes_sync_features.csv --net-trace-path traces/train_net_trace.txt --covis-matrix-path results/nuscenes_covis.npy --algo both
```

## 4. Evaluate

```bash
python evaluate.py --runs-dir runs --output results/evaluation_summary.csv
```

## 5. Plot

```bash
python plot_main_results.py --result-csv results/evaluation_summary.csv
python plot_component_progression.py --result-csv results/evaluation_summary.csv
```

All dataset paths are supplied through command-line arguments. The code does not contain machine-specific absolute paths.
