# PUSL3123 Assessment 1: CIFAR-10 Set Exercises

Four Jupyter notebooks, one per exercise:

| Notebook | Exercise |
|---|---|
| `Exercise1_MLP.ipynb` | MLP classifier (3 trainable layers) |
| `Exercise2_CNN.ipynb` | CNN classifier (3 trainable layers) and comparison with the MLP |
| `Exercise3_Regularisation.ipynb` | Dropout and data augmentation vs the CNN baseline |
| `Exercise4_WidthDepth.ipynb` | Effect of CNN width and depth |

## Setup

```bash
conda create -n pusl3123 python=3.11 -y
conda activate pusl3123
pip install -r requirements.txt
python -m ipykernel install --user --name pusl3123 --display-name "Python (pusl3123)"
```

## Running

1. Open the project folder in JupyterLab and select the **Python (pusl3123)** kernel.
2. Run the notebooks **in order (1 → 4)** from the project root. Exercise 2 reads `results/ex1_results.json` from Exercise 1.
3. CIFAR-10 downloads automatically to `data/` on first run.


## Outputs

- `figures/`: all plots used in the report
- `results/`: metrics and training histories (JSON/CSV) for every model
- `results/ex4_runs/`: per-model results for Exercise 4. If a run's `.json` and `.pt` files exist, the notebook reloads them instead of retraining.

## Notes

- All results were produced on CPU. On Apple-silicon Macs, `FORCE_CPU = True` in Exercise 4 avoids a crash in PyTorch's MPS backend; on a machine with a working GPU it can be set to `False`.
- Approximate CPU training time (Apple M2): Ex1 ~13 min, Ex2 ~28 min, Ex3 ~1.6 h (three models), Ex4 ~2 h (six models).
- Model weight files (`*.pt`) are excluded from the repository by `.gitignore`.
