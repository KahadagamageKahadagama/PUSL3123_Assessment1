# PUSL3123 Assessment 1: Set Exercises (CIFAR-10)

Group coursework for PUSL3123 AI and Machine Learning. We train and compare neural network classifiers on the CIFAR-10 dataset using PyTorch.

## Exercises

| Notebook | Exercise | What it does |
|---|---|---|
| Exercise1_MLP.ipynb | 1 | Multi-layer perceptron with three trainable layers |
| Exercise2_CNN.ipynb | 2 | Simple CNN with three trainable layers, compared against the MLP |
| Exercise3_Regularisation.ipynb | 3 | Effect of dropout and data augmentation on overfitting |
| Exercise4_WidthDepth.ipynb | 4 | Effect of CNN width and depth on accuracy and complexity |

## Results summary

All final results were produced on a Google Colab Tesla T4 GPU.

| Model | Test accuracy |
|---|---|
| MLP (Ex1) | 53.1% |
| CNN (Ex2) | 71.1% |
| CNN + dropout (Ex3) | 74.7% |
| CNN + augmentation (Ex3) | 74.1% |
| Best width/depth model, 4 conv layers (Ex4) | 74.9% |

Full tables, plots and discussion are inside each notebook.

## Shared settings

Every notebook uses the same setup so the results can be compared fairly.

- 45,000 training, 5,000 validation and 10,000 test images (seeded split, seed 42)
- Normalised with the standard CIFAR-10 mean and standard deviation
- Adam optimiser, learning rate 0.001, batch size 128, 20 epochs
- Cross-entropy loss
- The checkpoint with the lowest validation loss is kept as the final model

## Project structure

```
PUSL3123_Assessment1/
├── Exercise1_MLP.ipynb
├── Exercise2_CNN.ipynb
├── Exercise3_Regularisation.ipynb
├── Exercise4_WidthDepth.ipynb
├── figures/          # saved plots used in the report
├── results/          # saved metrics (JSON and CSV)
├── data/             # CIFAR-10, downloaded automatically (not in git)
├── requirements.txt
└── README.md
```

## How to run

### Option 1: Google Colab (recommended, used for the final results)

1. Open a notebook in Colab and set **Runtime > Change runtime type > T4 GPU**.
2. Clone the repo and move into it.
```
   !git clone https://github.com/KahadagamageKahadagama/PUSL3123_Assessment1.git
   %cd PUSL3123_Assessment1
   !pip install torchinfo
```
3. Run the notebooks in order, Exercise 1 to 4. Exercise 2 reads the saved Exercise 1 results, so Exercise 1 must be run first.

### Option 2: Local (Anaconda)

```
conda create -n pusl3123 python=3.11 -y
conda activate pusl3123
pip install -r requirements.txt
python -m ipykernel install --user --name pusl3123
jupyter lab
```

Pick the `pusl3123` kernel and run the notebooks from the project root folder.

**Mac users.** Apple Silicon (MPS) crashed the kernel during Exercise 4, so that notebook has a `FORCE_CPU` switch in Cell 2. Keep it `True` on a Mac. Training on CPU works but is much slower than on a Colab GPU.

## Notes

- CIFAR-10 downloads automatically on the first run, about 170 MB.
- Results can vary slightly between runs, by under 1 percentage point, because GPU training is not fully deterministic.
- Exercise 4 caches each finished model in `results/ex4_runs/`, so an interrupted run continues where it stopped.
