# CIFAR Classifier

**Deep learning image classification for CIFAR-10 and CIFAR-100 using ResNet50V2 Transfer Learning.**

| Dataset   | Backbone   | Target  | Strategy                            |
|-----------|------------|---------|-------------------------------------|
| CIFAR-10  | ResNet50V2 | ≥ 90%   | UpSample 3× → 96×96, fine-tune all |
| CIFAR-100 | ResNet50V2 | ≥ 80%   | UpSample 7× → 224×224, fine-tune all |

---

## Project Structure

```
cifar_classifier/
├── src/
│   └── cifar_classifier/
│       ├── __init__.py
│       ├── data/
│       │   └── loader.py          # Dataset loading & augmentation
│       ├── models/
│       │   └── builder.py         # ResNet50V2 model factory
│       ├── callbacks/
│       │   └── factory.py         # EarlyStopping, ReduceLR, Checkpoint
│       └── utils/
│           ├── config.py          # YAML config loader
│           ├── logging_setup.py   # Centralised logging
│           ├── metrics.py         # Evaluation & reports
│           └── plotting.py        # Training curve plots
├── configs/
│   ├── cifar10.yaml               # CIFAR-10 hyperparameters
│   └── cifar100.yaml              # CIFAR-100 hyperparameters
├── scripts/
│   ├── train_cifar10.py           # CLI entrypoint — CIFAR-10
│   └── train_cifar100.py          # CLI entrypoint — CIFAR-100
├── tests/
│   ├── test_data_loader.py
│   └── test_model_builder.py
├── notebooks/                     # (place Jupyter notebooks here)
├── docs/                          # (place documentation here)
├── outputs/                       # Created automatically on first run
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone / unzip the project

```bash
unzip cifar_classifier.zip
cd cifar_classifier
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
# OR install as an editable package:
pip install -e ".[dev]"
```

### 4. Train

**CIFAR-10**
```bash
python scripts/train_cifar10.py
# or with a custom config:
python scripts/train_cifar10.py --config configs/cifar10.yaml
```

**CIFAR-100**
```bash
python scripts/train_cifar100.py
# use --upsample 5 (160×160) if you hit RAM limits:
python scripts/train_cifar100.py --upsample 5
```

Trained models and plots are saved to `outputs/`.

---

## Configuration

All hyperparameters live in `configs/`. Edit the YAML files to tune:

```yaml
# configs/cifar10.yaml (excerpt)
training:
  batch_size: 64
  epochs: 40
  learning_rate: 0.0001
```

No code changes needed for hyperparameter sweeps.

---

## Architecture

Both models share the same pattern:

```
Input (32×32×3)
  └─ UpSampling2D             # resize to meet ResNet minimums
       └─ ResNet50V2           # ImageNet weights, fully unfrozen
            └─ GlobalAvgPool
                 └─ Dense → BN → Dropout
                      └─ Dense(num_classes, softmax)
```

**Why UpSampling?**  
ResNet50V2 expects inputs of at least 32×32 but performs best at 96×96+. CIFAR images are 32×32 so we upsample before passing them to the backbone.

---

## Callbacks

| Callback            | Config key              | Purpose                              |
|---------------------|-------------------------|--------------------------------------|
| EarlyStopping       | `callbacks.early_stopping` | Stop when val_accuracy plateaus    |
| ReduceLROnPlateau   | `callbacks.reduce_lr`   | Decay LR when val_loss stalls        |
| ModelCheckpoint     | `callbacks.checkpoint`  | Save best model (CIFAR-100 only)     |

---

## Running Tests

```bash
pytest                    # run all tests
pytest -v --tb=short      # verbose
pytest --cov=src tests/   # with coverage
```

---

## GPU Tips

| Situation                          | Recommendation                        |
|------------------------------------|---------------------------------------|
| CIFAR-100 OOM on GPU               | Set `--upsample 5` (160×160 instead of 224×224) |
| Want faster training               | Reduce `epochs` in config; EarlyStopping will handle it |
| Want higher accuracy               | Increase `patience` in `early_stopping` |
| Running on CPU                     | Reduce `batch_size` to 16–32          |

---

## Results (Reference)

| Dataset   | Test Accuracy | F1-Score |
|-----------|---------------|----------|
| CIFAR-10  | ≥ 90%         | ≥ 90%    |
| CIFAR-100 | ≥ 80%         | —        |

---

## Author

**Ahmad Aloqdeh**
