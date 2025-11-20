# DRAGON Medical NLP Training Framework

End-to-end training pipeline for medical NLP tasks using DRAGON-compatible models. Supports 9 task types including binary/multi-class classification, multi-label classification, regression, and named entity recognition.

## Project Structure

```
project/
├── train_dragon.py              # Model 1: Baseline DRAGON trainer
├── train_dragon_improved.py     # Model 2: Improved trainer with medical models
├── requirements.txt             # Python dependencies
├── README.md                   # This file
├── datasets/                   # Training data directory (user-provided)
│   └── TaskXXX_Name_type-foldN/
│       ├── nlp-training-dataset.json
│       ├── nlp-validation-dataset.json
│       └── nlp-test-dataset.json
├── test_dataset_truth/         # Ground truth test labels (optional)
│   └── TaskXXX_Name_type.json
└── outputs/                    # Training outputs (auto-generated)
    └── TaskXXX_Name_type-foldN/
        ├── results.json
        ├── pytorch_model.bin
        ├── config.json
        └── tokenizer files
```

## Requirements

- **Python**: 3.8 or higher
- **CUDA**: Optional but recommended for GPU training
- **RAM**: Minimum 8GB, 16GB+ recommended
- **GPU**: NVIDIA GPU with 8GB+ VRAM recommended (supports FP16 training)

## Installation

### 1. Clone or Download Project

```bash
cd /path_where_file_is_present
```

### 2. Create Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import torch; import transformers; print('✓ All dependencies installed successfully')"
```

## Dataset Setup

### Dataset Format

Each task directory must contain three JSON files with the following structure:

**Directory naming**: `TaskXXX_Description_type-foldN` (e.g., `Task102_DiagnosisClassification_sl_bin_clf-fold0`)

**Required files**:
- `nlp-training-dataset.json` - Training data
- `nlp-validation-dataset.json` - Validation data
- `nlp-test-dataset.json` - Test data (labels optional)

### JSON Structure

```json
[
  {
    "text": "Patient presents with fever and cough...",
    "single_label_binary_classification_target": 1
  },
  {
    "text": "Normal examination findings...",
    "single_label_binary_classification_target": 0
  }
]
```

### Supported Task Types

1. **Single-label Binary Classification** (SL_BIN_CLF) - Task 102
   - Label field: `single_label_binary_classification_target`
   - Values: 0 or 1
   - Output metrics: Accuracy, Macro F1, Weighted F1, Precision, Recall, AUC/AUROC

2. **Single-label Multi-class Classification** (SL_MC_CLF) - Task 103
   - Label field: `single_label_multi_class_classification_target`
   - Values: 0, 1, 2, ..., N
   - Output metrics: Accuracy, Macro F1, Weighted F1, Precision, Recall, Kappa (unweighted & linearly weighted)

3. **Multi-label Binary Classification** (ML_BIN_CLF) - Task 104
   - Label field: `multi_label_binary_classification_target`
   - Values: [0, 1, 0, 1, ...]
   - Output metrics: Macro F1, Micro F1, Macro AUC

4. **Multi-label Multi-class Classification** (ML_MC_CLF) - Task 105
   - Label field: `multi_label_multi_class_classification_target`
   - Values: [0, 2, 1, 3, ...]
   - Output metrics: Macro F1, Micro F1, Macro AUC

5. **Single-label Regression** (SL_REG) - Task 106
   - Label field: `single_label_regression_target`
   - Values: Float numbers
   - Output metrics: MAE, MSE, RMSE, RSMAPE (multiple epsilon values)


### Text Field Options

The system auto-detects text from these fields (in order):
- `text`
- `text_parts`
- `report_text`
- `sentence`
- `content`

### Initializing Dataset

#### Option 1: Place Dataset in Project Directory

```bash
mkdir -p datasets
# Copy your task directories into datasets/
cp -r /path/to/Task102_Example_sl_mc_clf-fold0 datasets/
```

#### Option 2: Use Absolute Path

You can provide the absolute path to your dataset directory when running training.

### Test Dataset Truth (Optional)

For proper test evaluation with ground truth labels:

1. Create `test_dataset_truth/` directory in project root
2. Place test JSONs named after base task (without fold suffix)

```bash
mkdir -p test_dataset_truth
# Copy truth files
cp /path/to/Task102_Example_sl_mc_clf.json test_dataset_truth/
```

**File naming**: Remove the `-foldN` suffix from the filename.

Example:
- Training data: `datasets/Task102_Example_sl_mc_clf-fold0/`
- Truth file: `test_dataset_truth/Task102_Example_sl_mc_clf.json`

## Usage

### Model 1: Baseline DRAGON Trainer

Uses default DRAGON model: `joeranbosma/dragon-bert-base-mixed-domain`

**Basic usage**:

```bash
python train_dragon.py \
  --task_dir datasets/Task102_Example_sl_mc_clf-fold0 \
  --output_root ./outputs
```

**With test truth evaluation**:

```bash
python train_dragon.py \
  --task_dir datasets/Task102_Example_sl_mc_clf-fold0 \
  --output_root ./outputs \
  --test_truth_root ./test_dataset_truth
```

**Full example with all parameters**:

```bash
python train_dragon.py \
  --task_dir datasets/Task102_Example_sl_mc_clf-fold0 \
  --model_name joeranbosma/dragon-bert-base-mixed-domain \
  --output_root ./outputs \
  --max_len 512 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 16 \
  --learning_rate 2e-5 \
  --num_train_epochs 3 \
  --weight_decay 0.01 \
  --gradient_accumulation_steps 1 \
  --early_stopping_patience 2 \
  --warmup_steps 0 \
  --seed 42 \
  --test_truth_root ./test_dataset_truth
```

### Model 2: Improved DRAGON Trainer

Supports medical domain-specific models via `--model_architecture`.

**Available architectures**:
- `pubmedbert`: microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract
- `clinicalbert`: emilyalsentzer/Bio_ClinicalBERT

**Basic usage with PubMedBERT**:

```bash
python train_dragon_improved.py \
  --task_dir datasets/Task102_Example_sl_mc_clf-fold0 \
  --model_architecture pubmedbert \
  --output_root ./outputs
```

**With ClinicalBERT**:

```bash
python train_dragon_improved.py \
  --task_dir datasets/Task102_Example_sl_mc_clf-fold0 \
  --model_architecture clinicalbert \
  --output_root ./outputs \
  --test_truth_root ./test_dataset_truth
```

**Full example**:

```bash
python train_dragon_improved.py \
  --task_dir datasets/Task102_Example_sl_mc_clf-fold0 \
  --model_architecture pubmedbert \
  --output_root ./outputs \
  --max_len 512 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 16 \
  --learning_rate 2e-5 \
  --num_train_epochs 3 \
  --weight_decay 0.01 \
  --gradient_accumulation_steps 1 \
  --early_stopping_patience 2 \
  --warmup_steps 0 \
  --seed 42 \
  --test_truth_root ./test_dataset_truth
```

## Command Line Arguments

### Common Arguments (Both Models)

| Argument | Default | Description |
|----------|---------|-------------|
| `--task_dir` | **Required** | Path to task directory with train/val/test JSONs |
| `--output_root` | `./outputs` | Root directory for outputs |
| `--text_field` | Auto-detect | Text field name in JSON |
| `--label_field` | Auto-detect | Label field name in JSON |
| `--max_len` | `512` | Maximum sequence length |
| `--per_device_train_batch_size` | `8` | Training batch size per device |
| `--per_device_eval_batch_size` | `16` | Evaluation batch size per device |
| `--learning_rate` | `2e-5` | Learning rate |
| `--num_train_epochs` | `3` | Number of training epochs |
| `--weight_decay` | `0.01` | Weight decay for optimizer |
| `--gradient_accumulation_steps` | `1` | Gradient accumulation steps |
| `--early_stopping_patience` | `2` | Early stopping patience (epochs) |
| `--warmup_steps` | `0` | Warmup steps |
| `--max_grad_norm` | `1.0` | Maximum gradient norm |
| `--seed` | `42` | Random seed |
| `--test_truth_root` | Auto-detect | Root folder for test truth JSONs |

### Model 1 Specific

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_name` | `joeranbosma/dragon-bert-base-mixed-domain` | HuggingFace model name |

### Model 2 Specific

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_architecture` | `pubmedbert` | Model architecture (`pubmedbert` or `clinicalbert`) |

## Output Structure

Training produces the following outputs in `outputs/TaskXXX_Name_type-foldN/`:

```
outputs/Task102_DiagnosisClassification_sl_bin_clf-fold0/
├── results.json           # Complete metrics and metadata
├── pytorch_model.bin      # Trained model weights
├── config.json           # Model configuration
├── tokenizer_config.json # Tokenizer configuration
├── vocab.txt             # Vocabulary
├── special_tokens_map.json
└── checkpoint-*/         # Training checkpoints
```

### results.json Structure

```json
{
  "meta": {
    "task_name": "Task102_Example_sl_mc_clf-fold0",
    "task_type": "SL_MC_CLF",
    "model_name": "joeranbosma/dragon-bert-base-mixed-domain",
    "num_labels": 2,
    "text_field": "text",
    "label_field": "single_label_binary_classification_target",
    "training_params": {...}
  },
  "results": {
    "val_metrics": {
      "accuracy": 0.95,
      "macro_f1": 0.94,
      "auc": 0.98
    },
    "test_metrics": {
      "accuracy": 0.93,
      "macro_f1": 0.92,
      "auc": 0.97
    },
    "test_source": "truth"
  },
  "summary": {...}
}
```

## Metrics by Task Type

### Task 102: Single-label Binary Classification (SL_BIN_CLF)
- **Accuracy**: Overall prediction accuracy
- **Macro F1**: F1 score averaged across both classes
- **Weighted F1**: Class-weighted F1 score
- **Precision**: Macro-averaged precision
- **Recall**: Macro-averaged recall
- **AUC/AUROC**: Area under ROC curve

### Task 103: Single-label Multi-class Classification (SL_MC_CLF)
- **Accuracy**: Overall prediction accuracy
- **Macro F1**: F1 score averaged across all classes
- **Weighted F1**: Class-weighted F1 score
- **Precision**: Macro-averaged precision
- **Recall**: Macro-averaged recall
- **Kappa (unweighted)**: Cohen's kappa coefficient
- **Kappa (linearly weighted)**: Linearly weighted kappa

### Task 104: Multi-label Binary Classification (ML_BIN_CLF)
- **Macro F1**: F1 averaged across all labels
- **Micro F1**: F1 computed globally across all label-sample pairs
- **Macro AUC**: AUC averaged across all labels

### Task 105: Multi-label Multi-class Classification (ML_MC_CLF)
- **Macro F1**: F1 averaged across all labels
- **Micro F1**: F1 computed globally
- **Macro AUC**: AUC averaged across all labels

### Task 106: Single-label Regression (SL_REG)
- **MAE**: Mean Absolute Error
- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **RSMAPE**: Root Symmetric Mean Absolute Percentage Error
  - Computed with epsilon values: 0.0, 0.01, 0.1, 1.0

### Task 107: Multi-label Regression (ML_REG)
- **MAE**: Mean Absolute Error (averaged across targets)
- **MSE**: Mean Squared Error (averaged across targets)
- **RMSE**: Root Mean Squared Error (averaged across targets)
- **RSMAPE**: Root Symmetric Mean Absolute Percentage Error
  - Computed with epsilon values: 0.0, 0.01, 0.1, 1.0


## Features

### Automatic Detection
- Task type from label field name
- Text and label fields from JSON structure
- Number of labels from data

### Training Features
- FP16 mixed precision (automatic with CUDA)
- Early stopping
- Gradient accumulation
- Weight decay
- Learning rate warmup
- Gradient clipping

### Best Practices
- Saves best model based on validation metrics
- Comprehensive evaluation on validation and test sets
- Proper handling of missing labels
- Support for multiple text field formats

## Troubleshooting

### CUDA Out of Memory

Reduce batch size and increase gradient accumulation:

```bash
python train_dragon.py \
  --task_dir datasets/Task102_DiagnosisClassification_sl_bin_clf \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 2
```

### Field Detection Errors

Manually specify fields:

```bash
python train_dragon.py \
  --task_dir datasets/Task102_DiagnosisClassification_sl_bin_clf \
  --text_field "report_text" \
  --label_field "single_label_binary_classification_target"
```

### Model Download Issues

Pre-download models:

```python
from transformers import AutoModel, AutoTokenizer
model = AutoModel.from_pretrained("joeranbosma/dragon-bert-base-mixed-domain")
tokenizer = AutoTokenizer.from_pretrained("joeranbosma/dragon-bert-base-mixed-domain")
```

## Examples


### Training All Available Tasks (102-107)

```bash
# Task 102: Single-label Binary Classification
python train_dragon.py \
  --task_dir datasets/Task102_Example_sl_mc_clf-fold0 \
  --test_truth_root ./test_dataset_truth

# Task 103: Single-label Multi-class Classification
python train_dragon.py \
  --task_dir datasets/Task103_Example_mednli-fold0 \
  --test_truth_root ./test_dataset_truth

# Task 104: Multi-label Binary Classification
python train_dragon.py \
  --task_dir datasets/Task104_Example_ml_bin_clf-fold0 \
  --test_truth_root ./test_dataset_truth

# Task 105: Multi-label Multi-class Classification
python train_dragon.py \
  --task_dir datasets/Task105_Example_ml_mc_clf-fold0 \
  --test_truth_root ./test_dataset_truth

# Task 106: Single-label Regression
python train_dragon.py \
  --task_dir datasets/Task106_Example_sl_reg-fold0 \
  --test_truth_root ./test_dataset_truth

# Task 107: Multi-label Regression
python train_dragon.py \
  --task_dir datasets/Task107_Example_ml_reg-fold0 \
  --test_truth_root ./test_dataset_truth
```

### Comparing Models

```bash
# Baseline DRAGON
python train_dragon.py \
  --task_dir datasets/Task102_Example_sl_mc_clf-fold0 \
  --output_root ./outputs

# PubMedBERT
python train_dragon_improved.py \
  --task_dir datasets/Task102_Example_sl_mc_clf-fold0 \
  --model_architecture pubmedbert \
  --output_root ./outputs

# ClinicalBERT
python train_dragon_improved.py \
  --task_dir datasets/Task102_Example_sl_mc_clf-fold0 \
  --model_architecture clinicalbert \
  --output_root ./outputs
```

### Training on CPU (No CUDA)

The scripts automatically detect and use CPU if CUDA is unavailable. No special flags needed.

