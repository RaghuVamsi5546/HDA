#!/usr/bin/env python3
"""
Model 1: Baseline DRAGON Trainer

Trains single-fold DRAGON medical NLP tasks (binary, multi-class, entailment, multi-label, regression, etc.)
- Auto-detects text and label fields for all 9 DRAGON task types
- Uses fp16, CUDA if available
- Early stopping, weight decay, gradient accumulation
- Proper test set evaluation with ground-truth test JSON from --test_truth_root
- Comprehensive metrics: AUC, Kappa, RSMAPE, F1, etc.
- Saves: outputs/<task_name>/results.json

Default model: joeranbosma/dragon-bert-base-mixed-domain
"""

import os
import json
import argparse
import random
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    cohen_kappa_score,
    mean_absolute_error,
    mean_squared_error,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)

# ---------------- Utils ----------------
def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def write_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

# ---------------- Task type detection ----------------
def detect_task_type(label_field: str, sample_labels: List[Any]) -> str:
    """Detect DRAGON task type from label field name and sample data."""
    if "single_label_binary_classification" in label_field:
        return "SL_BIN_CLF"
    elif "single_label_multi_class_classification" in label_field:
        return "SL_MC_CLF"
    elif "multi_label_binary_classification" in label_field:
        return "ML_BIN_CLF"
    elif "multi_label_multi_class_classification" in label_field:
        return "ML_MC_CLF"
    elif "single_label_regression" in label_field:
        return "SL_REG"
    elif "multi_label_regression" in label_field:
        return "ML_REG"
    elif "named_entity_recognition" in label_field and "multi_label" not in label_field:
        return "SL_NER"
    elif "multi_label_named_entity_recognition" in label_field:
        return "ML_NER"
    elif "entailment" in label_field.lower():
        return "SL_MC_CLF"

    # Fallback: infer from data
    if sample_labels:
        first = sample_labels[0]
        if isinstance(first, (list, tuple)):
            return "ML_BIN_CLF"
        elif isinstance(first, (int, bool)) and all(
            x in [0, 1, True, False] for x in sample_labels[:10] if x is not None
        ):
            return "SL_BIN_CLF"
        elif isinstance(first, (int, str)):
            return "SL_MC_CLF"
        elif isinstance(first, float):
            return "SL_REG"

    return "SL_MC_CLF"

# ---------------- Dataset ----------------
class DragonTaskDataset(Dataset):
    """
    Universal dataset wrapper for DRAGON tasks.
    Supports:
    - Text fields: 'text', 'text_parts', 'report_text', 'sentence', 'content'
    - Single-label + multi-label classification
    - Regression
    """
    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer,
        text_field: str,
        label_field: str,
        max_length: int = 512,
        is_regression: bool = False,
        is_multilabel: bool = False,  # only used for ML_BIN_CLF
    ):
        self.records = records
        self.tokenizer = tokenizer
        self.text_field = text_field
        self.label_field = label_field
        self.max_length = max_length
        self.is_regression = is_regression
        self.is_multilabel = is_multilabel  # True only for ML_BIN_CLF

        raw_labels = [self._get_label(r) for r in records]
        known = [self._label_key(x) for x in raw_labels if x is not None]

        if is_regression or is_multilabel:
            # For regression and multi-label binary we don't need label2id / id2label
            self.unique_raw_labels = []
            self.label2id = {}
            self.id2label = {}
        else:
            # Single-output classification (SL_BIN_CLF, SL_MC_CLF, ML_MC_CLF as joint classes)
            self.unique_raw_labels = sorted(list({x for x in known}))
            self.label2id = {lab: idx for idx, lab in enumerate(self.unique_raw_labels)}
            self.id2label = {v: k for k, v in self.label2id.items()}

        # For multi-label binary tasks, infer label dimension
        self.label_dim = None
        if self.is_multilabel and raw_labels:
            first = raw_labels[0]
            if isinstance(first, (list, tuple)):
                self.label_dim = len(first)

    def _get_text(self, rec: Dict[str, Any]) -> str:
        val = rec.get(self.text_field)
        if isinstance(val, list):
            return " ".join(map(str, val))
        if val is not None:
            return str(val)
        for key in ["text", "text_parts", "report_text", "sentence", "content"]:
            val = rec.get(key)
            if isinstance(val, list):
                return " ".join(map(str, val))
            if val is not None:
                return str(val)
        return ""

    def _get_label(self, rec: Dict[str, Any]):
        if self.label_field and "." in self.label_field:
            val = rec
            for p in self.label_field.split("."):
                val = val[p] if isinstance(val, dict) else None
                if val is None:
                    break
            return val
        return rec.get(self.label_field)

    def _label_key(self, raw):
        # Regression: scalar or vector of floats
        if self.is_regression:
            if raw is None:
                return None
            if isinstance(raw, (list, tuple)):
                return [float(v) if v is not None else 0.0 for v in raw]
            return float(raw)

        # Multi-label binary (ML_BIN_CLF): list of 0/1/bool -> float vector
        if self.is_multilabel:
            if raw is None:
                return None
            if isinstance(raw, (list, tuple)):
                vec = []
                for v in raw:
                    if isinstance(v, bool):
                        vec.append(float(v))
                    elif v is None:
                        vec.append(0.0)
                    elif isinstance(v, (int, float)):
                        vec.append(float(v))
                    elif isinstance(v, str):
                        s = v.strip()
                        if s.lower() in ("true", "false"):
                            vec.append(float(s.lower() == "true"))
                        else:
                            try:
                                vec.append(float(s))
                            except Exception:
                                vec.append(0.0)
                    else:
                        vec.append(0.0)
                return vec
            # scalar fallback
            if isinstance(raw, bool):
                return [float(raw)]
            if isinstance(raw, (int, float)):
                return [float(raw)]
            return [0.0]

        # Single-output classification (SL_BIN_CLF, SL_MC_CLF, ML_MC_CLF-as-joint)
        if isinstance(raw, (list, tuple)):
            # For ML_MC_CLF we treat the whole list as one joint class
            return tuple(raw)
        if isinstance(raw, bool):
            return int(raw)
        if raw is None:
            return None
        if isinstance(raw, (int, float)):
            return int(raw)
        if isinstance(raw, str):
            rs = raw.strip()
            if rs.lower() in ("true", "false"):
                return int(rs.lower() == "true")
            try:
                return int(rs)
            except Exception:
                return rs
        return raw

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        text = self._get_text(rec)
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )
        raw_label = self._get_label(rec)

        if self.is_regression:
            if raw_label is None:
                enc["labels"] = -100.0
            elif isinstance(raw_label, (list, tuple)):
                enc["labels"] = [float(v) if v is not None else 0.0 for v in raw_label]
            else:
                enc["labels"] = float(raw_label)
        elif self.is_multilabel:
            key = self._label_key(raw_label)
            enc["labels"] = key if key is not None else [0.0] * (self.label_dim or 1)
        else:
            label_key = self._label_key(raw_label)
            enc["labels"] = -100 if label_key is None else self.label2id[label_key]

        return enc

# ---------------- Field detection ----------------
def detect_fields(
    sample: Dict[str, Any],
    text_field: Optional[str],
    label_field: Optional[str],
) -> Tuple[str, str]:
    t = text_field
    l = label_field

    if not t:
        for cand in ("text", "text_parts", "report_text", "sentence", "content"):
            if cand in sample:
                t = cand
                break

    dragon_label_candidates = (
        "single_label_binary_classification_target",
        "single_label_multi_class_classification_target",
        "multi_label_binary_classification_target",
        "multi_label_multi_class_classification_target",
        "single_label_regression_target",
        "multi_label_regression_target",
        "named_entity_recognition_target",
        "multi_label_named_entity_recognition_target",
        "label",
        "target",
    )
    if not l:
        for cand in dragon_label_candidates:
            if cand in sample:
                l = cand
                break
        if l is None:
            for k, v in sample.items():
                if isinstance(v, bool) or (isinstance(v, (int, float)) and v in (0, 1)):
                    l = k
                    break

    if not t or not l:
        raise RuntimeError(
            "Could not auto-detect text or label field; please specify --text_field/--label_field"
        )
    return t, l

# ---------------- Metrics ----------------
def compute_rsmape(y_true, y_pred, epsilon=4.0):
    """Root Symmetric Mean Absolute Percentage Error."""
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred) + epsilon) / 2
    return np.sqrt(np.mean((numerator / denominator) ** 2))

def compute_comprehensive_metrics(pred, task_type: str, num_labels: int, is_multilabel: bool):
    """Compute task-specific metrics for all DRAGON task types."""
    labels = pred.label_ids
    results = {}

    # Regression
    if task_type in ["SL_REG", "ML_REG"]:
        preds = pred.predictions
        if preds.ndim > 1 and preds.shape[1] == 1:
            preds = preds[:, 0]

        valid_mask = labels != -100.0
        labels_valid = labels[valid_mask]
        preds_valid = preds[valid_mask]

        if len(labels_valid) > 0:
            mae = mean_absolute_error(labels_valid, preds_valid)
            mse = mean_squared_error(labels_valid, preds_valid)
            rmse = np.sqrt(mse)
            rsmape = compute_rsmape(labels_valid, preds_valid)

            results.update(
                {
                    "mae": float(mae),
                    "mse": float(mse),
                    "rmse": float(rmse),
                    "rsmape": float(rsmape),
                    "rsmape_eps4": float(compute_rsmape(labels_valid, preds_valid, epsilon=4.0)),
                    "rsmape_eps0.4": float(compute_rsmape(labels_valid, preds_valid, epsilon=0.4)),
                    "rsmape_eps0.04": float(compute_rsmape(labels_valid, preds_valid, epsilon=0.04)),
                }
            )
        return results

    # Multi-label binary (ML_BIN_CLF)
    if is_multilabel:
        labels = labels.astype(float)
        logits = pred.predictions
        probs = 1.0 / (1.0 + np.exp(-logits))  # sigmoid
        preds_bin = (probs >= 0.5).astype(int)

        macro_f1 = f1_score(labels, preds_bin, average="macro", zero_division=0)
        micro_f1 = f1_score(labels, preds_bin, average="micro", zero_division=0)
        try:
            macro_auc = roc_auc_score(labels, probs, average="macro")
        except Exception as e:
            print(f"Could not compute macro AUC (multi-label): {e}")
            macro_auc = float("nan")

        results.update(
            {
                "macro_f1": float(macro_f1),
                "micro_f1": float(micro_f1),
                "macro_auc": float(macro_auc),
            }
        )
        return results

    # Single-label classification (SL_BIN_CLF, SL_MC_CLF, ML_MC_CLF-as-joint)
    preds = np.argmax(pred.predictions, axis=1)
    probs = torch.softmax(torch.tensor(pred.predictions), dim=1).numpy()

    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    prec = precision_score(labels, preds, average="macro", zero_division=0)
    rec = recall_score(labels, preds, average="macro", zero_division=0)

    results.update(
        {
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "precision": float(prec),
            "recall": float(rec),
        }
    )

    if num_labels == 2 and task_type == "SL_BIN_CLF":
        try:
            auc = roc_auc_score(labels, probs[:, 1])
            results["auc"] = float(auc)
            results["auroc"] = float(auc)
        except Exception as e:
            print(f"Could not compute AUC: {e}")

    if task_type in ["SL_MC_CLF", "ML_MC_CLF"] and num_labels > 2:
        try:
            kappa = cohen_kappa_score(labels, preds)
            kappa_linear = cohen_kappa_score(labels, preds, weights="linear")
            results["unweighted_kappa"] = float(kappa)
            results["linearly_weighted_kappa"] = float(kappa_linear)
            results["kappa"] = float(kappa)
        except Exception as e:
            print(f"Could not compute Kappa: {e}")

    return results

# ---------------- Training + Evaluation ----------------
def train_single_fold(
    task_dir: str,
    model_name: str,
    output_root: str,
    text_field: Optional[str],
    label_field: Optional[str],
    max_len: int,
    per_device_train_batch_size: int,
    per_device_eval_batch_size: int,
    learning_rate: float,
    num_train_epochs: int,
    weight_decay: float,
    gradient_accumulation_steps: int,
    early_stopping_patience: int,
    warmup_steps: int,
    max_grad_norm: float,
    seed: int,
    test_truth_root: Optional[str] = None,
):
    train_path = os.path.join(task_dir, "nlp-training-dataset.json")
    val_path = os.path.join(task_dir, "nlp-validation-dataset.json")

    if not os.path.exists(train_path) or not os.path.exists(val_path):
        raise FileNotFoundError(f"Training or validation json missing in {task_dir}")

    train_records = read_json(train_path)
    val_records = read_json(val_path)

    test_records = None
    test_source = None

    orig_test_path = os.path.join(task_dir, "nlp-test-dataset.json")

    # Resolve default test_truth_root = <project_root>/test_dataset_truth
    task_dir_abs = os.path.abspath(task_dir)
    datasets_root = os.path.dirname(task_dir_abs)       # .../datasets
    project_root = os.path.dirname(datasets_root)       # .../
    default_truth_root = os.path.join(project_root, "test_dataset_truth")

    # If user didn't pass --test_truth_root but the default folder exists, use it
    if test_truth_root is None and os.path.isdir(default_truth_root):
        test_truth_root = default_truth_root

    # Task dir name: Task101_Example_sl_bin_clf-fold0  → truth file: Task101_Example_sl_bin_clf.json
    task_name = os.path.basename(task_dir_abs)
    base_task_name = task_name.split("-fold")[0]
    truth_file = f"{base_task_name}.json"

    truth_test_path = (
        os.path.join(test_truth_root, truth_file) if test_truth_root is not None else None
    )

    # Priority: 1) truth JSON  2) original nlp-test-dataset.json
    if truth_test_path is not None and os.path.exists(truth_test_path):
        print(f"[✓] Using TEST TRUTH file: {truth_test_path}")
        test_records = read_json(truth_test_path)
        test_source = "truth"

    elif os.path.exists(orig_test_path):
        print(f"[!] Truth test not found. Using original test: {orig_test_path}")
        test_records = read_json(orig_test_path)
        test_source = "original"

    else:
        print("[!] No test file found; skipping test evaluation.")
        test_records = None
        test_source = None


    # ---------- Fields & task type ----------
    sample = train_records[0] if train_records else {}
    t_field, l_field = detect_fields(sample, text_field, label_field)
    print(f"Auto-detected fields -> text: {t_field}  label: {l_field}")

    sample_labels = [r.get(l_field) for r in train_records[:20]]
    task_type = detect_task_type(l_field, sample_labels)
    # NOTE: only ML_BIN_CLF is treated as "multi-label" (vector of 0/1)
    is_regression = task_type in ["SL_REG", "ML_REG"]
    is_multilabel = task_type == "ML_BIN_CLF"
    print(f"Detected task type: {task_type} (regression={is_regression}, multilabel={is_multilabel})")

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    train_ds = DragonTaskDataset(
        train_records,
        tokenizer,
        t_field,
        l_field,
        max_length=max_len,
        is_regression=is_regression,
        is_multilabel=is_multilabel,
    )
    val_ds = DragonTaskDataset(
        val_records,
        tokenizer,
        t_field,
        l_field,
        max_length=max_len,
        is_regression=is_regression,
        is_multilabel=is_multilabel,
    )

    # Determine num_labels
    if is_multilabel:
        num_labels = train_ds.label_dim or 1
    elif is_regression:
        num_labels = 1 if not isinstance(train_ds._label_key(train_records[0].get(l_field)), list) else len(
            train_ds._label_key(train_records[0].get(l_field))
        )
    else:
        val_ds.label2id = train_ds.label2id
        val_ds.id2label = train_ds.id2label
        num_labels = len(train_ds.unique_raw_labels)

    print(
        "Number of labels:",
        num_labels,
        "label2id:" if not (is_regression or is_multilabel) else "label2id: N/A",
        train_ds.label2id if not (is_regression or is_multilabel) else "",
    )

    if (not is_regression and not is_multilabel) and num_labels < 2:
        raise RuntimeError(f"Only {num_labels} distinct labels found; check label field or task type.")

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    if is_multilabel:
        model.config.problem_type = "multi_label_classification"

    task_name = os.path.basename(task_dir.rstrip("/\\"))
    outdir = os.path.join(output_root, task_name)
    os.makedirs(outdir, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    print("Device:", device, "FP16:", use_cuda)

    def compute_metrics_wrapper(pred):
        return compute_comprehensive_metrics(pred, task_type, num_labels, is_multilabel=is_multilabel)

    training_args = TrainingArguments(
        output_dir=outdir,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1" if not is_regression else "eval_rsmape",
        greater_is_better=True if not is_regression else False,
        save_total_limit=3,
        fp16=use_cuda,
        gradient_accumulation_steps=gradient_accumulation_steps,
        report_to="none",
        remove_unused_columns=False,
        max_grad_norm=max_grad_norm,
        warmup_steps=warmup_steps,
    )

    data_collator = DataCollatorWithPadding(tokenizer)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_wrapper,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True

    print("Starting training:", task_name)
    trainer.train()
    trainer.save_model(outdir)
    tokenizer.save_pretrained(outdir)

    results: Dict[str, Any] = {}
    val_pred = trainer.predict(val_ds)
    results["val_metrics"] = val_pred.metrics

    if test_records:
        has_label = any(r.get(l_field) is not None for r in test_records)
        if has_label:
            print(f"Evaluating on TEST set with ground-truth labels (source: {test_source}).")
            test_ds = DragonTaskDataset(
                test_records,
                tokenizer,
                t_field,
                l_field,
                max_length=max_len,
                is_regression=is_regression,
                is_multilabel=is_multilabel,
            )
            if not (is_regression or is_multilabel):
                test_ds.label2id = train_ds.label2id
                test_ds.id2label = train_ds.id2label
            test_pred = trainer.predict(test_ds)
            results["test_metrics"] = test_pred.metrics
            results["test_source"] = test_source
        else:
            print("Test file has no labels; skipping test metrics.")
            results["test_metrics"] = None
            results["test_source"] = None

    # --- Make label2id JSON-serializable (tuple keys -> strings) ---
    if not (is_regression or is_multilabel):
        serializable_label2id = {str(k): int(v) for k, v in train_ds.label2id.items()}
        serializable_id2label = {int(k): v for k, v in train_ds.id2label.items()}
    else:
        serializable_label2id = {}
        serializable_id2label = {}

    meta = {
        "task_name": task_name,
        "task_type": task_type,
        "label2id": serializable_label2id,
        "id2label": serializable_id2label,
        "num_labels": num_labels,
        "text_field": t_field,
        "label_field": l_field,
        "task_dir": task_dir,
        "model_name": model_name,
        "test_truth_root": test_truth_root,
        "training_params": {
            "learning_rate": learning_rate,
            "num_train_epochs": num_train_epochs,
            "batch_size": per_device_train_batch_size,
            "weight_decay": weight_decay,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "early_stopping_patience": early_stopping_patience,
            "warmup_steps": warmup_steps,
            "seed": seed,
        },
    }

    output = {
        "meta": meta,
        "results": results,
        "summary": {
            "task_name": task_name,
            "task_type": task_type,
            "model": model_name,
            "val_metrics": results.get("val_metrics", {}),
            "test_metrics": results.get("test_metrics", {}),
        },
    }

    write_json(os.path.join(outdir, "results.json"), output)
    print("Run complete. Outputs saved to:", outdir)
    print(f"Validation metrics: {results.get('val_metrics', {})}")
    if results.get("test_metrics"):
        print(f"Test metrics: {results.get('test_metrics', {})}")

    return outdir, meta, results

# ---------------- CLI ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_dir", type=str, required=True, help="Path to task directory with train/val/test JSONs")
    parser.add_argument(
        "--model_name",
        type=str,
        default="joeranbosma/dragon-bert-base-mixed-domain",
        help="HuggingFace model name",
    )
    parser.add_argument("--output_root", type=str, default="./outputs", help="Root directory for outputs")
    parser.add_argument("--text_field", type=str, default=None, help="Text field name (auto-detected if not provided)")
    parser.add_argument("--label_field", type=str, default=None, help="Label field name (auto-detected if not provided)")
    parser.add_argument("--max_len", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--early_stopping_patience", type=int, default=2, help="Early stopping patience")
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--test_truth_root",
        type=str,
        default=None,
        help="Root folder containing test truth JSONs (e.g., Task105_Example_ml_mc_clf.json)",
    )
    args = parser.parse_args()

    train_single_fold(
        args.task_dir,
        args.model_name,
        args.output_root,
        args.text_field,
        args.label_field,
        args.max_len,
        args.per_device_train_batch_size,
        args.per_device_eval_batch_size,
        args.learning_rate,
        args.num_train_epochs,
        args.weight_decay,
        args.gradient_accumulation_steps,
        args.early_stopping_patience,
        args.warmup_steps,
        args.max_grad_norm,
        args.seed,
        test_truth_root=args.test_truth_root,
    )
