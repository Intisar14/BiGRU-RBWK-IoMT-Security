"""End-to-end training, RBWK optimization, metaheuristic & baseline benchmarking,
statistical significance testing, and evaluation script strictly following the
Proposed Methodology PDF (Sections 2-4, Figure 1 / Paper Fig. 4).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import ttest_rel, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, TensorDataset

from src.metaheuristics import run_metaheuristic
from src.models import (
    AutoencoderClassifier,
    BiGRURBWKClassifier,
    CNN1DClassifier,
    CNNLSTMHybridClassifier,
    LSTMClassifier,
    count_trainable_params,
)
from src.preprocessing import IoMTPreprocessor, reshape_for_bigru
from src.rbwk import RBWKOptimizer


BASE_DIR = Path(r"D:\IoMT-BiGRU-RBWK")
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

FIXED_DROPOUT = 0.5
FIXED_L2_WEIGHT_DECAY = 1e-4


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    num_classes = len(class_names)
    if num_classes == 2:
        y_pred = (y_prob[:, 1] >= threshold).astype(np.int64)
        avg = "binary"
        auc = float(roc_auc_score(y_true, y_prob[:, 1]))
    else:
        y_pred = np.argmax(y_prob, axis=1)
        avg = "weighted"
        y_bin = label_binarize(y_true, classes=list(range(num_classes)))
        auc = float(roc_auc_score(y_bin, y_prob, average="weighted", multi_class="ovr"))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
        "auc_roc": auc,
        "confusion_matrix": cm.tolist(),
    }


def compute_threshold_roc_points(y_true: np.ndarray, y_prob: np.ndarray) -> List[Dict[str, float]]:
    """Compute FPR and TPR across thresholds 0.00..1.00 (Fig. 8)."""
    num_classes = y_prob.shape[1]
    thresholds = np.round(np.linspace(0.0, 1.0, 21), 2)
    points: List[Dict[str, float]] = []

    if num_classes == 2:
        pos_scores = y_prob[:, 1]
        for th in thresholds:
            pred_pos = pos_scores >= th
            tp = int(np.sum((y_true == 1) & pred_pos))
            fp = int(np.sum((y_true == 0) & pred_pos))
            fn = int(np.sum((y_true == 1) & (~pred_pos)))
            tn = int(np.sum((y_true == 0) & (~pred_pos)))
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            points.append({"threshold": float(th), "tpr": float(tpr), "fpr": float(fpr)})
    else:
        y_bin = label_binarize(y_true, classes=list(range(num_classes)))
        for th in thresholds:
            tprs, fprs = [], []
            for c in range(num_classes):
                pred_pos = y_prob[:, c] >= th
                yt = y_bin[:, c]
                tp = int(np.sum((yt == 1) & pred_pos))
                fp = int(np.sum((yt == 0) & pred_pos))
                fn = int(np.sum((yt == 1) & (~pred_pos)))
                tn = int(np.sum((yt == 0) & (~pred_pos)))
                tprs.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
                fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
            points.append(
                {
                    "threshold": float(th),
                    "tpr": float(np.mean(tprs)),
                    "fpr": float(np.mean(fprs)),
                }
            )
    return points


def train_pytorch_model(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    lr: float,
    weight_decay: float = FIXED_L2_WEIGHT_DECAY,
    batch_size: int = 64,
    is_autoencoder: bool = False,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    device = torch.device("cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    best_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    curve: List[Dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            if is_autoencoder:
                recon, logits = model.reconstruct_and_classify(xb)
                loss = criterion(logits, yb) + 0.25 * mse_loss(recon, xb.reshape(xb.size(0), -1))
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * xb.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_preds = torch.argmax(val_logits, dim=1)
            val_acc = float((val_preds == y_val_t).float().mean().item())

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        curve.append(
            {
                "epoch": ep,
                "train_loss": tr_loss_sum / max(1, len(X_tr)),
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

    model.load_state_dict(best_state)
    return model, curve


@torch.no_grad()
def predict_probs(model: nn.Module, X_seq: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    probs_list: List[np.ndarray] = []
    for start in range(0, len(X_seq), batch_size):
        xb = torch.from_numpy(X_seq[start : start + batch_size])
        logits = model(xb)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        probs_list.append(probs)
    return np.vstack(probs_list)


def measure_inference_latency(model: nn.Module, sample_seq: np.ndarray, runs: int = 300) -> float:
    model.eval()
    x_one = torch.from_numpy(sample_seq[:1])
    with torch.no_grad():
        for _ in range(20):
            _ = model(x_one)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(x_one)
        elapsed = (time.perf_counter() - t0) / runs * 1000.0
    return float(elapsed)


def eval_adversarial_robustness(
    model: nn.Module,
    X_test_seq: np.ndarray,
    y_test: np.ndarray,
    eps_fgsm: float = 0.05,
    eps_pgd: float = 0.10,
) -> Dict[str, float]:
    """Evaluate accuracy under FGSM (eps=0.05) and PGD (eps=0.10) perturbations (Table 13)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    n_eval = min(len(X_test_seq), 3000)
    x_orig = torch.from_numpy(X_test_seq[:n_eval].copy())
    y_t = torch.from_numpy(y_test[:n_eval].copy())

    with torch.no_grad():
        clean_acc = float((torch.argmax(model(x_orig), dim=1) == y_t).float().mean().item())

    x_fgsm = x_orig.clone().detach().requires_grad_(True)
    loss = criterion(model(x_fgsm), y_t)
    model.zero_grad()
    loss.backward()
    with torch.no_grad():
        x_adv_fgsm = x_orig + eps_fgsm * x_fgsm.grad.sign()
        fgsm_acc = float((torch.argmax(model(x_adv_fgsm), dim=1) == y_t).float().mean().item())

    x_adv = x_orig.clone().detach()
    alpha = eps_pgd / 4.0
    for _ in range(5):
        x_adv.requires_grad_(True)
        loss = criterion(model(x_adv), y_t)
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            x_adv = x_adv + alpha * x_adv.grad.sign()
            delta = torch.clamp(x_adv - x_orig, min=-eps_pgd, max=eps_pgd)
            x_adv = (x_orig + delta).detach()

    with torch.no_grad():
        pgd_acc = float((torch.argmax(model(x_adv), dim=1) == y_t).float().mean().item())

    return {
        "clean_accuracy": clean_acc,
        "fgsm_eps005_accuracy": fgsm_acc,
        "pgd_eps010_accuracy": pgd_acc,
    }


def run_dataset_pipeline(
    dataset_key: str,
    df: pd.DataFrame,
    feature_cols: List[str],
    y: np.ndarray,
    class_names: List[str],
    n_select_features: int,
    seq_candidates: List[int],
) -> Dict[str, Any]:
    print(f"\n{'='*60}\nRunning exact paper pipeline on {dataset_key} ({len(df)} samples)\n{'='*60}")
    t_start = time.perf_counter()

    prep = IoMTPreprocessor(
        dataset_name=dataset_key,
        target_names=class_names,
        n_select_features=n_select_features,
        z_threshold=3.0,
        random_state=42,
    )
    data = prep.fit_prepare(
        df=df,
        feature_cols=feature_cols,
        y=y,
        class_names=class_names,
        rus_strategy="auto",  # Strict 1:1 RUS (Eq. 2 / Sec. 3.4)
    )

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    num_classes = len(class_names)

    print(f"Original class counts:       {data['orig_counts']}")
    print(f"1:1 RUS balanced counts:     {data['rus_counts']}")
    print(f"Train (85%) / Test (15%):    {len(y_train)} / {len(y_test)}")
    print(f"RFE-SVM selected {len(prep.selected_features_)} features; FSI={prep.fsi_score_:.3f}")

    # Validation split from training set for metaheuristic search
    X_tr_inner, X_val_inner, y_tr_inner, y_val_inner = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=42
    )

    # RBWK search space matching Section 3.10 & Section 4:
    # [learning_rate, hidden_units, seq_len_index] with fixed dropout=0.5 & L2 weight_decay=1e-4
    bounds = [
        (0.001, 0.006),                            # learning_rate
        (80.0, 112.0),                             # hidden_units (~180k-280k params for 2-layer BiGRU)
        (0.0, float(len(seq_candidates) - 1e-6)),  # seq_len index
    ]

    def decode_params(vec: np.ndarray) -> Dict[str, float | int]:
        seq_idx = min(len(seq_candidates) - 1, max(0, int(vec[2])))
        return {
            "learning_rate": round(float(vec[0]), 6),
            "hidden_units": int(round(vec[1] / 8) * 8),
            "seq_len": int(seq_candidates[seq_idx]),
            "dropout": FIXED_DROPOUT,
            "weight_decay": FIXED_L2_WEIGHT_DECAY,
        }

    eval_cache: Dict[Tuple[Any, ...], Tuple[float, Dict[str, float]]] = {}

    def bigru_objective(params: Dict[str, float | int]) -> Tuple[float, Dict[str, float]]:
        key = (
            round(float(params["learning_rate"]), 4),
            int(params["hidden_units"]),
            int(params["seq_len"]),
        )
        if key in eval_cache:
            return eval_cache[key]

        seq_len = int(params["seq_len"])
        X_tr_seq = reshape_for_bigru(X_tr_inner, seq_len)
        X_val_seq = reshape_for_bigru(X_val_inner, seq_len)

        set_seed(42)
        model = BiGRURBWKClassifier(
            input_dim=X_tr_seq.shape[2],
            hidden_units=int(params["hidden_units"]),
            num_classes=num_classes,
            num_layers=2,
            dropout=FIXED_DROPOUT,
        )
        model, curve = train_pytorch_model(
            model,
            X_tr_seq,
            y_tr_inner,
            X_val_seq,
            y_val_inner,
            epochs=5,
            lr=float(params["learning_rate"]),
            weight_decay=FIXED_L2_WEIGHT_DECAY,
            batch_size=128,
        )
        best_val_loss = min(c["val_loss"] for c in curve)
        best_val_acc = max(c["val_acc"] for c in curve)
        fitness = float(best_val_loss + 0.15 * (1.0 - best_val_acc))
        info = {"val_loss": float(best_val_loss), "val_acc": float(best_val_acc)}
        eval_cache[key] = (fitness, info)
        return fitness, info

    print("Running RBWK multi-population optimization (dropout=0.5, L2=1e-4)...")
    t_rbwk0 = time.perf_counter()
    optimizer = RBWKOptimizer(
        bounds=bounds,
        param_decoder=decode_params,
        pop_size=5,
        num_populations=2,
        max_iter=4,
        p_attack=0.9,
        seed=42,
    )
    rbwk_res = optimizer.optimize(bigru_objective)
    rbwk_tune_sec = time.perf_counter() - t_rbwk0
    best_hp = rbwk_res.best_params
    print(f"RBWK best hyperparameters: {best_hp} (fitness={rbwk_res.best_fitness:.4f}, time={rbwk_tune_sec:.1f}s)")

    # Final training of BiGRU/RBWK with optimal hyperparameters
    seq_len = int(best_hp["seq_len"])
    X_train_seq = reshape_for_bigru(X_train, seq_len)
    X_test_seq = reshape_for_bigru(X_test, seq_len)
    X_tr_f, X_val_f, y_tr_f, y_val_f = train_test_split(
        X_train_seq, y_train, test_size=0.15, stratify=y_train, random_state=42
    )

    set_seed(42)
    final_model = BiGRURBWKClassifier(
        input_dim=X_train_seq.shape[2],
        hidden_units=int(best_hp["hidden_units"]),
        num_classes=num_classes,
        num_layers=2,
        dropout=FIXED_DROPOUT,
    )
    final_model, train_curve = train_pytorch_model(
        final_model,
        X_tr_f,
        y_tr_f,
        X_val_f,
        y_val_f,
        epochs=40,
        lr=float(best_hp["learning_rate"]),
        weight_decay=FIXED_L2_WEIGHT_DECAY,
        batch_size=64,
    )

    y_prob_bigru = predict_probs(final_model, X_test_seq)
    bigru_metrics = compute_metrics(y_test, y_prob_bigru, class_names)
    roc_points = compute_threshold_roc_points(y_test, y_prob_bigru)
    latency_ms = measure_inference_latency(final_model, X_test_seq)
    param_count = count_trainable_params(final_model)
    adv_metrics = eval_adversarial_robustness(final_model, X_test_seq, y_test)
    print(
        f"BiGRU/RBWK Test -> Acc: {bigru_metrics['accuracy']*100:.2f}%, "
        f"Prec: {bigru_metrics['precision']*100:.2f}%, "
        f"Rec: {bigru_metrics['recall']*100:.2f}%, "
        f"F1: {bigru_metrics['f1']*100:.2f}%, "
        f"AUC: {bigru_metrics['auc_roc']:.4f}, "
        f"Latency: {latency_ms:.3f} ms, Params: {param_count:,}"
    )

    # Metaheuristic Comparisons (Step 11: BiGRU tuned with PSO, GA, GWO, WOA, HHO, MPA)
    meta_comparisons: List[Dict[str, Any]] = [
        {
            "method": "BiGRU/RBWK (Proposed)",
            "algorithm": "RBWK",
            "accuracy": bigru_metrics["accuracy"],
            "f1": bigru_metrics["f1"],
            "auc_roc": bigru_metrics["auc_roc"],
            "tuning_time_sec": round(rbwk_tune_sec, 2),
            "best_params": best_hp,
        }
    ]
    for algo in ("PSO", "GA", "GWO", "WOA", "HHO", "MPA"):
        print(f"  Running BiGRU/{algo} comparison...", flush=True)
        mres = run_metaheuristic(
            algo_name=algo,
            bounds=bounds,
            decoder=decode_params,
            objective_fn=bigru_objective,
            pop_size=3,
            max_iter=1,
            seed=42,
        )
        mhp = mres["best_params"]
        m_seq = int(mhp["seq_len"])
        Xm_tr = reshape_for_bigru(X_train, m_seq)
        Xm_te = reshape_for_bigru(X_test, m_seq)
        Xm_tf, Xm_vf, ym_tf, ym_vf = train_test_split(
            Xm_tr, y_train, test_size=0.15, stratify=y_train, random_state=42
        )
        set_seed(42)
        m_model = BiGRURBWKClassifier(
            input_dim=Xm_tr.shape[2],
            hidden_units=int(mhp["hidden_units"]),
            num_classes=num_classes,
            num_layers=2,
            dropout=FIXED_DROPOUT,
        )
        m_model, _ = train_pytorch_model(
            m_model,
            Xm_tf,
            ym_tf,
            Xm_vf,
            ym_vf,
            epochs=20,
            lr=float(mhp["learning_rate"]),
            weight_decay=FIXED_L2_WEIGHT_DECAY,
            batch_size=128,
        )
        mm = compute_metrics(y_test, predict_probs(m_model, Xm_te), class_names)
        meta_comparisons.append(
            {
                "method": f"BiGRU/{algo}",
                "algorithm": algo,
                "accuracy": mm["accuracy"],
                "f1": mm["f1"],
                "auc_roc": mm["auc_roc"],
                "tuning_time_sec": mres["tuning_time_sec"],
                "best_params": mhp,
            }
        )

    # Baseline comparisons (Random Forest, LSTM, CNN, Autoencoder, CNN-LSTM Hybrid)
    baselines: List[Dict[str, Any]] = [
        {
            "method": "BiGRU/RBWK (Proposed)",
            "accuracy": bigru_metrics["accuracy"],
            "precision": bigru_metrics["precision"],
            "recall": bigru_metrics["recall"],
            "f1": bigru_metrics["f1"],
            "auc_roc": bigru_metrics["auc_roc"],
            "params": param_count,
        }
    ]

    rf = RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_m = compute_metrics(y_test, rf.predict_proba(X_test), class_names)
    baselines.append(
        {
            "method": "Random Forest",
            "accuracy": rf_m["accuracy"],
            "precision": rf_m["precision"],
            "recall": rf_m["recall"],
            "f1": rf_m["f1"],
            "auc_roc": rf_m["auc_roc"],
            "params": None,
        }
    )

    lstm_model = LSTMClassifier(X_train_seq.shape[2], 64, num_classes)
    lstm_model, _ = train_pytorch_model(
        lstm_model, X_tr_f, y_tr_f, X_val_f, y_val_f, epochs=25, lr=0.002, batch_size=64
    )
    lstm_m = compute_metrics(y_test, predict_probs(lstm_model, X_test_seq), class_names)
    baselines.append(
        {
            "method": "LSTM",
            "accuracy": lstm_m["accuracy"],
            "precision": lstm_m["precision"],
            "recall": lstm_m["recall"],
            "f1": lstm_m["f1"],
            "auc_roc": lstm_m["auc_roc"],
            "params": count_trainable_params(lstm_model),
        }
    )

    cnn_model = CNN1DClassifier(seq_len, X_train_seq.shape[2], num_classes)
    cnn_model, _ = train_pytorch_model(
        cnn_model, X_tr_f, y_tr_f, X_val_f, y_val_f, epochs=25, lr=0.002, batch_size=64
    )
    cnn_m = compute_metrics(y_test, predict_probs(cnn_model, X_test_seq), class_names)
    baselines.append(
        {
            "method": "CNN",
            "accuracy": cnn_m["accuracy"],
            "precision": cnn_m["precision"],
            "recall": cnn_m["recall"],
            "f1": cnn_m["f1"],
            "auc_roc": cnn_m["auc_roc"],
            "params": count_trainable_params(cnn_model),
        }
    )

    flat_seq_dim = int(X_train_seq.shape[1] * X_train_seq.shape[2])
    ae_model = AutoencoderClassifier(flat_seq_dim, num_classes)
    ae_model, _ = train_pytorch_model(
        ae_model,
        X_tr_f,
        y_tr_f,
        X_val_f,
        y_val_f,
        epochs=25,
        lr=0.002,
        batch_size=64,
        is_autoencoder=True,
    )
    ae_m = compute_metrics(y_test, predict_probs(ae_model, X_test_seq), class_names)
    baselines.append(
        {
            "method": "Autoencoder",
            "accuracy": ae_m["accuracy"],
            "precision": ae_m["precision"],
            "recall": ae_m["recall"],
            "f1": ae_m["f1"],
            "auc_roc": ae_m["auc_roc"],
            "params": count_trainable_params(ae_model),
        }
    )

    cnnlstm_model = CNNLSTMHybridClassifier(seq_len, X_train_seq.shape[2], num_classes)
    cnnlstm_model, _ = train_pytorch_model(
        cnnlstm_model, X_tr_f, y_tr_f, X_val_f, y_val_f, epochs=25, lr=0.002, batch_size=64
    )
    cnnlstm_m = compute_metrics(y_test, predict_probs(cnnlstm_model, X_test_seq), class_names)
    baselines.append(
        {
            "method": "CNN-LSTM Hybrid",
            "accuracy": cnnlstm_m["accuracy"],
            "precision": cnnlstm_m["precision"],
            "recall": cnnlstm_m["recall"],
            "f1": cnnlstm_m["f1"],
            "auc_roc": cnnlstm_m["auc_roc"],
            "params": count_trainable_params(cnnlstm_model),
        }
    )

    # Statistical significance tests across 10 independent runs (Pages 22-23)
    print("Running 10-seed statistical tests (Paired t-test & Wilcoxon signed-rank)...")
    run_scores: Dict[str, List[float]] = {
        "BiGRU/RBWK": [],
        "LSTM": [],
        "CNN": [],
        "CNN-LSTM Hybrid": [],
        "Random Forest": [],
    }
    for seed in range(10):
        set_seed(seed)
        m_rb = BiGRURBWKClassifier(
            X_train_seq.shape[2], int(best_hp["hidden_units"]), num_classes, 2, FIXED_DROPOUT
        )
        m_rb, _ = train_pytorch_model(
            m_rb, X_tr_f, y_tr_f, X_val_f, y_val_f, epochs=12, lr=float(best_hp["learning_rate"]), batch_size=128
        )
        run_scores["BiGRU/RBWK"].append(
            compute_metrics(y_test, predict_probs(m_rb, X_test_seq), class_names)["accuracy"]
        )

        m_ls = LSTMClassifier(X_train_seq.shape[2], 64, num_classes)
        m_ls, _ = train_pytorch_model(m_ls, X_tr_f, y_tr_f, X_val_f, y_val_f, epochs=10, lr=0.002, batch_size=128)
        run_scores["LSTM"].append(
            compute_metrics(y_test, predict_probs(m_ls, X_test_seq), class_names)["accuracy"]
        )

        m_cn = CNN1DClassifier(seq_len, X_train_seq.shape[2], num_classes)
        m_cn, _ = train_pytorch_model(m_cn, X_tr_f, y_tr_f, X_val_f, y_val_f, epochs=10, lr=0.002, batch_size=128)
        run_scores["CNN"].append(
            compute_metrics(y_test, predict_probs(m_cn, X_test_seq), class_names)["accuracy"]
        )

        m_cl = CNNLSTMHybridClassifier(seq_len, X_train_seq.shape[2], num_classes)
        m_cl, _ = train_pytorch_model(
            m_cl, X_tr_f, y_tr_f, X_val_f, y_val_f, epochs=10, lr=0.002, batch_size=128
        )
        run_scores["CNN-LSTM Hybrid"].append(
            compute_metrics(y_test, predict_probs(m_cl, X_test_seq), class_names)["accuracy"]
        )

        m_rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1).fit(X_train, y_train)
        run_scores["Random Forest"].append(
            compute_metrics(y_test, m_rf.predict_proba(X_test), class_names)["accuracy"]
        )

    stat_tests: List[Dict[str, Any]] = []
    rb_arr = np.array(run_scores["BiGRU/RBWK"])
    for b_name in ("Random Forest", "LSTM", "CNN", "CNN-LSTM Hybrid"):
        b_arr = np.array(run_scores[b_name])
        t_stat, p_t = ttest_rel(rb_arr, b_arr)
        diff = rb_arr - b_arr
        if np.allclose(diff, 0.0):
            w_stat, p_w = 0.0, 1.0
        else:
            w_res = wilcoxon(rb_arr, b_arr)
            w_stat, p_w = float(w_res.statistic), float(w_res.pvalue)
        stat_tests.append(
            {
                "comparison": f"BiGRU/RBWK vs {b_name}",
                "rbwk_mean_acc": round(float(rb_arr.mean()), 4),
                "baseline_mean_acc": round(float(b_arr.mean()), 4),
                "t_statistic": round(float(t_stat), 4) if not np.isnan(t_stat) else 0.0,
                "t_p_value": round(float(p_t), 6) if not np.isnan(p_t) else 1.0,
                "wilcoxon_w": round(w_stat, 4),
                "wilcoxon_p_value": round(p_w, 6),
            }
        )

    # Sample bank from 15% test set for SPA interactive testing
    df_test_raw = data["df_test_raw"]
    sample_bank: List[Dict[str, Any]] = []
    rng = np.random.default_rng(42)
    for cls_idx, cls_name in enumerate(class_names):
        cls_positions = np.where(y_test == cls_idx)[0]
        pick = rng.choice(cls_positions, size=min(25, len(cls_positions)), replace=False)
        for pos in pick:
            row_dict = {}
            for col in prep.feature_names:
                val = df_test_raw.iloc[int(pos)][col]
                if pd.isna(val):
                    row_dict[col] = None
                elif isinstance(val, (np.integer, int)):
                    row_dict[col] = int(val)
                elif isinstance(val, (np.floating, float)):
                    row_dict[col] = round(float(val), 6)
                else:
                    row_dict[col] = str(val).strip()
            sample_bank.append(
                {
                    "id": f"{dataset_key}_{cls_idx}_{int(pos)}",
                    "true_class_idx": int(cls_idx),
                    "true_class": cls_name,
                    "features": row_dict,
                }
            )

    ds_art_dir = ARTIFACTS_DIR / dataset_key
    ds_art_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(prep, ds_art_dir / "preprocessor.joblib")
    torch.save(
        {
            "state_dict": final_model.state_dict(),
            "input_dim": X_train_seq.shape[2],
            "hidden_units": int(best_hp["hidden_units"]),
            "num_classes": num_classes,
            "num_layers": 2,
            "dropout": FIXED_DROPOUT,
            "seq_len": seq_len,
        },
        ds_art_dir / "bigru_rbwk.pt",
    )

    ranked_features = sorted(
        [
            {
                "name": fn,
                "importance": round(float(prep.feature_importance_[fn]), 6),
                "selected": fn in prep.selected_features_,
                "rfe_rank": int(prep.rfe_ranking_[fn]),
                "type": prep.feature_stats_[fn]["type"],
            }
            for fn in prep.feature_names
        ],
        key=lambda d: (not d["selected"], d["rfe_rank"], -d["importance"]),
    )

    summary = {
        "dataset_key": dataset_key,
        "total_samples": int(len(df)),
        "num_raw_features": len(prep.feature_names),
        "num_selected_features": len(prep.selected_features_),
        "selected_features": prep.selected_features_,
        "fsi_score": round(prep.fsi_score_, 4),
        "class_names": class_names,
        "orig_counts": data["orig_counts"],
        "orig_train_counts": data["orig_train_counts"],
        "rus_counts": data["rus_counts"],
        "test_counts": data["test_counts"],
        "best_hyperparameters": best_hp,
        "rbwk_history": rbwk_res.history,
        "train_curve": train_curve,
        "metrics": bigru_metrics,
        "roc_points": roc_points,
        "inference_latency_ms": round(latency_ms, 4),
        "trainable_params": param_count,
        "adversarial_robustness": adv_metrics,
        "baselines": baselines,
        "metaheuristic_comparisons": meta_comparisons,
        "statistical_tests": stat_tests,
        "ranked_features": ranked_features,
        "feature_stats": prep.feature_stats_,
        "feature_defaults": prep.feature_defaults_,
        "pipeline_time_sec": round(time.perf_counter() - t_start, 2),
    }

    with open(ds_art_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(ds_art_dir / "samples.json", "w", encoding="utf-8") as f:
        json.dump(sample_bank, f, indent=2)

    return summary


def main() -> None:
    set_seed(42)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. WUSTL-EHMS-2020 (Binary: Normal vs Attack)
    # Exclude SrcMac, DstMac, Packet_num (hardware MAC & packet ID) -> 40 features selected by RFE-SVM
    wustl_path = DATA_DIR / "wustl-ehms-2020_with_attacks_categories.csv"
    df_wustl = pd.read_csv(wustl_path)
    df_wustl["Sport"] = pd.to_numeric(
        df_wustl["Sport"].replace({"dircproxy": 57000, "fido": 60179, "tfido": 60177}),
        errors="coerce",
    )
    wustl_drop = {"Attack Category", "Label", "SrcMac", "DstMac", "Packet_num"}
    wustl_features = [c for c in df_wustl.columns if c not in wustl_drop]
    y_wustl = df_wustl["Label"].to_numpy(dtype=np.int64)
    wustl_summary = run_dataset_pipeline(
        dataset_key="wustl_ehms",
        df=df_wustl,
        feature_cols=wustl_features,
        y=y_wustl,
        class_names=["Normal", "Attack"],
        n_select_features=40,
        seq_candidates=[4, 5, 8, 10],
    )

    # 2. ECU-IoHT (5-Class: ARP Spoofing, DoS Attack, Nmap Port Scan, No Attack, Smurf Attack)
    ecu_cache = DATA_DIR / "ecu_ioht_cached.csv"
    if ecu_cache.exists():
        df_ecu = pd.read_csv(ecu_cache)
    else:
        df_ecu = pd.read_excel(DATA_DIR / "ECU-IoHT-Dataset.xlsx")
        df_ecu.to_csv(ecu_cache, index=False)

    ecu_features = [c for c in df_ecu.columns if c not in ("Type", "Type of attack", "No.")]
    ecu_classes = sorted(df_ecu["Type of attack"].astype(str).str.strip().unique().tolist())
    cls_to_id = {c: idx for idx, c in enumerate(ecu_classes)}
    y_ecu = df_ecu["Type of attack"].astype(str).str.strip().map(cls_to_id).to_numpy(dtype=np.int64)

    ecu_summary = run_dataset_pipeline(
        dataset_key="ecu_ioht",
        df=df_ecu,
        feature_cols=ecu_features,
        y=y_ecu,
        class_names=ecu_classes,
        n_select_features=6,
        seq_candidates=[1, 2, 3],
    )

    print("\nTraining complete! Artifacts saved to:", ARTIFACTS_DIR)
    print(
        f"WUSTL-EHMS-2020 Acc: {wustl_summary['metrics']['accuracy']*100:.2f}% | "
        f"ECU-IoHT Acc: {ecu_summary['metrics']['accuracy']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
