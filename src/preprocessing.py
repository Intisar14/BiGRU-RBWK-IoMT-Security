"""Preprocessing and RFE-SVM feature selection pipeline strictly following the
Proposed Methodology PDF (Section 3 & Figure 1 / Paper Fig. 4):
1. Load Dataset
2. Encoding (Label Encoding for categorical columns)
3. Missing values (Median Imputation, Eq. 1)
4. Class imbalance (Random Under-Sampling - RUS, Eq. 2)
5. Outlier treatment (Z-score normalization & capping at threshold theta = 3)
6. Dataset splitting (85:15 stratified train/test split)
7. Feature selection (RFE-SVM with I_j = |w_j|) + reshaping for BiGRU
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC


class SafeLabelEncoder:
    """Label encoder that strips strings and maps unseen values to an unknown ID."""

    def __init__(self) -> None:
        self.classes_: List[str] = []
        self.mapping_: Dict[str, int] = {}
        self.unknown_id_: int = 0

    def fit(self, values: pd.Series) -> "SafeLabelEncoder":
        cleaned = values.fillna("__MISSING__").astype(str).str.strip()
        unique_vals = sorted(cleaned.unique().tolist())
        self.classes_ = unique_vals
        self.mapping_ = {val: idx for idx, val in enumerate(unique_vals)}
        self.unknown_id_ = len(unique_vals)
        return self

    def transform(self, values: pd.Series) -> np.ndarray:
        cleaned = values.fillna("__MISSING__").astype(str).str.strip()
        return np.array(
            [self.mapping_.get(v, self.unknown_id_) for v in cleaned],
            dtype=np.float64,
        )

    def fit_transform(self, values: pd.Series) -> np.ndarray:
        self.fit(values)
        return self.transform(values)


@dataclass
class IoMTPreprocessor:
    """Full stateful preprocessing & RFE-SVM pipeline matching Figure 1 / Figure 4 order."""

    dataset_name: str
    target_names: List[str]
    n_select_features: int
    z_threshold: float = 3.0
    random_state: int = 42

    feature_names: List[str] = field(default_factory=list)
    categorical_cols: List[str] = field(default_factory=list)
    numeric_cols: List[str] = field(default_factory=list)
    label_encoders: Dict[str, SafeLabelEncoder] = field(default_factory=dict)
    imputer: Optional[SimpleImputer] = None
    means_: Optional[np.ndarray] = None
    stds_: Optional[np.ndarray] = None
    selected_indices_: Optional[np.ndarray] = None
    selected_features_: List[str] = field(default_factory=list)
    feature_importance_: Dict[str, float] = field(default_factory=dict)
    rfe_ranking_: Dict[str, int] = field(default_factory=dict)
    fsi_score_: float = 0.0
    class_names_: List[str] = field(default_factory=list)
    feature_defaults_: Dict[str, Any] = field(default_factory=dict)
    feature_stats_: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def _encode_raw_df(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        work = df[self.feature_names].copy()
        if "Sport" in work.columns and "Sport" in self.numeric_cols:
            work["Sport"] = work["Sport"].replace({"dircproxy": 57000, "fido": 60179, "tfido": 60177})
        for col in self.categorical_cols:
            if fit:
                enc = SafeLabelEncoder().fit(work[col])
                self.label_encoders[col] = enc
            else:
                enc = self.label_encoders[col]
            work[col] = enc.transform(work[col])

        for col in self.numeric_cols:
            work[col] = pd.to_numeric(work[col], errors="coerce")

        return work.to_numpy(dtype=np.float64)

    def _cap_and_normalize(self, X: np.ndarray) -> Tuple[np.ndarray, List[List[str]]]:
        assert self.means_ is not None and self.stds_ is not None
        lower = self.means_ - self.z_threshold * self.stds_
        upper = self.means_ + self.z_threshold * self.stds_

        capped_flags: List[List[str]] = []
        X_capped = X.copy()
        for i in range(X_capped.shape[0]):
            row_flags: List[str] = []
            for j in range(X_capped.shape[1]):
                if X_capped[i, j] > upper[j]:
                    X_capped[i, j] = upper[j]
                    row_flags.append(self.feature_names[j])
                elif X_capped[i, j] < lower[j]:
                    X_capped[i, j] = lower[j]
                    row_flags.append(self.feature_names[j])
            capped_flags.append(row_flags)

        Z = (X_capped - self.means_) / self.stds_
        return Z, capped_flags

    def fit_prepare(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        y: np.ndarray,
        class_names: List[str],
        rus_strategy: str | Dict[int, int] = "auto",
    ) -> Dict[str, Any]:
        """Run preprocessing in the exact Proposed Methodology PDF (Fig. 1 / Fig. 4) order:
        Encoding -> Median Imputation -> RUS -> Z-Score (theta=3) -> 85:15 Stratified Split -> RFE-SVM.
        """
        self.feature_names = list(feature_cols)
        self.class_names_ = list(class_names)

        self.categorical_cols = []
        self.numeric_cols = []
        for col in self.feature_names:
            if pd.api.types.is_numeric_dtype(df[col]):
                self.numeric_cols.append(col)
            else:
                self.categorical_cols.append(col)

        for col in self.feature_names:
            if col in self.categorical_cols:
                cleaned = df[col].fillna("").astype(str).str.strip()
                top_vals = cleaned.value_counts().head(25).index.tolist()
                self.feature_defaults_[col] = top_vals[0] if top_vals else ""
                self.feature_stats_[col] = {
                    "type": "categorical",
                    "nunique": int(cleaned.nunique()),
                    "options": top_vals,
                }
            else:
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                med = float(vals.median()) if len(vals) else 0.0
                self.feature_defaults_[col] = round(med, 4)
                self.feature_stats_[col] = {
                    "type": "numeric",
                    "min": float(vals.min()) if len(vals) else 0.0,
                    "max": float(vals.max()) if len(vals) else 0.0,
                    "median": med,
                    "mean": float(vals.mean()) if len(vals) else 0.0,
                }

        orig_counts = {
            self.class_names_[int(c)]: int(cnt)
            for c, cnt in zip(*np.unique(y, return_counts=True))
        }

        # Step 2: Encoding categorical features (Label Encoding)
        X_enc = self._encode_raw_df(df, fit=True)

        # Step 3: Missing value treatment (Median Imputation, Eq. 1)
        self.imputer = SimpleImputer(strategy="median")
        X_imp = self.imputer.fit_transform(X_enc)

        # Step 4: Class imbalance treatment (Random Under-Sampling - RUS, Eq. 2)
        rus = RandomUnderSampler(sampling_strategy=rus_strategy, random_state=self.random_state)
        X_rus, y_rus = rus.fit_resample(X_imp, y)
        res_indices = rus.sample_indices_
        df_rus_raw = df.iloc[res_indices].reset_index(drop=True)

        # Step 5: Outlier treatment & Z-Score normalization (theta = 3, Eqs. 3-4)
        self.means_ = np.mean(X_rus, axis=0)
        stds = np.std(X_rus, axis=0)
        self.stds_ = np.where(stds < 1e-8, 1.0, stds)
        X_z, _ = self._cap_and_normalize(X_rus)

        # Step 6: Dataset splitting (Stratified 85:15 train/test split)
        all_idx = np.arange(len(X_z))
        idx_train, idx_test, y_train, y_test = train_test_split(
            all_idx,
            y_rus,
            test_size=0.15,
            stratify=y_rus,
            random_state=self.random_state,
        )
        X_train_z = X_z[idx_train]
        X_test_z = X_z[idx_test]
        df_test_raw = df_rus_raw.iloc[idx_test].reset_index(drop=True)

        # Step 7: Feature selection via RFE-SVM (Algorithm 1)
        k = min(self.n_select_features, len(self.feature_names))
        base_svm = LinearSVC(dual="auto", max_iter=5000, random_state=self.random_state)
        rfe = RFE(estimator=base_svm, n_features_to_select=k, step=1)
        rfe.fit(X_train_z, y_train)

        self.selected_indices_ = np.where(rfe.support_)[0]
        self.selected_features_ = [self.feature_names[i] for i in self.selected_indices_]
        self.rfe_ranking_ = {
            self.feature_names[i]: int(rfe.ranking_[i]) for i in range(len(self.feature_names))
        }

        full_svm = LinearSVC(dual="auto", max_iter=5000, random_state=self.random_state)
        full_svm.fit(X_train_z, y_train)
        coef = np.abs(full_svm.coef_)
        imp_scores = np.mean(coef, axis=0) if coef.ndim == 2 else coef
        self.feature_importance_ = {
            self.feature_names[i]: float(imp_scores[i]) for i in range(len(self.feature_names))
        }

        self.fsi_score_ = self._compute_fsi_jaccard(X_train_z, y_train, k=k, n_runs=10)

        X_train_sel = X_train_z[:, self.selected_indices_]
        X_test_sel = X_test_z[:, self.selected_indices_]

        return {
            "X_train": X_train_sel.astype(np.float32),
            "y_train": y_train.astype(np.int64),
            "X_test": X_test_sel.astype(np.float32),
            "y_test": y_test.astype(np.int64),
            "df_test_raw": df_test_raw,
            "orig_counts": orig_counts,
            "rus_counts": {
                self.class_names_[int(c)]: int(cnt)
                for c, cnt in zip(*np.unique(y_rus, return_counts=True))
            },
            "orig_train_counts": {
                self.class_names_[int(c)]: int(cnt)
                for c, cnt in zip(*np.unique(y_train, return_counts=True))
            },
            "test_counts": {
                self.class_names_[int(c)]: int(cnt)
                for c, cnt in zip(*np.unique(y_test, return_counts=True))
            },
        }

    def _compute_fsi_jaccard(
        self, X: np.ndarray, y: np.ndarray, k: int, n_runs: int = 10
    ) -> float:
        """Compute Feature Stability Index (mean pairwise Jaccard similarity over 10 subsamples)."""
        if k >= X.shape[1]:
            return 1.0
        rng = np.random.default_rng(self.random_state)
        subsets: List[set[int]] = []
        n = len(X)
        sub_n = max(int(0.85 * n), min(n, 50))
        for seed in range(n_runs):
            idx = rng.choice(n, size=sub_n, replace=False)
            est = LinearSVC(dual="auto", max_iter=3000, random_state=seed)
            rfe = RFE(estimator=est, n_features_to_select=k, step=1)
            rfe.fit(X[idx], y[idx])
            subsets.append(set(np.where(rfe.support_)[0].tolist()))

        sims: List[float] = []
        for i in range(len(subsets)):
            for j in range(i + 1, len(subsets)):
                inter = len(subsets[i] & subsets[j])
                union = len(subsets[i] | subsets[j])
                sims.append(inter / union if union else 1.0)
        return float(np.mean(sims)) if sims else 1.0

    def transform_records(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Preprocess raw dictionary records for live single/batch inference."""
        assert self.imputer is not None and self.selected_indices_ is not None
        df = pd.DataFrame(records)
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = np.nan

        X_enc = self._encode_raw_df(df, fit=False)
        X_imp = self.imputer.transform(X_enc)
        X_z, outlier_flags = self._cap_and_normalize(X_imp)
        X_sel = X_z[:, self.selected_indices_].astype(np.float32)

        return {
            "X_selected": X_sel,
            "X_z_all": X_z,
            "outlier_flags": outlier_flags,
        }


def reshape_for_bigru(X: np.ndarray, seq_len: int) -> np.ndarray:
    """Reshape 2D selected features (N, K) into 3D sequence (N, seq_len, step_dim)."""
    n, k = X.shape
    seq_len = max(1, min(int(seq_len), k))
    step_dim = int(np.ceil(k / seq_len))
    total_dim = seq_len * step_dim
    if total_dim > k:
        pad = np.zeros((n, total_dim - k), dtype=X.dtype)
        X_pad = np.concatenate([X, pad], axis=1)
    else:
        X_pad = X
    return X_pad.reshape(n, seq_len, step_dim)
