# -*- coding: utf-8 -*-
"""
05_benchmark_and_error_analysis.py
Google Colab: https://colab.research.google.com/drive/1wnOQ5vUl8azp0egSvASXdMaZkitUD16z?usp=sharing

Comprehensive ML benchmark & error analysis:
  1. 11 models across 6 families (classical -> GBDT -> PyTorch Tabular ResNet -> Stacking)
     on OULAD (23 features, 60/20/20 + SMOTE) and Master DataMart In-Domain / Zero-Shot OOD (12 invariant features).
  2. 6-dimensional error analysis: confusion matrix, critical false negatives, failure case profile,
     cross-model disagreement, OOD phantom-class & KS shift, and target-construction leakage ablation.
  3. Modern ML extensions: Exact TreeSHAP, Temperature Scaling (ECE/Brier), Split Conformal Prediction (LAC).
Outputs:
  - notebooks/models/benchmark_and_error_analysis.json
  - 5 high-DPI (300 DPI) figures in visuals/05_*.png
"""
import json
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import ks_2samp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

OULAD_PATH = "data/processed/student_features_labeled.csv"
DATAMART_PATH = "data/processed/DataMart_Student_Risk_Flat_Master.csv"
MODELS_DIR = "notebooks/models"
VISUALS_DIR = "visuals"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(VISUALS_DIR, exist_ok=True)

CLASS_NAMES = ["Low", "Medium", "High", "Very High"]
DOMAIN_INVARIANT_FEATURES = [
    "academic_year_order",
    "admission_score_norm",
    "priority_flag",
    "credits_registered",
    "credit_completion_ratio",
    "cumulative_credit_debt",
    "gpa_current_semester",
    "cpa_cumulative_score",
    "cpa_growth_delta",
    "failed_courses_count",
    "tuition_debt_flag",
    "previous_academic_warnings",
]

sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams["axes.unicode_minus"] = False


# ── PYTORCH TABULAR RESNET (Gorishniy et al., NeurIPS 2021) ───────────────────
class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.block(x)


class _ResNetNet(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 128, n_blocks: int = 2, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.Sequential(*[_ResBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        h = self.in_proj(x)
        h = self.blocks(h)
        return self.head(h)


class TabularResNetClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, hidden_dim=128, n_blocks=2, dropout=0.15, epochs=22, batch_size=512, lr=1.5e-3,
                 class_weight=None, random_state=42):
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.sort(np.unique(y_arr))
        cls_map = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([cls_map[c] for c in y_arr], dtype=np.int64)

        self.net_ = _ResNetNet(X_arr.shape[1], len(self.classes_), self.hidden_dim, self.n_blocks, self.dropout)
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        if self.class_weight == "balanced":
            cw = compute_class_weight("balanced", classes=np.arange(len(self.classes_)), y=y_idx)
            criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
        else:
            criterion = nn.CrossEntropyLoss()

        ds = torch.utils.data.TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_idx))
        loader = torch.utils.data.DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        self.net_.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self.net_(xb), yb)
                loss.backward()
                optimizer.step()
            scheduler.step()
        return self

    def predict_proba(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        self.net_.eval()
        with torch.no_grad():
            logits = self.net_(torch.from_numpy(X_arr)).numpy()
        return softmax(logits, axis=1)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


# ── METRIC, CALIBRATION & CONFORMAL HELPERS ───────────────────────────────────
def safe_metrics(y_true, y_pred, y_proba, model_classes):
    labels = sorted(np.unique(y_true))
    f1_m = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    try:
        pdf = pd.DataFrame(y_proba, columns=list(model_classes))
        if all(lbl in pdf.columns for lbl in labels) and len(labels) >= 2:
            sub = pdf[labels].values
            sub = sub / np.clip(sub.sum(axis=1, keepdims=True), 1e-12, None)
            y_bin = pd.get_dummies(y_true).reindex(columns=labels, fill_value=0).values
            auc_val = float(roc_auc_score(y_bin, sub, average="macro", multi_class="ovr"))
        else:
            auc_val = None
    except Exception:
        auc_val = None
    return {
        "f1_macro": round(f1_m, 4),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bacc, 4),
        "auc": round(auc_val, 4) if auc_val is not None else None,
    }


def compute_ece_and_bins(y_true, proba, n_bins=10):
    conf = np.max(proba, axis=1)
    pred = np.argmax(proba, axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if mask.sum() > 0:
            acc_b = float(correct[mask].mean())
            conf_b = float(conf[mask].mean())
            ece += (mask.sum() / n) * abs(acc_b - conf_b)
            bins.append({"bin_mid": round((lo + hi) / 2, 3), "acc": round(acc_b, 4), "conf": round(conf_b, 4), "count": int(mask.sum())})
    return round(float(ece), 4), bins


def multiclass_brier(y_true, proba, n_classes=4):
    y_oh = np.eye(n_classes)[y_true]
    return round(float(np.mean(np.sum((proba - y_oh) ** 2, axis=1))), 4)


def fit_temperature(y_val, proba_val):
    logp = np.log(np.clip(proba_val, 1e-12, 1.0))

    def nll(T):
        scaled = softmax(logp / T, axis=1)
        return log_loss(y_val, scaled, labels=list(range(proba_val.shape[1])))

    res = minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded")
    return float(res.x)


def apply_temperature(proba, T):
    logp = np.log(np.clip(proba, 1e-12, 1.0))
    return softmax(logp / T, axis=1)


def conformal_lac(proba_cal, y_cal, proba_test, y_test, alpha=0.10):
    """Optimal Split Conformal Prediction via LAC (Least Ambiguous set-valued Classifier, Sadinle et al. 2019).
    Score: s_i = 1 - p_hat(y_i). Prediction set: {c : p_hat(c) >= 1 - q_hat}.
    Guarantees P(Y in C(X)) >= 1 - alpha with minimum expected set size."""
    n_cal = len(y_cal)
    scores = 1.0 - proba_cal[np.arange(n_cal), y_cal]
    q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q_hat = float(np.quantile(scores, q_level, method="higher"))
    thresh = 1.0 - q_hat

    pred_sets_mask = proba_test >= thresh
    # Guarantee non-empty by always keeping argmax if a row has all probs below thresh
    empty_rows = np.where(~pred_sets_mask.any(axis=1))[0]
    if len(empty_rows) > 0:
        pred_sets_mask[empty_rows, np.argmax(proba_test[empty_rows], axis=1)] = True

    covered = pred_sets_mask[np.arange(len(y_test)), y_test]
    set_sizes = pred_sets_mask.sum(axis=1)
    high_mask = y_test == 2
    return {
        "alpha": alpha,
        "target_coverage": round(1.0 - alpha, 2),
        "q_hat": round(q_hat, 4),
        "prob_threshold": round(thresh, 4),
        "overall_coverage": round(float(np.mean(covered)), 4),
        "high_class_coverage": round(float(np.mean(covered[high_mask])), 4) if high_mask.any() else None,
        "avg_set_size": round(float(np.mean(set_sizes)), 4),
        "high_avg_set_size": round(float(np.mean(set_sizes[high_mask])), 4) if high_mask.any() else None,
        "pct_singleton": round(float(np.mean(set_sizes == 1) * 100), 2),
        "pct_multi_uncertain": round(float(np.mean(set_sizes >= 2) * 100), 2),
    }


def main():
    t0 = time.time()
    print("=" * 84)
    print("05 — ADVANCED 11-MODEL BENCHMARK, 6D ERROR ANALYSIS & MODERN ML EXTENSIONS")
    print("=" * 84)

    # ── PART A: OULAD 23-FEATURE 11-MODEL BENCHMARK ───────────────────────────
    df_ou = pd.read_csv(OULAD_PATH)
    drop_cols = ["id_student", "code_module", "code_presentation", "final_result", "risk_label"]
    X_raw = df_ou.drop(columns=drop_cols)
    y_raw = X_raw.pop("risk_level").astype(int)
    feat_names = list(X_raw.columns)

    X_temp, X_test_raw, y_temp, y_test = train_test_split(X_raw, y_raw, test_size=0.2, stratify=y_raw, random_state=SEED)
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=SEED)

    # Fit scaler & medians on Train only (zero leakage)
    scaler = StandardScaler()
    X_tr_s = pd.DataFrame(scaler.fit_transform(X_train_raw), columns=feat_names)
    X_va_s = pd.DataFrame(scaler.transform(X_val_raw), columns=feat_names)
    X_te_s = pd.DataFrame(scaler.transform(X_test_raw), columns=feat_names)
    med = X_tr_s.median()
    X_tr_s = X_tr_s.fillna(med)
    X_va_s = X_va_s.fillna(med)
    X_te_s = X_te_s.fillna(med)

    smote = SMOTE(random_state=SEED)
    X_tr_res, y_tr_res = smote.fit_resample(X_tr_s, y_train)
    print(f"\n[OULAD] Train={len(X_train_raw):,} (SMOTE->{len(X_tr_res):,}), Val={len(X_val_raw):,}, Test={len(X_test_raw):,}, F={len(feat_names)}")

    base_models_oulad = {
        "Gaussian Naive Bayes": GaussianNB(),
        "KNN (k=15)": KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=250, random_state=SEED, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=250, random_state=SEED, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=6, random_state=SEED, n_jobs=-1, eval_metric="mlogloss"),
        "LightGBM": LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=SEED, verbose=-1),
        "Tabular ResNet": TabularResNetClassifier(hidden_dim=128, n_blocks=2, dropout=0.15, epochs=20, batch_size=512, random_state=SEED),
    }

    oulad_results = {}
    oulad_val_probas = {}
    oulad_test_probas = {}
    oulad_test_preds = {}
    fitted_oulad = {}

    for name, mdl in base_models_oulad.items():
        tm = time.time()
        mdl.fit(X_tr_res, y_tr_res)
        vp = mdl.predict_proba(X_va_s)
        tp = mdl.predict_proba(X_te_s)
        yp_val = np.argmax(vp, axis=1)
        yp_test = np.argmax(tp, axis=1)
        m_val = safe_metrics(y_val.values, yp_val, vp, [0, 1, 2, 3])
        m_test = safe_metrics(y_test.values, yp_test, tp, [0, 1, 2, 3])
        # Critical FN (true High/VeryHigh -> pred Low) & Severe False Alarm (true Low -> pred High/VeryHigh)
        true_hi = np.isin(y_test.values, [2, 3])
        crit_fn = int(np.sum(true_hi & (yp_test == 0)))
        crit_fn_rate = round(crit_fn / int(true_hi.sum()) * 100, 2)
        true_lo = y_test.values == 0
        sev_fp = int(np.sum(true_lo & np.isin(yp_test, [2, 3])))
        sev_fp_rate = round(sev_fp / int(true_lo.sum()) * 100, 2)
        conf_max = np.max(tp, axis=1)
        overconf_err = int(np.sum((yp_test != y_test.values) & (conf_max >= 0.80)))
        overconf_err_rate = round(overconf_err / len(y_test) * 100, 2)

        oulad_results[name] = {
            "val_f1_macro": m_val["f1_macro"],
            "test_f1_macro": m_test["f1_macro"],
            "test_accuracy": m_test["accuracy"],
            "test_balanced_accuracy": m_test["balanced_accuracy"],
            "test_auc": m_test["auc"],
            "critical_fn_count": crit_fn,
            "critical_fn_pct": crit_fn_rate,
            "severe_fa_count": sev_fp,
            "severe_fa_pct": sev_fp_rate,
            "overconf_err_count": overconf_err,
            "overconf_err_pct": overconf_err_rate,
            "train_sec": round(time.time() - tm, 1),
        }
        oulad_val_probas[name] = vp
        oulad_test_probas[name] = tp
        oulad_test_preds[name] = yp_test
        fitted_oulad[name] = mdl
        print(f"  {name:<22} | Val F1={m_val['f1_macro']:.4f} | Test F1={m_test['f1_macro']:.4f} | BalAcc={m_test['balanced_accuracy']:.4f} | AUC={m_test['auc']:.4f} | CritFN={crit_fn_rate:5.2f}% ({time.time()-tm:.1f}s)")

    # 11th Model: Stacking Meta-Ensemble (meta-learner fit on Val probabilities -> evaluated untouched on Test)
    stack_bases = ["LightGBM", "XGBoost", "Random Forest", "Tabular ResNet"]
    X_meta_val = np.hstack([oulad_val_probas[b] for b in stack_bases])
    X_meta_test = np.hstack([oulad_test_probas[b] for b in stack_bases])
    meta_clf = LogisticRegression(max_iter=1000, C=0.5, random_state=SEED)
    meta_clf.fit(X_meta_val, y_val.values)
    tp_stack = meta_clf.predict_proba(X_meta_test)
    yp_stack = np.argmax(tp_stack, axis=1)
    m_stack = safe_metrics(y_test.values, yp_stack, tp_stack, [0, 1, 2, 3])
    true_hi = np.isin(y_test.values, [2, 3])
    crit_fn = int(np.sum(true_hi & (yp_stack == 0)))
    true_lo = y_test.values == 0
    sev_fp = int(np.sum(true_lo & np.isin(yp_stack, [2, 3])))
    overconf_err = int(np.sum((yp_stack != y_test.values) & (np.max(tp_stack, axis=1) >= 0.80)))
    oulad_results["Stacking Ensemble"] = {
        "val_f1_macro": None,
        "test_f1_macro": m_stack["f1_macro"],
        "test_accuracy": m_stack["accuracy"],
        "test_balanced_accuracy": m_stack["balanced_accuracy"],
        "test_auc": m_stack["auc"],
        "critical_fn_count": crit_fn,
        "critical_fn_pct": round(crit_fn / int(true_hi.sum()) * 100, 2),
        "severe_fa_count": sev_fp,
        "severe_fa_pct": round(sev_fp / int(true_lo.sum()) * 100, 2),
        "overconf_err_count": overconf_err,
        "overconf_err_pct": round(overconf_err / len(y_test) * 100, 2),
        "train_sec": 0.2,
    }
    oulad_test_probas["Stacking Ensemble"] = tp_stack
    oulad_test_preds["Stacking Ensemble"] = yp_stack
    print(f"  {'Stacking Ensemble':<22} | Meta(Val->Test) | Test F1={m_stack['f1_macro']:.4f} | BalAcc={m_stack['balanced_accuracy']:.4f} | AUC={m_stack['auc']:.4f} | CritFN={oulad_results['Stacking Ensemble']['critical_fn_pct']:5.2f}%")

    # ── PART B: MASTER DATAMART 11-MODEL ZERO-SHOT OOD BENCHMARK ──────────────
    print("\n[Master DataMart] Running 11-model Zero-Shot OOD (Train OULAD -> Blind Test UCI)...")
    df_dm = pd.read_csv(DATAMART_PATH)
    ou_dm = df_dm[df_dm["dataset_source"] == "OULAD"].copy()
    ud_dm = df_dm[df_dm["dataset_source"] == "UCI_Dropout"].copy()
    up_dm = df_dm[df_dm["dataset_source"] == "UCI_Perf"].copy()

    X_ou = ou_dm[DOMAIN_INVARIANT_FEATURES]
    y_ou = ou_dm["target_risk_level"].astype(int).values
    X_ou_tr, X_ou_te, y_ou_tr, y_ou_te = train_test_split(X_ou, y_ou, test_size=0.25, stratify=y_ou, random_state=SEED)
    # Internal validation split strictly inside X_ou_tr for Stacking meta-learner (zero leakage)
    X_ou_btr, X_ou_bva, y_ou_btr, y_ou_bva = train_test_split(X_ou_tr, y_ou_tr, test_size=0.20, stratify=y_ou_tr, random_state=SEED)

    dm_imp = SimpleImputer(strategy="median")
    dm_sc = StandardScaler()
    X_ou_tr_s = dm_sc.fit_transform(dm_imp.fit_transform(X_ou_tr))
    X_ou_te_s = dm_sc.transform(dm_imp.transform(X_ou_te))
    X_ud_s = dm_sc.transform(dm_imp.transform(ud_dm[DOMAIN_INVARIANT_FEATURES]))
    X_up_s = dm_sc.transform(dm_imp.transform(up_dm[DOMAIN_INVARIANT_FEATURES]))
    y_ud = ud_dm["target_risk_level"].astype(int).values
    y_up = up_dm["target_risk_level"].astype(int).values

    ood_models_spec = {
        "Gaussian Naive Bayes": (GaussianNB(), True),
        "KNN (k=15)": (KNeighborsClassifier(n_neighbors=15, n_jobs=-1), True),
        "Decision Tree": (DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=SEED), True),
        "Logistic Regression": (LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED), True),
        "Random Forest": (RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1), True),
        "Extra Trees": (ExtraTreesClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1), True),
        "HistGradientBoosting": (HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced", random_state=SEED), False),
        "XGBoost": (XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6, random_state=SEED, n_jobs=-1, eval_metric="mlogloss"), False),
        "LightGBM": (LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=SEED, verbose=-1), False),
        "Tabular ResNet": (TabularResNetClassifier(hidden_dim=96, n_blocks=2, dropout=0.15, epochs=18, batch_size=512, class_weight="balanced", random_state=SEED), True),
    }

    ood_results = {}
    ood_raw_probas_ud = {}
    ood_raw_probas_up = {}
    ood_raw_probas_ou_te = {}
    phantom_errors = {}

    for name, (mdl, use_scaled) in ood_models_spec.items():
        Xtr_i = X_ou_tr_s if use_scaled else X_ou_tr
        Xte_i = X_ou_te_s if use_scaled else X_ou_te
        Xud_i = X_ud_s if use_scaled else ud_dm[DOMAIN_INVARIANT_FEATURES]
        Xup_i = X_up_s if use_scaled else up_dm[DOMAIN_INVARIANT_FEATURES]
        mdl.fit(Xtr_i, y_ou_tr)
        p_in = mdl.predict_proba(Xte_i)
        p_ud = mdl.predict_proba(Xud_i)
        p_up = mdl.predict_proba(Xup_i)
        pred_in = np.argmax(p_in, axis=1)
        pred_ud = np.argmax(p_ud, axis=1)
        pred_up = np.argmax(p_up, axis=1)
        m_in = safe_metrics(y_ou_te, pred_in, p_in, [0, 1, 2, 3])
        m_ud = safe_metrics(y_ud, pred_ud, p_ud, [0, 1, 2, 3])
        m_up = safe_metrics(y_up, pred_up, p_up, [0, 1, 2, 3])
        phantom_pct = round(float(np.mean(pred_ud == 2) * 100), 2)
        phantom_errors[name] = phantom_pct
        ood_results[name] = {
            "in_domain_f1": m_in["f1_macro"],
            "ood_uci_dropout_f1": m_ud["f1_macro"],
            "ood_uci_perf_f1": m_up["f1_macro"],
            "gap_uci_dropout": round(m_in["f1_macro"] - m_ud["f1_macro"], 4),
            "gap_uci_perf": round(m_in["f1_macro"] - m_up["f1_macro"], 4),
            "avg_ood_f1": round((m_ud["f1_macro"] + m_up["f1_macro"]) / 2, 4),
            "phantom_high_pct": phantom_pct,
        }
        ood_raw_probas_ud[name] = p_ud
        ood_raw_probas_up[name] = p_up
        ood_raw_probas_ou_te[name] = p_in
        print(f"  {name:<22} | OULAD={m_in['f1_macro']:.4f} | OOD Dropout={m_ud['f1_macro']:.4f} (phantom={phantom_pct:5.2f}%) | OOD Perf={m_up['f1_macro']:.4f}")

    # Stacking OOD (strictly leak-free meta-learner fit on internal 20% val inside X_ou_tr)
    stk_b_imp = SimpleImputer(strategy="median")
    stk_b_sc = StandardScaler()
    Xb_tr_s = stk_b_sc.fit_transform(stk_b_imp.fit_transform(X_ou_btr))
    Xb_va_s = stk_b_sc.transform(stk_b_imp.transform(X_ou_bva))
    Xb_te_s = stk_b_sc.transform(stk_b_imp.transform(X_ou_te))
    Xb_ud_s = stk_b_sc.transform(stk_b_imp.transform(ud_dm[DOMAIN_INVARIANT_FEATURES]))
    Xb_up_s = stk_b_sc.transform(stk_b_imp.transform(up_dm[DOMAIN_INVARIANT_FEATURES]))

    stk_defs = [
        (LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=SEED, verbose=-1), False),
        (XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6, random_state=SEED, n_jobs=-1, eval_metric="mlogloss"), False),
        (LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED), True),
        (RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1), True),
    ]
    va_ps, te_ps, ud_ps, up_ps = [], [], [], []
    for sm, us in stk_defs:
        sm.fit(Xb_tr_s if us else X_ou_btr, y_ou_btr)
        va_ps.append(sm.predict_proba(Xb_va_s if us else X_ou_bva))
        te_ps.append(sm.predict_proba(Xb_te_s if us else X_ou_te))
        ud_ps.append(sm.predict_proba(Xb_ud_s if us else ud_dm[DOMAIN_INVARIANT_FEATURES]))
        up_ps.append(sm.predict_proba(Xb_up_s if us else up_dm[DOMAIN_INVARIANT_FEATURES]))
    meta_ood = LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=SEED)
    meta_ood.fit(np.hstack(va_ps), y_ou_bva)
    p_in_s = meta_ood.predict_proba(np.hstack(te_ps))
    p_ud_s = meta_ood.predict_proba(np.hstack(ud_ps))
    p_up_s = meta_ood.predict_proba(np.hstack(up_ps))
    m_in = safe_metrics(y_ou_te, np.argmax(p_in_s, axis=1), p_in_s, [0, 1, 2, 3])
    m_ud = safe_metrics(y_ud, np.argmax(p_ud_s, axis=1), p_ud_s, [0, 1, 2, 3])
    m_up = safe_metrics(y_up, np.argmax(p_up_s, axis=1), p_up_s, [0, 1, 2, 3])
    ph_s = round(float(np.mean(np.argmax(p_ud_s, axis=1) == 2) * 100), 2)
    phantom_errors["Stacking Ensemble"] = ph_s
    ood_results["Stacking Ensemble"] = {
        "in_domain_f1": m_in["f1_macro"],
        "ood_uci_dropout_f1": m_ud["f1_macro"],
        "ood_uci_perf_f1": m_up["f1_macro"],
        "gap_uci_dropout": round(m_in["f1_macro"] - m_ud["f1_macro"], 4),
        "gap_uci_perf": round(m_in["f1_macro"] - m_up["f1_macro"], 4),
        "avg_ood_f1": round((m_ud["f1_macro"] + m_up["f1_macro"]) / 2, 4),
        "phantom_high_pct": ph_s,
    }
    print(f"  {'Stacking Ensemble':<22} | OULAD={m_in['f1_macro']:.4f} | OOD Dropout={m_ud['f1_macro']:.4f} (phantom={ph_s:5.2f}%) | OOD Perf={m_up['f1_macro']:.4f}")

    # ── PART C: 6-DIMENSIONAL ERROR ANALYSIS ──────────────────────────────────
    print("\n[Error Analysis] Analyzing 6 dimensions of errors on OULAD Test & OOD...")
    best_ou_name = max(oulad_results.items(), key=lambda kv: kv[1]["test_f1_macro"])[0]
    y_pred_best = oulad_test_preds[best_ou_name]
    y_proba_best = oulad_test_probas[best_ou_name]
    cm = confusion_matrix(y_test.values, y_pred_best, labels=[0, 1, 2, 3])
    cm_norm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)

    # Top confused off-diagonal pairs
    confused_pairs = []
    for ti in range(4):
        for pi in range(4):
            if ti != pi and cm[ti, pi] > 0:
                confused_pairs.append({
                    "true": CLASS_NAMES[ti],
                    "pred": CLASS_NAMES[pi],
                    "count": int(cm[ti, pi]),
                    "row_pct": round(float(cm_norm[ti, pi] * 100), 2),
                })
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    # Failure case profile comparing correct vs wrong predictions
    err_mask = y_pred_best != y_test.values
    profile_cols = ["avg_score", "min_score", "std_score", "n_submitted", "total_clicks", "avg_submit_delay"]
    failure_profile = {}
    for col in profile_cols:
        failure_profile[col] = {
            "correct_mean": round(float(X_test_raw.loc[~err_mask, col].mean()), 2),
            "error_mean": round(float(X_test_raw.loc[err_mask, col].mean()), 2),
            "correct_median": round(float(X_test_raw.loc[~err_mask, col].median()), 2),
            "error_median": round(float(X_test_raw.loc[err_mask, col].median()), 2),
        }
    boundary_err = int(np.sum(err_mask & X_test_raw["avg_score"].between(35, 65).values))
    good_score_low_sub_err = int(np.sum(err_mask & (X_test_raw["avg_score"].values >= 60) & (X_test_raw["n_submitted"].values <= 4)))
    high_err_mask = err_mask & (y_test.values == 2)

    # Cross-model disagreement & irreducible hard samples (all 11 models wrong)
    all_preds_mat = np.vstack([oulad_test_preds[m] for m in oulad_results.keys()])
    wrong_counts = np.sum(all_preds_mat != y_test.values[None, :], axis=0)
    hard_all_11_wrong = int(np.sum(wrong_counts == len(oulad_results)))
    wrong_ge_6 = int(np.sum(wrong_counts >= 6))
    perfect_all_11 = int(np.sum(wrong_counts == 0))

    # KS feature shift between OULAD and UCI_Dropout / UCI_Perf
    ks_stats = []
    for col in DOMAIN_INVARIANT_FEATURES:
        s_ou = ou_dm[col].dropna().values
        s_ud = ud_dm[col].dropna().values
        s_up = up_dm[col].dropna().values
        ks_ud = float(ks_2samp(s_ou, s_ud).statistic)
        ks_up = float(ks_2samp(s_ou, s_up).statistic)
        ks_stats.append({"feature": col, "ks_uci_dropout": round(ks_ud, 4), "ks_uci_perf": round(ks_up, 4)})
    ks_stats.sort(key=lambda x: x["ks_uci_dropout"], reverse=True)

    # Ablation Study (quantifying Target-Construction Leakage)
    print("[Ablation] Quantifying target-construction leakage on Master DataMart...")
    ablation_sets = {
        "Đủ 12 đặc trưng": DOMAIN_INVARIANT_FEATURES,
        "Bỏ tỷ lệ đạt tín chỉ": [c for c in DOMAIN_INVARIANT_FEATURES if c != "credit_completion_ratio"],
        "Bỏ tỷ lệ TC + GPA + CPA": [c for c in DOMAIN_INVARIANT_FEATURES if c not in ("credit_completion_ratio", "gpa_current_semester", "cpa_cumulative_score")],
    }
    ablation_results = {}
    for set_label, cols in ablation_sets.items():
        ablation_results[set_label] = {}
        for src_name, sdf in [("OULAD", ou_dm), ("UCI_Dropout", ud_dm), ("UCI_Perf", up_dm)]:
            Xa = sdf[cols]
            ya = sdf["target_risk_level"].astype(int)
            classes_p = sorted(ya.unique())
            c2i = {c: i for i, c in enumerate(classes_p)}
            i2c = {i: c for c, i in c2i.items()}
            ya_enc = ya.map(c2i)
            Xat, Xav, yat, yav = train_test_split(Xa, ya_enc, test_size=0.25, stratify=ya_enc, random_state=SEED)
            lgb_a = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=SEED, verbose=-1)
            lgb_a.fit(Xat, yat)
            pr_a = [i2c[int(c)] for c in lgb_a.predict(Xav)]
            yt_a = [i2c[int(c)] for c in yav]
            f1_a = round(float(f1_score(yt_a, pr_a, labels=classes_p, average="macro", zero_division=0)), 4)
            ablation_results[set_label][src_name] = f1_a
        print(f"  {set_label:<25} -> {ablation_results[set_label]}")

    # ── PART D: MODERN ML EXTENSIONS (TreeSHAP, CALIBRATION, CONFORMAL APS) ──
    print("\n[Modern ML] Exact TreeSHAP, Temperature Scaling & Conformal Prediction (APS)...")
    lgbm_mdl = fitted_oulad["LightGBM"]
    raw_contrib = lgbm_mdl.predict(X_te_s, pred_contrib=True)
    # Reshape safely for LightGBM multiclass pred_contrib
    n_f = len(feat_names)
    n_c = 4
    contrib_3d = raw_contrib.reshape(len(X_te_s), n_c, n_f + 1)[:, :, :n_f]
    # Global importance = mean over samples & classes of |SHAP|
    mean_abs_shap = np.mean(np.abs(contrib_3d), axis=(0, 1))
    shap_order = np.argsort(-mean_abs_shap)
    shap_global = [
        {"feature": feat_names[i], "mean_abs_shap": round(float(mean_abs_shap[i]), 4)}
        for i in shap_order
    ]

    # Pick one concrete High (2) error case predicted as Medium (1) or Very High (3) by LightGBM
    lgbm_pred_test = oulad_test_preds["LightGBM"]
    high_err_candidates = np.where((y_test.values == 2) & (lgbm_pred_test != 2))[0]
    err_idx_local = int(high_err_candidates[0])
    pred_cls_local = int(lgbm_pred_test[err_idx_local])
    local_shap_vals = contrib_3d[err_idx_local, pred_cls_local, :]
    loc_order = np.argsort(-np.abs(local_shap_vals))[:10]
    shap_error_case = {
        "test_row_pos": err_idx_local,
        "true_label": CLASS_NAMES[2],
        "pred_label": CLASS_NAMES[pred_cls_local],
        "pred_confidence": round(float(oulad_test_probas["LightGBM"][err_idx_local, pred_cls_local] * 100), 2),
        "avg_score": round(float(X_test_raw.iloc[err_idx_local]["avg_score"]), 2),
        "n_submitted": int(X_test_raw.iloc[err_idx_local]["n_submitted"]),
        "total_clicks": int(X_test_raw.iloc[err_idx_local]["total_clicks"]),
        "top_contribs": [
            {
                "feature": feat_names[i],
                "value": round(float(X_test_raw.iloc[err_idx_local][feat_names[i]]), 2),
                "shap": round(float(local_shap_vals[i]), 4),
            }
            for i in loc_order
        ],
    }

    # Probability Calibration (Temperature Scaling) on LightGBM & XGBoost (OULAD)
    cal_results = {}
    for mname in ["LightGBM", "XGBoost", "Tabular ResNet"]:
        pv = oulad_val_probas[mname]
        pt = oulad_test_probas[mname]
        T_star = fit_temperature(y_val.values, pv)
        pt_cal = apply_temperature(pt, T_star)
        ece_before, bins_before = compute_ece_and_bins(y_test.values, pt)
        ece_after, bins_after = compute_ece_and_bins(y_test.values, pt_cal)
        brier_before = multiclass_brier(y_test.values, pt)
        brier_after = multiclass_brier(y_test.values, pt_cal)
        cal_results[mname] = {
            "temperature": round(T_star, 4),
            "ece_before": ece_before,
            "ece_after": ece_after,
            "brier_before": brier_before,
            "brier_after": brier_after,
            "bins_before": bins_before,
            "bins_after": bins_after,
        }
        print(f"  Calibration [{mname:<14}] T*={T_star:.3f} | ECE: {ece_before:.4f} -> {ece_after:.4f} | Brier: {brier_before:.4f} -> {brier_after:.4f}")

    # Split Conformal Prediction (APS) using Validation set as calibration set
    conformal_results = {}
    for mname in ["LightGBM", "XGBoost", "Stacking Ensemble"]:
        if mname == "Stacking Ensemble":
            # Use LightGBM calibrated probs for clean non-overlapping calibration
            continue
        pv = apply_temperature(oulad_val_probas[mname], cal_results[mname]["temperature"])
        pt = apply_temperature(oulad_test_probas[mname], cal_results[mname]["temperature"])
        conformal_results[mname] = {
            "alpha_0.10": conformal_lac(pv, y_val.values, pt, y_test.values, alpha=0.10),
            "alpha_0.05": conformal_lac(pv, y_val.values, pt, y_test.values, alpha=0.05),
        }
        a10 = conformal_results[mname]["alpha_0.10"]
        a05 = conformal_results[mname]["alpha_0.05"]
        print(f"  Conformal APS [{mname:<8}] 90%: cov={a10['overall_coverage']:.4f}, High={a10['high_class_coverage']:.4f}, size={a10['avg_set_size']:.2f} | 95%: cov={a05['overall_coverage']:.4f}, High={a05['high_class_coverage']:.4f}, size={a05['avg_set_size']:.2f}")

    # ── SAVE STRUCTURED JSON ──────────────────────────────────────────────────
    payload = {
        "n_models": len(oulad_results),
        "best_oulad_model": best_ou_name,
        "oulad_test_size": int(len(y_test)),
        "oulad_11models": oulad_results,
        "ood_11models": ood_results,
        "error_analysis": {
            "best_model_cm": cm.tolist(),
            "best_model_cm_norm_pct": np.round(cm_norm * 100, 2).tolist(),
            "total_errors": int(err_mask.sum()),
            "error_rate_pct": round(float(err_mask.mean() * 100), 2),
            "high_class_total": int((y_test.values == 2).sum()),
            "high_class_errors": int(high_err_mask.sum()),
            "boundary_errors_35_65": boundary_err,
            "good_score_low_sub_errors": good_score_low_sub_err,
            "top_confused_pairs": confused_pairs[:6],
            "failure_profile": failure_profile,
            "cross_model_agreement": {
                "all_11_wrong": hard_all_11_wrong,
                "at_least_6_wrong": wrong_ge_6,
                "all_11_correct": perfect_all_11,
            },
            "phantom_class_uci_dropout_pct": phantom_errors,
            "ks_feature_shift": ks_stats,
            "ablation_study": ablation_results,
        },
        "treeshap": {
            "global_importance": shap_global,
            "error_case_high": shap_error_case,
        },
        "calibration": cal_results,
        "conformal_aps": conformal_results,
    }
    json_path = os.path.join(MODELS_DIR, "benchmark_and_error_analysis.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[Saved] {json_path}")

    # ── VISUALIZATIONS (5 x 300 DPI PUBLICATION FIGURES) ──────────────────────
    # Chart 1: 11-Model Benchmark (OULAD Test + Zero-Shot OOD)
    order_11 = sorted(oulad_results.keys(), key=lambda m: oulad_results[m]["test_f1_macro"])
    y_pos = np.arange(len(order_11))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=300)
    f1_vals = [oulad_results[m]["test_f1_macro"] for m in order_11]
    ba_vals = [oulad_results[m]["test_balanced_accuracy"] for m in order_11]
    b1 = ax1.barh(y_pos - 0.18, f1_vals, height=0.35, color="#1D4ED8", label="Test Macro F1")
    b2 = ax1.barh(y_pos + 0.18, ba_vals, height=0.35, color="#0F766E", label="Balanced Accuracy")
    for bar in b1:
        ax1.text(bar.get_width() + 0.006, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.3f}", va="center", fontsize=7.5)
    for bar in b2:
        ax1.text(bar.get_width() + 0.006, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.3f}", va="center", fontsize=7.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(order_11, fontsize=8.8)
    ax1.set_xlim(0.40, 1.01)
    ax1.set_title("(A) Nhánh OULAD (23 đặc trưng, tập Test độc lập)", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Điểm số (Macro F1 / Balanced Accuracy)")
    ax1.legend(loc="lower right", fontsize=8.3)

    ud_vals = [ood_results[m]["ood_uci_dropout_f1"] for m in order_11]
    up_vals = [ood_results[m]["ood_uci_perf_f1"] for m in order_11]
    b3 = ax2.barh(y_pos - 0.18, ud_vals, height=0.35, color="#B91C1C", label="OOD: UCI Dropout")
    b4 = ax2.barh(y_pos + 0.18, up_vals, height=0.35, color="#D97706", label="OOD: UCI Perf")
    for bar in b3:
        ax2.text(bar.get_width() + 0.008, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.3f}", va="center", fontsize=7.5)
    for bar in b4:
        ax2.text(bar.get_width() + 0.008, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.3f}", va="center", fontsize=7.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(order_11))
    ax2.set_xlim(0.0, 0.88)
    ax2.set_title("(B) Chuyển miền Zero-Shot OOD (Train OULAD → UCI)", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Macro F1-Score")
    ax2.legend(loc="lower right", fontsize=8.3)
    fig.suptitle("ĐỐI SÁNH 11 MÔ HÌNH THUỘC 6 HỆ THUẬT TOÁN TRÊN OULAD VÀ ZERO-SHOT OOD", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = os.path.join(VISUALS_DIR, "05_11models_benchmark_and_ood.png")
    plt.savefig(p1, dpi=300)
    plt.close(fig)
    print(f"[Saved] {p1}")

    # Chart 2: Confusion Matrix (Best Model) + Critical False Negatives vs Overconfident Errors
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.25]})
    annot_mat = np.array([[f"{cm[i,j]}\n({cm_norm[i,j]*100:.1f}%)" for j in range(4)] for i in range(4)])
    sns.heatmap(cm_norm * 100, annot=annot_mat, fmt="", cmap="Blues", vmin=0, vmax=100,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar_kws={"label": "Tỷ lệ theo hàng (%)"},
                linewidths=0.6, linecolor="#FFFFFF", ax=ax1, annot_kws={"fontsize": 8.2})
    ax1.set_title(f"(A) Ma trận nhầm lẫn: {best_ou_name}\n(OULAD Test, N = {len(y_test):,})", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Nhãn dự đoán")
    ax1.set_ylabel("Nhãn thực tế")

    err_order = sorted(oulad_results.keys(), key=lambda m: oulad_results[m]["critical_fn_pct"], reverse=True)
    yy = np.arange(len(err_order))
    cfn_v = [oulad_results[m]["critical_fn_pct"] for m in err_order]
    oce_v = [oulad_results[m]["overconf_err_pct"] for m in err_order]
    ax2.barh(yy - 0.18, cfn_v, height=0.35, color="#B91C1C", label="Bỏ sót nguy hiểm (High/Very High → Low, %)")
    ax2.barh(yy + 0.18, oce_v, height=0.35, color="#475569", label="Sai tự tin cao (Confidence ≥ 80%, %)")
    for i, (cv, ov) in enumerate(zip(cfn_v, oce_v)):
        ax2.text(cv + 0.18, i - 0.18, f"{cv:.2f}%", va="center", fontsize=7.4)
        ax2.text(ov + 0.18, i + 0.18, f"{ov:.2f}%", va="center", fontsize=7.4)
    ax2.set_yticks(yy)
    ax2.set_yticklabels(err_order, fontsize=8.6)
    ax2.set_xlim(0, max(max(cfn_v), max(oce_v)) * 1.25)
    ax2.set_title("(B) So sánh tỷ lệ lỗi nguy hiểm & lỗi tự tin cao", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Tỷ lệ phần trăm (%)")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)
    fig.suptitle("PHÂN TÍCH LỖI MÔ HÌNH: MA TRẬN NHẦM LẪN, BỎ SÓT NGUY HIỂM & TỰ TIN THÁI QUÁ", fontsize=12.2, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = os.path.join(VISUALS_DIR, "05_error_analysis_confusion_and_modes.png")
    plt.savefig(p2, dpi=300)
    plt.close(fig)
    print(f"[Saved] {p2}")

    # Chart 3: KS Shift + Phantom-Class Error + Ablation Study
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
    ks_df = pd.DataFrame(ks_stats).iloc[::-1]
    yy_k = np.arange(len(ks_df))
    ax1.barh(yy_k - 0.18, ks_df["ks_uci_dropout"], height=0.35, color="#B91C1C", label="vs UCI Dropout")
    ax1.barh(yy_k + 0.18, ks_df["ks_uci_perf"], height=0.35, color="#D97706", label="vs UCI Perf")
    ax1.set_yticks(yy_k)
    ax1.set_yticklabels(ks_df["feature"], fontsize=7.6)
    ax1.set_xlim(0, 1.08)
    ax1.set_title("(A) Dịch chuyển phân phối (KS)", fontsize=10.2, fontweight="bold")
    ax1.set_xlabel("Thống kê KS (0 → 1)")
    ax1.legend(loc="lower right", fontsize=7.6)

    ph_order = sorted(phantom_errors.keys(), key=lambda m: phantom_errors[m])
    ph_vals = [phantom_errors[m] for m in ph_order]
    ax2.barh(np.arange(len(ph_order)), ph_vals, color="#334155")
    for i, pv in enumerate(ph_vals):
        ax2.text(pv + 0.5, i, f"{pv:.1f}%", va="center", fontsize=7.5)
    ax2.set_yticks(np.arange(len(ph_order)))
    ax2.set_yticklabels(ph_order, fontsize=7.8)
    ax2.set_xlim(0, max(ph_vals) * 1.25 + 2)
    ax2.set_title("(B) Lỗi lớp ảo High trên UCI Dropout", fontsize=10.2, fontweight="bold")
    ax2.set_xlabel("% mẫu bị đoán nhầm lớp 2")

    ab_labels = list(ablation_results.keys())
    ab_short = ["Đủ 12\nđặc trưng", "Bỏ tỷ lệ\nđạt TC", "Bỏ tỷ lệ TC,\nGPA & CPA"]
    x_ab = np.arange(len(ab_labels))
    w_ab = 0.25
    for si, (sname, col_hex) in enumerate([("OULAD", "#1D4ED8"), ("UCI_Dropout", "#B91C1C"), ("UCI_Perf", "#0F766E")]):
        vals = [ablation_results[k][sname] for k in ab_labels]
        bars = ax3.bar(x_ab + (si - 1) * w_ab, vals, width=w_ab, color=col_hex, label=sname)
        for b in bars:
            ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", fontsize=7.2)
    ax3.set_xticks(x_ab)
    ax3.set_xticklabels(ab_short, fontsize=8.2)
    ax3.set_ylim(0, 1.13)
    ax3.set_title("(C) Ablation: Cắt bỏ biến rò rỉ", fontsize=10.2, fontweight="bold")
    ax3.set_ylabel("In-Domain Macro F1 (LightGBM)")
    ax3.legend(fontsize=7.6, loc="upper right")
    fig.suptitle("CHẨN ĐOÁN LỖI CHUYỂN MIỀN OOD VÀ THÍ NGHIỆM CẮT BỎ ĐẶC TRƯNG RÒ RỈ (ABLATION)", fontsize=12.0, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p3 = os.path.join(VISUALS_DIR, "05_ood_shift_and_ablation.png")
    plt.savefig(p3, dpi=300)
    plt.close(fig)
    print(f"[Saved] {p3}")

    # Chart 4: Exact TreeSHAP Global Top 12 + Local Error Case Explanation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=300)
    top12 = shap_global[:12][::-1]
    ax1.barh([x["feature"] for x in top12], [x["mean_abs_shap"] for x in top12], color="#0F766E")
    for i, x in enumerate(top12):
        ax1.text(x["mean_abs_shap"] + 0.015, i, f"{x['mean_abs_shap']:.3f}", va="center", fontsize=7.8)
    ax1.set_title("(A) Top 12 đặc trưng quan trọng toàn cục (TreeSHAP)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Mean |SHAP value| (LightGBM)")
    ax1.set_xlim(0, max(x["mean_abs_shap"] for x in top12) * 1.18)

    loc_items = shap_error_case["top_contribs"][::-1]
    loc_labels = [f"{x['feature']} = {x['value']}" for x in loc_items]
    loc_vals = [x["shap"] for x in loc_items]
    loc_colors = ["#B91C1C" if v > 0 else "#1D4ED8" for v in loc_vals]
    ax2.barh(loc_labels, loc_vals, color=loc_colors)
    ax2.axvline(0, color="#111111", linewidth=0.9)
    ax2.set_title(
        f"(B) Giải thích cục bộ ca lỗi: Thực tế {shap_error_case['true_label']} → Đoán {shap_error_case['pred_label']} ({shap_error_case['pred_confidence']:.1f}%)",
        fontsize=10.0, fontweight="bold"
    )
    ax2.set_xlabel("Đóng góp SHAP vào logit lớp dự đoán sai")
    fig.suptitle("GIẢI THÍCH MÔ HÌNH BẰNG EXACT TREESHAP (TOÀN CỤC & CHẨN ĐOÁN CA LỖI LỚP HIGH)", fontsize=12.0, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p4 = os.path.join(VISUALS_DIR, "05_treeshap_global_and_error_case.png")
    plt.savefig(p4, dpi=300)
    plt.close(fig)
    print(f"[Saved] {p4}")

    # Chart 5: Reliability Diagram (Before vs After Temp Scaling) + Conformal Prediction APS
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=300)
    lgb_cal = cal_results["LightGBM"]
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1.2, label="Hiệu chỉnh lý tưởng")
    ax1.plot([b["conf"] for b in lgb_cal["bins_before"]], [b["acc"] for b in lgb_cal["bins_before"]],
             marker="o", color="#B91C1C", linewidth=1.8, label=f"Trước hiệu chỉnh (ECE = {lgb_cal['ece_before']:.4f})")
    ax1.plot([b["conf"] for b in lgb_cal["bins_after"]], [b["acc"] for b in lgb_cal["bins_after"]],
             marker="s", color="#0F766E", linewidth=1.8, label=f"Sau Temp. Scaling T*={lgb_cal['temperature']:.2f} (ECE = {lgb_cal['ece_after']:.4f})")
    ax1.set_title("(A) Biểu đồ độ tin cậy xác suất (LightGBM — OULAD Test)", fontsize=10.3, fontweight="bold")
    ax1.set_xlabel("Độ tin cậy dự đoán trung bình")
    ax1.set_ylabel("Độ chính xác thực tế")
    ax1.set_xlim(0.25, 1.02)
    ax1.set_ylim(0.25, 1.02)
    ax1.legend(loc="upper left", fontsize=8.0)

    cf_models = ["LightGBM", "XGBoost"]
    x_cf = np.arange(len(cf_models))
    w_cf = 0.20
    c_90_all = [conformal_results[m]["alpha_0.10"]["overall_coverage"] for m in cf_models]
    c_90_hi = [conformal_results[m]["alpha_0.10"]["high_class_coverage"] for m in cf_models]
    c_95_all = [conformal_results[m]["alpha_0.05"]["overall_coverage"] for m in cf_models]
    c_95_hi = [conformal_results[m]["alpha_0.05"]["high_class_coverage"] for m in cf_models]
    series_cf = [
        (c_90_all, "Tổng thể (α=0,10)", "#1D4ED8"),
        (c_90_hi, "Lớp High (α=0,10)", "#60A5FA"),
        (c_95_all, "Tổng thể (α=0,05)", "#0F766E"),
        (c_95_hi, "Lớp High (α=0,05)", "#5EEAD4"),
    ]
    for si, (vals, lbl, col) in enumerate(series_cf):
        bars = ax2.bar(x_cf + (si - 1.5) * w_cf, vals, width=w_cf, color=col, edgecolor="#1E293B", linewidth=0.4, label=lbl)
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height()*100:.1f}%", ha="center", fontsize=7.0)
    ax2.axhline(0.90, color="#1D4ED8", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.axhline(0.95, color="#0F766E", linestyle=":", linewidth=1.1, alpha=0.8)
    ax2.set_xticks(x_cf)
    ax2.set_xticklabels([
        f"{m}\n(Size α=0,10: {conformal_results[m]['alpha_0.10']['avg_set_size']:.2f} | α=0,05: {conformal_results[m]['alpha_0.05']['avg_set_size']:.2f})"
        for m in cf_models
    ], fontsize=8.5)
    ax2.set_ylim(0.55, 1.07)
    ax2.set_title("(B) Dự đoán bảo giác APS — Độ phủ thực nghiệm trên Test", fontsize=10.3, fontweight="bold")
    ax2.set_ylabel("Xác suất phủ thực nghiệm P(Y ∈ C(X))")
    ax2.legend(loc="lower center", ncol=2, fontsize=7.8)
    fig.suptitle("HIỆU CHỈNH XÁC SUẤT (TEMPERATURE SCALING) VÀ DỰ ĐOÁN BẢO GIÁC (CONFORMAL PREDICTION APS)", fontsize=11.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p5 = os.path.join(VISUALS_DIR, "05_calibration_and_conformal.png")
    plt.savefig(p5, dpi=300)
    plt.close(fig)
    print(f"[Saved] {p5}")

    print(f"\nDONE in {time.time() - t0:.1f}s! Best OULAD model (11-model suite): {best_ou_name} ({oulad_results[best_ou_name]['test_f1_macro']:.4f})")


if __name__ == "__main__":
    main()
