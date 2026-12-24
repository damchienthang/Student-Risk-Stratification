# Multi-Dataset In-Domain & Out-of-Distribution (OOD) Benchmark across ALL 4 Models
# Runs on DataMart_Student_Risk_Flat_Master.csv (OULAD, UCI_Dropout, UCI_Perf)
import json
import os
import sys
import warnings
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

DATA_PATH = 'data/processed/DataMart_Student_Risk_Flat_Master.csv'
MODELS_DIR = 'notebooks/models'
VISUALS_DIR = 'visuals'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(VISUALS_DIR, exist_ok=True)

sns.set_theme(style='whitegrid', font='Segoe UI')

# Domain-invariant features present across ALL 3 datasets (no LMS NaN leakage!)
DOMAIN_INVARIANT_FEATURES = [
    'academic_year_order',
    'admission_score_norm',
    'priority_flag',
    'credits_registered',
    'credit_completion_ratio',
    'cumulative_credit_debt',
    'gpa_current_semester',
    'cpa_cumulative_score',
    'cpa_growth_delta',
    'failed_courses_count',
    'tuition_debt_flag',
    'previous_academic_warnings',
]

# Full numeric DataMart features (except ID, target, placeholder, training_point_norm which is 97% NaN)
ALL_DATAMART_FEATURES = DOMAIN_INVARIANT_FEATURES + [
    'lms_total_clicks',
    'lms_active_days',
    'lms_late_submits',
    'lms_avg_quiz',
]


def build_models():
    return {
        'Logistic Regression': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)),
        ]),
        'Random Forest': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('clf', RandomForestClassifier(n_estimators=250, class_weight='balanced', random_state=42, n_jobs=-1)),
        ]),
        'XGBoost': XGBClassifier(
            n_estimators=250, learning_rate=0.05, max_depth=6,
            random_state=42, n_jobs=-1, eval_metric='mlogloss'
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=31,
            class_weight='balanced', random_state=42, verbose=-1
        ),
    }


def safe_multiclass_metrics(y_true, y_pred, y_proba, model_classes):
    """Compute fair metrics even when a target dataset lacks a class (e.g. UCI_Dropout lacks High=2)."""
Google Colab: https://colab.research.google.com/drive/17uAqc_cIp0xQCQ-yVcFqg96jZ1yf0K44
    labels = sorted(np.unique(y_true))
    f1_m = float(f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))

    # Align probabilities safely for OvR AUC on present classes
    try:
        proba_df = pd.DataFrame(y_proba, columns=list(model_classes))
        if all(lbl in proba_df.columns for lbl in labels) and len(labels) >= 2:
            sub = proba_df[labels].values
            row_sums = sub.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            sub = sub / row_sums
            y_bin = pd.get_dummies(y_true).reindex(columns=labels, fill_value=0).values
            auc_val = float(roc_auc_score(y_bin, sub, average='macro', multi_class='ovr'))
        else:
            auc_val = None
    except Exception:
        auc_val = None

    return {
        'f1_macro': round(f1_m, 4),
        'accuracy': round(acc, 4),
        'balanced_accuracy': round(bacc, 4),
        'auc': round(auc_val, 4) if auc_val is not None else None,
        'present_classes': [int(c) for c in labels],
    }


def get_model_classes(model):
    if isinstance(model, Pipeline):
        return model.named_steps['clf'].classes_
    return model.classes_


print('=' * 80)
print('MULTI-DATASET & OOD BENCHMARK (ALL 4 MODELS ON MASTER DATAMART)')
print('=' * 80)

df = pd.read_csv(DATA_PATH)
print(f'Loaded Master DataMart: {len(df):,} rows\n')

# ── A. IN-DOMAIN BENCHMARK ON EACH DATASET ────────────────────────────────────
in_domain_results = {}
dataset_best = {}

for src in ['OULAD', 'UCI_Dropout', 'UCI_Perf']:
    sub = df[df['dataset_source'] == src].copy()
    feat_cols = ALL_DATAMART_FEATURES if src == 'OULAD' else DOMAIN_INVARIANT_FEATURES
    X = sub[feat_cols].copy()
    y = sub['target_risk_level'].astype(int)

    # Encode contiguous class ids for XGBoost when a class is missing (e.g. UCI_Dropout has 0, 1, 3)
    classes_present = sorted(y.unique())
    cls_to_idx = {c: i for i, c in enumerate(classes_present)}
    idx_to_cls = {i: c for c, i in cls_to_idx.items()}
    y_enc = y.map(cls_to_idx)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.25, stratify=y_enc, random_state=42
    )
    y_test_orig = y_test.map(idx_to_cls).values

    print(f'--- IN-DOMAIN: {src} (N={len(sub):,}, features={len(feat_cols)}, classes={classes_present}) ---')
    models = build_models()
    src_res = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred_enc = model.predict(X_test)
        pred_orig = pd.Series(pred_enc).map(idx_to_cls).values
        proba = model.predict_proba(X_test)
        orig_classes = [idx_to_cls[int(c)] for c in get_model_classes(model)]
        m = safe_multiclass_metrics(y_test_orig, pred_orig, proba, orig_classes)
        src_res[name] = m
        print(f"  {name:<20} | F1={m['f1_macro']:.4f} | Acc={m['accuracy']:.4f} | BalAcc={m['balanced_accuracy']:.4f} | AUC={m['auc']}")

        # Persist In-Domain UCI models so /sandbox can run live predictions for every dataset
        if src in ('UCI_Dropout', 'UCI_Perf'):
            mkey = name.replace(' ', '_').lower()
            prefix = src.lower()
            joblib.dump(
                {'model': model, 'classes': orig_classes, 'features': feat_cols},
                os.path.join(MODELS_DIR, f'{prefix}_{mkey}.pkl'),
            )

    best_name = max(src_res.items(), key=lambda kv: kv[1]['f1_macro'])[0]
    in_domain_results[src] = src_res
    dataset_best[src] = best_name
    print(f'  => Best for {src}: {best_name} (F1={src_res[best_name]["f1_macro"]:.4f})\n')

# ── B. ZERO-SHOT OOD GENERALIZATION (TRAIN OULAD -> BLIND TEST UCI_*) ─────────
# Use ONLY domain-invariant features so no LMS NaN leakage occurs!
print('--- ZERO-SHOT OOD: Train OULAD -> Blind Test UCI_Dropout & UCI_Perf ---')
oulad_sub = df[df['dataset_source'] == 'OULAD']
X_ou = oulad_sub[DOMAIN_INVARIANT_FEATURES]
y_ou = oulad_sub['target_risk_level'].astype(int)

X_ou_tr, X_ou_te, y_ou_tr, y_ou_te = train_test_split(
    X_ou, y_ou, test_size=0.25, stratify=y_ou, random_state=42
)

ood_models = build_models()
ood_results = {'OULAD_InDomain': {}, 'OULAD_to_UCI_Dropout': {}, 'OULAD_to_UCI_Perf': {}}
transfer_gaps = {}

uci_d = df[df['dataset_source'] == 'UCI_Dropout']
uci_p = df[df['dataset_source'] == 'UCI_Perf']

for name, model in ood_models.items():
    model.fit(X_ou_tr, y_ou_tr)
    m_classes = get_model_classes(model)

    m_in = safe_multiclass_metrics(y_ou_te.values, model.predict(X_ou_te), model.predict_proba(X_ou_te), m_classes)
    m_ud = safe_multiclass_metrics(
        uci_d['target_risk_level'].astype(int).values,
        model.predict(uci_d[DOMAIN_INVARIANT_FEATURES]),
        model.predict_proba(uci_d[DOMAIN_INVARIANT_FEATURES]),
        m_classes,
    )
    m_up = safe_multiclass_metrics(
        uci_p['target_risk_level'].astype(int).values,
        model.predict(uci_p[DOMAIN_INVARIANT_FEATURES]),
        model.predict_proba(uci_p[DOMAIN_INVARIANT_FEATURES]),
        m_classes,
    )

    ood_results['OULAD_InDomain'][name] = m_in
    ood_results['OULAD_to_UCI_Dropout'][name] = m_ud
    ood_results['OULAD_to_UCI_Perf'][name] = m_up
    transfer_gaps[name] = {
        'gap_uci_dropout_f1': round(m_in['f1_macro'] - m_ud['f1_macro'], 4),
        'gap_uci_perf_f1': round(m_in['f1_macro'] - m_up['f1_macro'], 4),
        'avg_ood_f1': round((m_ud['f1_macro'] + m_up['f1_macro']) / 2.0, 4),
    }

    # Save domain-invariant OOD models for optional live sandbox testing
    mkey = name.replace(' ', '_').lower()
    joblib.dump(model, os.path.join(MODELS_DIR, f'ood_{mkey}.pkl'))

    print(
        f"  {name:<20} | In-Domain F1={m_in['f1_macro']:.4f} | "
        f"OOD UCI_Dropout F1={m_ud['f1_macro']:.4f} (Δ={transfer_gaps[name]['gap_uci_dropout_f1']:+.4f}) | "
        f"OOD UCI_Perf F1={m_up['f1_macro']:.4f} (Δ={transfer_gaps[name]['gap_uci_perf_f1']:+.4f})"
    )

best_ood_model = max(transfer_gaps.items(), key=lambda kv: kv[1]['avg_ood_f1'])[0]
print(f'\n=> Best Zero-Shot OOD Model (avg OOD F1): {best_ood_model}')

# ── C. SAVE BENCHMARK JSON ────────────────────────────────────────────────────
benchmark_payload = {
    'total_samples': int(len(df)),
    'domain_invariant_features': DOMAIN_INVARIANT_FEATURES,
    'in_domain': in_domain_results,
    'in_domain_best': dataset_best,
    'ood': ood_results,
    'transfer_gaps': transfer_gaps,
    'best_ood_model': best_ood_model,
}
out_json = os.path.join(MODELS_DIR, 'multidataset_benchmark.json')
with open(out_json, 'w', encoding='utf-8') as f:
    json.dump(benchmark_payload, f, ensure_ascii=False, indent=2)
print(f'\n[Saved] {out_json}')

# ── D. VISUALIZATIONS ─────────────────────────────────────────────────────────
model_order = ['Logistic Regression', 'Random Forest', 'XGBoost', 'LightGBM']
palette_ds = {'OULAD': '#1F77B4', 'UCI_Dropout': '#FF7F0E', 'UCI_Perf': '#2CA02C'}

# Chart 1: In-Domain Macro F1 across 4 models x 3 datasets
rows_c1 = []
for src in ['OULAD', 'UCI_Dropout', 'UCI_Perf']:
    for name in model_order:
        rows_c1.append({'Dataset': src, 'Model': name, 'F1 Macro': in_domain_results[src][name]['f1_macro']})
df_c1 = pd.DataFrame(rows_c1)

plt.figure(figsize=(12, 6))
ax = sns.barplot(data=df_c1, x='Model', y='F1 Macro', hue='Dataset', palette=palette_ds, edgecolor='black', linewidth=0.5)
for c in ax.containers:
    ax.bar_label(c, fmt='%.3f', fontsize=8.5, padding=2)
plt.title('So Sánh In-Domain Macro F1: 4 Mô Hình × 3 Bộ Dữ Liệu (DataMart)', fontsize=13, fontweight='bold', pad=12)
plt.ylim(0, 1.12)
plt.ylabel('Macro F1-Score')
plt.xlabel('Mô hình')
plt.legend(title='Nguồn dữ liệu', frameon=True)
plt.tight_layout()
p1 = os.path.join(VISUALS_DIR, '04_multidataset_model_comparison.png')
plt.savefig(p1, dpi=180)
plt.close()
print(f'[Saved] {p1}')

# Chart 2: Zero-Shot OOD Transfer Gap (OULAD In-Domain vs Blind OOD UCI_Dropout & UCI_Perf)
rows_c2 = []
label_map = {
    'OULAD_InDomain': 'In-Domain (OULAD)',
    'OULAD_to_UCI_Dropout': 'OOD Blind: UCI_Dropout',
    'OULAD_to_UCI_Perf': 'OOD Blind: UCI_Perf',
}
for split_key, split_label in label_map.items():
    for name in model_order:
        rows_c2.append({'Scenario': split_label, 'Model': name, 'F1 Macro': ood_results[split_key][name]['f1_macro']})
df_c2 = pd.DataFrame(rows_c2)

plt.figure(figsize=(12, 6))
ax = sns.barplot(
    data=df_c2, x='Model', y='F1 Macro', hue='Scenario',
    palette={'In-Domain (OULAD)': '#0f172a', 'OOD Blind: UCI_Dropout': '#c8102e', 'OOD Blind: UCI_Perf': '#f59e0b'},
    edgecolor='black', linewidth=0.5
)
for c in ax.containers:
    ax.bar_label(c, fmt='%.3f', fontsize=8.5, padding=2)
plt.title('Đánh Giá Chuyển Miền Zero-Shot OOD (Train OULAD → Blind Test UCI)', fontsize=13, fontweight='bold', pad=12)
plt.ylim(0, 1.12)
plt.ylabel('Macro F1-Score')
plt.xlabel('Mô hình (12 đặc trưng bất biến)')
plt.legend(title='Kịch bản kiểm thử', frameon=True)
plt.tight_layout()
p2 = os.path.join(VISUALS_DIR, '04_ood_transfer_gap.png')
plt.savefig(p2, dpi=180)
plt.close()
print(f'[Saved] {p2}')

print('\nALL MULTI-DATASET & OOD BENCHMARKS COMPLETE!')
