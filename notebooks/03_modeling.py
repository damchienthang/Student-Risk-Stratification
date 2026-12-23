# Multi-model training, fair comparison, and dynamic best-model selection (OULAD 23 features)
import json
import os
import sys
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from xgboost import XGBClassifier

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

VISUALS_DIR = 'visuals'
MODELS_DIR = 'notebooks/models'
DATA_PATH = 'data/processed/student_features_labeled.csv'
CLASS_NAMES = ['Low', 'Medium', 'High', 'Very High']

os.makedirs(VISUALS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# 1. Load dataset
df = pd.read_csv(DATA_PATH)
drop_cols = ['id_student', 'code_module', 'code_presentation', 'final_result', 'risk_label']
X = df.drop(columns=drop_cols)
y = X.pop('risk_level')
feature_names = list(X.columns)

print('Phân phối nhãn ban đầu:')
print(y.value_counts().sort_index())

# 2. Stratified Train / Validation / Test split (60 / 20 / 20)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

print(f'\nKích thước tập Train: {X_train.shape}')
print(f'Kích thước tập Validation: {X_val.shape}')
print(f'Kích thước tập Test: {X_test.shape}')

# 3. Standard scaling (fit on Train only to avoid leakage)
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_names)
X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=feature_names)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_names)
joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))

# Median imputation fitted on Train only
train_medians = X_train_scaled.median()
X_train_scaled = X_train_scaled.fillna(train_medians)
X_val_scaled = X_val_scaled.fillna(train_medians)
X_test_scaled = X_test_scaled.fillna(train_medians)

# 4. SMOTE oversampling on Train only
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
print('\nPhân phối nhãn sau SMOTE:')
print(pd.Series(y_train_resampled).value_counts().sort_index())

# 5. Train & evaluate all 4 models fairly on both Validation and Test sets
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(n_estimators=300, learning_rate=0.05, random_state=42, n_jobs=-1),
    'LightGBM': LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1),
}

results = {}
metrics_payload = {}

for name, model in models.items():
    print(f'\n--- Training {name} ---')
    model.fit(X_train_resampled, y_train_resampled)

    # Validation metrics
    y_val_pred = model.predict(X_val_scaled)
    y_val_proba = model.predict_proba(X_val_scaled)
    val_f1 = float(f1_score(y_val, y_val_pred, average='macro'))
    val_acc = float(accuracy_score(y_val, y_val_pred))
    val_bacc = float(balanced_accuracy_score(y_val, y_val_pred))
    val_auc = float(roc_auc_score(y_val, y_val_proba, multi_class='ovr'))

    # Test metrics (fair evaluation for every model)
    y_test_pred = model.predict(X_test_scaled)
    y_test_proba = model.predict_proba(X_test_scaled)
    test_f1 = float(f1_score(y_test, y_test_pred, average='macro'))
    test_acc = float(accuracy_score(y_test, y_test_pred))
    test_bacc = float(balanced_accuracy_score(y_test, y_test_pred))
    test_auc = float(roc_auc_score(y_test, y_test_proba, multi_class='ovr'))
    test_report = classification_report(
        y_test, y_test_pred, target_names=CLASS_NAMES, output_dict=True
    )

    print(f'  Val  -> F1 Macro: {val_f1:.4f} | Acc: {val_acc:.4f} | BalAcc: {val_bacc:.4f} | AUC: {val_auc:.4f}')
    print(f'  Test -> F1 Macro: {test_f1:.4f} | Acc: {test_acc:.4f} | BalAcc: {test_bacc:.4f} | AUC: {test_auc:.4f}')

    key = name.replace(' ', '_').lower()
    joblib.dump(model, os.path.join(MODELS_DIR, f'{key}.pkl'))

    results[name] = {
        'model': model,
        'key': key,
        'f1_macro': val_f1,
        'acc': val_acc,
        'b_acc': val_bacc,
        'auc': val_auc,
        'test_f1': test_f1,
        'test_acc': test_acc,
        'test_bacc': test_bacc,
        'test_auc': test_auc,
        'y_test_pred': y_test_pred,
        'y_test_proba': y_test_proba,
        'test_report': test_report,
    }

    metrics_payload[name] = {
        'key': key,
        'f1_macro': round(val_f1, 4),
        'accuracy': round(val_acc, 4),
        'balanced_accuracy': round(val_bacc, 4),
        'auc': round(val_auc, 4),
        'test_f1': round(test_f1, 4),
        'test_accuracy': round(test_acc, 4),
        'test_balanced_accuracy': round(test_bacc, 4),
        'test_auc': round(test_auc, 4),
        'test_report': {
            cls: {
                'precision': round(float(test_report[cls]['precision']), 4),
                'recall': round(float(test_report[cls]['recall']), 4),
                'f1': round(float(test_report[cls]['f1-score']), 4),
                'support': int(test_report[cls]['support']),
            }
            for cls in CLASS_NAMES
        },
    }

# 6. Dynamic selection of the best model (by Validation Macro F1)
sorted_by_f1 = sorted(results.items(), key=lambda x: x[1]['f1_macro'], reverse=True)
best_model_name = sorted_by_f1[0][0]
best_info = results[best_model_name]
best_model = best_info['model']

print('\n' + '=' * 78)
print('SO SÁNH TẤT CẢ CÁC MÔ HÌNH (Validation & Test Set)')
print('=' * 78)
print(f"{'Mô hình':<22} {'Val F1':>9} {'Val AUC':>9} {'Test F1':>9} {'Test Acc':>9} {'Test AUC':>9}")
print('-' * 78)
for rank, (name, r) in enumerate(sorted_by_f1, 1):
    marker = '  <-- BEST' if rank == 1 else ''
    print(f"{name:<22} {r['f1_macro']:>9.4f} {r['auc']:>9.4f} {r['test_f1']:>9.4f} {r['test_acc']:>9.4f} {r['test_auc']:>9.4f}{marker}")
print('=' * 78)
print(f'⇒ Mô hình tốt nhất (tự động chọn theo Val F1 Macro): {best_model_name}')

print(f'\n=== BÁO CÁO PHÂN LOẠI TẬP TEST — {best_model_name} ===')
print(classification_report(y_test, best_info['y_test_pred'], target_names=CLASS_NAMES))

# Save structured JSON metrics for backend & web dashboard
summary_json = {
    'dataset': 'OULAD',
    'total_samples': int(len(df)),
    'num_features': len(feature_names),
    'features': feature_names,
    'splits': {'train': int(len(X_train)), 'val': int(len(X_val)), 'test': int(len(X_test))},
    'best_model': best_model_name,
    'best_model_key': best_info['key'],
    'ranking': [name for name, _ in sorted_by_f1],
    'models': metrics_payload,
}
metrics_path = os.path.join(MODELS_DIR, 'model_metrics.json')
with open(metrics_path, 'w', encoding='utf-8') as f:
    json.dump(summary_json, f, ensure_ascii=False, indent=2)
print(f'[Saved] {metrics_path}')

# 7. Charts for the dynamically selected best model + all-model comparison
# 7a. Confusion Matrix
cm = confusion_matrix(y_test, best_info['y_test_pred'])
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title(f'Confusion Matrix - {best_model_name} (Test Set)', fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(os.path.join(VISUALS_DIR, '03_confusion_matrix_best.png'), dpi=150)
plt.close()

# 7b. Multi-class ROC Curve (One-vs-Rest)
y_test_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
y_score = best_info['y_test_proba']
plt.figure(figsize=(10, 7.5))
colors = ['#16a34a', '#2563eb', '#ea580c', '#dc2626']
for i, label in enumerate(CLASS_NAMES):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=colors[i], lw=2.2, label=f'ROC {label} (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], 'k--', lw=1.5)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'Multi-class ROC (One-vs-Rest) - {best_model_name}', fontweight='bold')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(VISUALS_DIR, '03_roc_curve_ovr.png'), dpi=150)
plt.close()

# 7c. Feature Importance (or |coef| for linear model)
plt.figure(figsize=(10, 7.5))
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    imp_title = f'Top 15 Feature Importances - {best_model_name}'
elif hasattr(best_model, 'coef_'):
    importances = np.mean(np.abs(best_model.coef_), axis=0)
    imp_title = f'Top 15 |Coefficient| Importances - {best_model_name}'
else:
    importances = None
if importances is not None:
    indices = np.argsort(importances)[::-1][:15]
    sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices], color='#c8102e')
    plt.title(imp_title, fontweight='bold')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALS_DIR, '03_feature_importance_best.png'), dpi=150)
    plt.close()

# 7d. Fair 4-Model Comparison Bar Chart (Test Metrics)
cmp_rows = [
    {
        'Model': name,
        'F1 Macro': r['test_f1'],
        'Balanced Acc': r['test_bacc'],
        'Accuracy': r['test_acc'],
        'AUC-ROC': r['test_auc'],
    }
    for name, r in sorted_by_f1
]
df_cmp = pd.DataFrame(cmp_rows).set_index('Model')
ax = df_cmp.plot(kind='bar', figsize=(11, 6), colormap='viridis', width=0.72, edgecolor='black', linewidth=0.4)
plt.title('So Sánh 4 Mô Hình Trên Tập Test (OULAD)', fontsize=13, fontweight='bold', pad=12)
plt.ylabel('Score')
plt.ylim([0.6, 1.05])
plt.xticks(rotation=0)
plt.legend(loc='lower left', ncol=2, frameon=True)
for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', fontsize=8, padding=2)
plt.tight_layout()
plt.savefig(os.path.join(VISUALS_DIR, '03_model_comparison.png'), dpi=150)
plt.close()

print('\nHoàn tất! Đã lưu toàn bộ mô hình, metrics JSON và biểu đồ vào visuals/.')
