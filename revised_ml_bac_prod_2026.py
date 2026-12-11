!pip install -q scikit-learn imbalanced-learn boruta xgboost lightgbm lifelines upsetplot

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score, confusion_matrix, roc_curve
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from boruta import BorutaPy
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
RANDOM_STATE = 123
np.random.seed(RANDOM_STATE)

os.makedirs("results_revised", exist_ok=True)

# 1. Load expression matrix and metadata
df_expr = pd.read_csv('/content/BIC_genus_expression_matrix.txt', sep='\t', index_col=0).T
df_expr.columns.name = None
df_expr.index.name = 'SampleID'
df_expr = df_expr.reset_index()

df_meta = pd.read_csv('/content/BIC_metadata_matrix.txt', sep='\t')

# 2. Merge & Filter LIHC Primary Tumor
df_merged = pd.merge(
    df_expr, df_meta,
    left_on='SampleID', right_on='Aliquot_barcode_miRNAseq',
    how='inner'
)

df_lihc_all = df_merged[df_merged['Project_name'] == 'LIHC'].copy()
df_lihc_primary = df_lihc_all[df_lihc_all['Sample_type'] == 'Primary Tumor'].copy()

print("=== SAMPLE ATTRITION FLOW ===")
print(f"1. Total LIHC samples mapped with metadata: {len(df_lihc_all)}")
print(f"2. LIHC Primary Tumor samples:              {len(df_lihc_primary)}")
print("   Stage breakdown in Primary Tumor:")
print(df_lihc_primary['ajcc_pathologic_tumor_stage'].value_counts(dropna=False))

# 3. Define Stage Groupings
def classify_group_A(stage):
    """Group A: Stage I (0) vs Stages II-IV (1)"""
    if pd.isna(stage): return np.nan
    s = str(stage).strip()
    if s == 'I': return 0
    elif s in ['II', 'III', 'IV'] or s.startswith(('II', 'III', 'IV')): return 1
    return np.nan

def classify_group_B(stage):
    """Group B: Stages I-II (0) vs Stages III-IV (1)"""
    if pd.isna(stage): return np.nan
    s = str(stage).strip()
    if s in ['I', 'II']: return 0
    elif s.startswith(('III', 'IV')): return 1
    return np.nan

df_lihc_primary['y_group_A'] = df_lihc_primary['ajcc_pathologic_tumor_stage'].apply(classify_group_A)
df_lihc_primary['y_group_B'] = df_lihc_primary['ajcc_pathologic_tumor_stage'].apply(classify_group_B)

df_clean = df_lihc_primary.dropna(subset=['y_group_A', 'y_group_B']).copy()
df_clean['y_group_A'] = df_clean['y_group_A'].astype(int)
df_clean['y_group_B'] = df_clean['y_group_B'].astype(int)

print(f"\n3. Final retained samples with valid AJCC stage: {len(df_clean)}")
print(f"   Excluded ('not reported' / NaN): {len(df_lihc_primary) - len(df_clean)}")
print(f"   Group A (Stage I=0 vs II-IV=1):   {df_clean['y_group_A'].value_counts().to_dict()}")
print(f"   Group B (Stage I-II=0 vs III-IV=1): {df_clean['y_group_B'].value_counts().to_dict()}")

# 4. In Silico Decontamination (Prevalence > 5% & Mean Abundance > 100 CPM)
bacteria_cols = [c for c in df_expr.columns if c != 'SampleID']
X_raw = df_clean[bacteria_cols].copy()

lib_sizes = X_raw.sum(axis=1).replace(0, 1)
X_cpm = X_raw.div(lib_sizes, axis=0) * 1e6

prev_mask = (X_raw > 0).mean() > 0.05
abund_mask = X_cpm.mean() > 100
kept_genera = sorted(list(X_raw.columns[prev_mask & abund_mask]))

print(f"\n=== DECONTAMINATION ===")
print(f"Initial genera: {len(bacteria_cols)} -> Retained genera: {len(kept_genera)}")
print(f"Is 'Aneurinibacillus' in retained genera? {'Aneurinibacillus' in kept_genera}")

def run_consensus_feature_selection(X_train_df, y_train, min_votes=3):

    feature_names = X_train_df.columns.tolist()
    X_vals = X_train_df.values
    y_vals = y_train.values


    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_vals, y_vals)
    df_X_res = pd.DataFrame(X_res, columns=feature_names)

    # Base estimators
    rf_base = RandomForestClassifier(
        n_estimators=200, max_depth=5, class_weight='balanced',
        n_jobs=-1, random_state=RANDOM_STATE
    )
    lr_base = LogisticRegression(solver='liblinear', C=1.0, random_state=RANDOM_STATE)

    selected = {'Method': [], 'Feature': []}

    # 1. Boruta
    boruta = BorutaPy(rf_base, n_estimators='auto', verbose=0, random_state=RANDOM_STATE)
    boruta.fit(X_res, y_res)
    for f in df_X_res.columns[boruta.support_]:
        selected['Method'].append('Boruta')
        selected['Feature'].append(f)

    # 2. RFE
    rfe = RFE(estimator=lr_base, n_features_to_select=min(10, len(feature_names)), step=1)
    rfe.fit(X_res, y_res)
    for f in df_X_res.columns[rfe.support_]:
        selected['Method'].append('RFE')
        selected['Feature'].append(f)

    # 3. LASSO
    lasso = LassoCV(cv=5, random_state=RANDOM_STATE).fit(X_res, y_res)
    for f in df_X_res.columns[lasso.coef_ != 0]:
        selected['Method'].append('LASSO')
        selected['Feature'].append(f)

    # 4. Information Gain (Mutual Info)
    mi = SelectKBest(score_func=mutual_info_classif, k=min(10, len(feature_names)))
    mi.fit(X_res, y_res)
    for f in df_X_res.columns[mi.get_support()]:
        selected['Method'].append('Information_Gain')
        selected['Feature'].append(f)

    # 5. CFS (Drop collinear > 0.85)
    corr_matrix = df_X_res.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > 0.85)]
    for f in [col for col in df_X_res.columns if col not in to_drop]:
        selected['Method'].append('CFS')
        selected['Feature'].append(f)

    df_sel = pd.DataFrame(selected)
    ranking = df_sel.groupby('Feature')['Method'].agg(
        Vote_Count='count',
        Methods=lambda x: ', '.join(sorted(x))
    ).sort_values(['Vote_Count', 'Feature'], ascending=[False, True])

    consensus_feats = ranking[ranking['Vote_Count'] >= min_votes].index.tolist()
    return ranking, consensus_feats


def bootstrap_metrics_ci(y_true, y_pred, y_prob, n_bootstraps=2000, seed=42):
    rng = np.random.RandomState(seed)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    def calc(yt, yp, ypr):
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        acc = accuracy_score(yt, yp)
        f1 = f1_score(yt, yp, zero_division=0)
        auc = roc_auc_score(yt, ypr)
        return acc, sens, spec, f1, auc

    point = calc(y_true, y_pred, y_prob)

    idx_pos = np.where(y_true == 1)[0]
    idx_neg = np.where(y_true == 0)[0]

    boot_scores = []
    for _ in range(n_bootstraps):
        b_pos = rng.choice(idx_pos, size=len(idx_pos), replace=True)
        b_neg = rng.choice(idx_neg, size=len(idx_neg), replace=True)
        b_idx = np.concatenate([b_pos, b_neg])
        boot_scores.append(calc(y_true[b_idx], y_pred[b_idx], y_prob[b_idx]))

    boot_scores = np.array(boot_scores)
    ci_low = np.percentile(boot_scores, 2.5, axis=0)
    ci_high = np.percentile(boot_scores, 97.5, axis=0)

    names = ['Accuracy', 'Sensitivity', 'Specificity', 'F1', 'AUC']
    out = {}
    for i, name in enumerate(names):
        out[name] = f"{point[i]:.3f} ({ci_low[i]:.3f}-{ci_high[i]:.3f})"
        out[f"{name}_raw"] = point[i]
    return out

def get_model_grids():
    return {
        'Naive Bayes': (
            GaussianNB(),
            {'clf__var_smoothing': [1e-9, 1e-7, 1e-5]}
        ),
        'Logistic Regression': (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {'clf__C': [0.01, 0.1, 1, 10]}
        ),
        'KNN': (
            KNeighborsClassifier(),
            {'clf__n_neighbors': [3, 5, 7, 9]}
        ),
        'MLP': (
            MLPClassifier(max_iter=500, random_state=RANDOM_STATE),
            {'clf__hidden_layer_sizes': [(32,), (64,)], 'clf__alpha': [0.001, 0.01]}
        ),
        'Random Forest': (
            RandomForestClassifier(random_state=RANDOM_STATE),
            {'clf__n_estimators': [100, 200], 'clf__max_depth': [3, 5, None]}
        ),
        'XGBoost': (
            XGBClassifier(eval_metric='logloss', random_state=RANDOM_STATE),
            {'clf__n_estimators': [50, 100], 'clf__max_depth': [3, 5], 'clf__learning_rate': [0.05, 0.1]}
        ),
        'LightGBM': (
            LGBMClassifier(verbose=-1, random_state=RANDOM_STATE),
            {'clf__n_estimators': [50, 100], 'clf__max_depth': [3, 5], 'clf__learning_rate': [0.05, 0.1]}
        )
    }

def evaluate_group(df_clean, y_col, group_label, genera_list, min_votes=3, exclude_genera=None):
    tag = "WITHOUT_Aneurinibacillus" if exclude_genera else "FULL"
    print(f"\n{'='*70}")
    print(f"RUNNING {group_label} [{tag}] | Consensus >= {min_votes} methods")
    print(f"{'='*70}")

    feats = [g for g in genera_list if (exclude_genera is None or g not in exclude_genera)]
    X = df_clean[feats].copy()
    y = df_clean[y_col].copy()

    # 1. Strict 90/10 Stratified Hold-out Split FIRST
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Discovery (90%) class counts: {y_train.value_counts().to_dict()} (n={len(y_train)})")
    print(f"Hold-out  (10%) class counts: {y_test.value_counts().to_dict()} (n={len(y_test)})")

    # 2. Consensus Feature Selection strictly on Discovery (90%)
    ranking_df, consensus_feats = run_consensus_feature_selection(X_train, y_train, min_votes=min_votes)
    ranking_df.to_csv(f"results_revised/{group_label}_{tag}_feature_ranking.csv", encoding='utf-8-sig')
    print(f"Consensus features selected (n={len(consensus_feats)}): {consensus_feats}")

    X_train_sel = X_train[consensus_feats]
    X_test_sel = X_test[consensus_feats]

    # 3. CV Model Selection & Hyperparameter Tuning strictly on Discovery (90%)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    roc_dict = {}
    best_cv_auc = -1
    selected_model_name = None

    for name, (clf, param_grid) in get_model_grids().items():
        pipe = ImbPipeline([
            ('scaler', StandardScaler()),
            ('smote', SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
            ('clf', clf)
        ])
        grid = GridSearchCV(pipe, param_grid, cv=cv, scoring='roc_auc', n_jobs=-1)
        grid.fit(X_train_sel, y_train)

        cv_auc_mean = grid.best_score_
        cv_auc_std = grid.cv_results_['std_test_score'][grid.best_index_]

        # Evaluate on unseen 10% Hold-out
        best_est = grid.best_estimator_
        y_pred = best_est.predict(X_test_sel)
        y_prob = best_est.predict_proba(X_test_sel)[:, 1]
        metrics = bootstrap_metrics_ci(y_test, y_pred, y_prob, n_bootstraps=2000, seed=RANDOM_STATE)

        # เก็บค่าไว้พล็อต ROC
        roc_dict[name] = {
            'y_true': y_test.values,
            'y_prob': y_prob,
            'auc_ci': metrics['AUC']
        }

        if cv_auc_mean > best_cv_auc:
            best_cv_auc = cv_auc_mean
            selected_model_name = name

        rows.append({
            'Model': name,
            'Discovery_CV_AUC': f"{cv_auc_mean:.3f} ± {cv_auc_std:.3f}",
            'Holdout_AUC (95% CI)': metrics['AUC'],
            'Holdout_Accuracy (95% CI)': metrics['Accuracy'],
            'Holdout_Sensitivity (95% CI)': metrics['Sensitivity'],
            'Holdout_Specificity (95% CI)': metrics['Specificity'],
            'Holdout_F1 (95% CI)': metrics['F1'],
            'Selected_by_CV': ''
        })

    res_df = pd.DataFrame(rows)
    res_df.loc[res_df['Model'] == selected_model_name, 'Selected_by_CV'] = 'SELECTED'
    res_df.to_csv(f"results_revised/{group_label}_{tag}_performance.csv", index=False, encoding='utf-8-sig')

    print(f"\n>>> Pre-specified Selected Model (Highest Discovery CV AUC): {selected_model_name}")
    display(res_df)
    return res_df, roc_dict, selected_model_name


CONSENSUS_MIN_VOTES = 3

res_A_full, roc_A_full, sel_A_full = evaluate_group(df_clean, 'y_group_A', 'Group_A', kept_genera, min_votes=CONSENSUS_MIN_VOTES)
res_A_no_aneu, roc_A_no_aneu, sel_A_no_aneu = evaluate_group(df_clean, 'y_group_A', 'Group_A', kept_genera, min_votes=CONSENSUS_MIN_VOTES, exclude_genera=['Aneurinibacillus'])

res_B_full, roc_B_full, sel_B_full = evaluate_group(df_clean, 'y_group_B', 'Group_B', kept_genera, min_votes=CONSENSUS_MIN_VOTES)
res_B_no_aneu, roc_B_no_aneu, sel_B_no_aneu = evaluate_group(df_clean, 'y_group_B', 'Group_B', kept_genera, min_votes=CONSENSUS_MIN_VOTES, exclude_genera=['Aneurinibacillus'])
