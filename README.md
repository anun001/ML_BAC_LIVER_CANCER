# Microbiome-Based Liver Cancer Stage Classification

This repository contains a machine learning pipeline for classifying liver hepatocellular carcinoma (LIHC) tumor stage groups using bacterial genus-level expression data.

The workflow includes:

- TCGA LIHC sample and metadata integration
- Primary tumor sample filtering
- AJCC pathological stage grouping
- In silico decontamination
- Consensus-based feature selection
- SMOTE-based class balancing
- Hyperparameter tuning using stratified cross-validation
- Evaluation using an independent hold-out test set
- Bootstrap-based 95% confidence intervals
- Comparison of seven machine learning models
- Sensitivity analysis excluding `Aneurinibacillus`

---

## Project Overview

The analysis uses bacterial genus-level expression data and clinical metadata from LIHC samples.

Two binary classification tasks are evaluated:

### Group A

| Class | AJCC Stage |
|---|---|
| 0 | Stage I |
| 1 | Stages II–IV |

### Group B

| Class | AJCC Stage |
|---|---|
| 0 | Stages I–II |
| 1 | Stages III–IV |

Each classification task is evaluated under two conditions:

1. **FULL**: All retained bacterial genera
2. **WITHOUT_Aneurinibacillus**: Excluding `Aneurinibacillus`

This results in four experimental settings:

- Group A – Full feature set
- Group A – Without `Aneurinibacillus`
- Group B – Full feature set
- Group B – Without `Aneurinibacillus`
