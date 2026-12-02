# Oral Temperature Prediction and Fever Classification

This project studies how infrared thermography measurements can predict oral
temperature and identify cases above a defined fever threshold. It compares
several machine learning models and examines how data quality and evaluation
choices affect the results.

The analysis includes two oral temperature measurements: Fast mode (`aveOralF`)
and Monitor mode (`aveOralM`). Each measurement is used for both regression and
binary classification. For classification, a temperature above 37.5°C is labelled
positive. This is the definition used in this analysis, rather than a universal
clinical definition.

[Open the analysis notebook](fever_prediction_repaired_colab_v3.ipynb)

## Research Questions

- How much can a suspicious measurement change model comparisons?
- Which models provide competitive predictions under a consistent evaluation procedure?
- Does target scaling improve TensorFlow MLP training under matched conditions?
- How well do decision thresholds selected from development data perform on the holdout?

## Dataset

The analysis uses the UCI Infrared Thermography Temperature dataset, containing
1,020 participants, 33 predictors and two oral temperature outcomes.

Predictors include thermal measurements, environmental conditions and demographic
categories. Subject identifiers and both oral temperature outcomes are excluded
from the model inputs.

The notebook downloads the data automatically and checks its SHA-256 checksum
against the reviewed snapshot.

- [UCI dataset](https://archive.ics.uci.edu/dataset/925/infrared+thermography+temperature+dataset)
- [Original data and citation information](https://physionet.org/content/face-oral-temp-data/1.0.0/)

## Why Data Checking Matters

Surprisingly, `Distance` contains two missing values, although the UCI metadata
reports no missing values. Another participant has a recorded distance of 79,
which is inconsistent with the measurement setting.

The main analysis treats invalid distances as missing and learns replacement
medians from training data only. A sensitivity experiment compares three policies:

1. Keep the recorded value.
2. Treat the invalid value as missing.
3. Assume that 79 should be 0.79.

The third policy is a possible explanation, not a confirmed correction.
Keeping 79 substantially increases validation error for some linear and neural
network models. The raw dataset is preserved.

## Models and Evaluation

The model comparison includes simple baselines, linear models, polynomial
regression, KNN, SVM, decision trees, Random Forest, boosting methods and
TensorFlow MLPs. These families provide different levels of flexibility and
different ways of learning relationships from tabular data.

A common split assigns 816 subjects to development and 204 to the holdout.
Development cross-validation is used for model comparison and parameter search.
Imputation and scaling are learned within the relevant training folds.

OLS feature selection is also repeated within training folds. One limitation
remains: its reference categories are chosen from development-wide predictor
counts. The notebook explains this choice and its implications.

Regression models are compared using validation RMSE. Classification models use
an inner cross-validation procedure to select decision thresholds and outer
folds to evaluate F1. Holdout labels are not used to tune thresholds.

A one-standard-error rule favours a simpler candidate when its score is within
the stated tolerance of the best development score. This is a practical selection
rule, not a statistical proof that models are equivalent.

## Main Results

The following results come from the saved full run and use 204 holdout subjects.

| Task | Selected model | Holdout result |
|---|---|---|
| Fast temperature regression | Polynomial Ridge | RMSE 0.214°C; MAE 0.153°C |
| Monitor temperature regression | Polynomial Ridge | RMSE 0.238°C; MAE 0.179°C |
| Fast fever classification | Logistic Regression | F1 0.667; recall 0.727 |
| Monitor fever classification | Logistic Regression | F1 0.780; recall 0.727 |

The Fast classifier detects eight of 11 positive cases, misses three and produces
five false positives. The Monitor classifier detects 16 of 22 positive cases,
misses six and produces three false positives.

These are the models selected by the declared procedure. They do not have the
highest score in every development comparison.

## TensorFlow Experiments

The notebook retains MLP experiments using all features, selected features,
and selected features with regularisation and early stopping.

A separate paired experiment compares raw and standardised temperature targets.
It uses matching data splits, network settings and random seeds, without
regularisation or early stopping.

Target scaling reduces validation RMSE for both targets across all three seeds
at 100 and 300 epochs. This supports scaling under the tested conditions.
However, it does not establish that lack of scaling was the main cause of the
earlier MLP performance. Training duration and other modelling choices also matter.

## Running the Notebook

1. Open the notebook in VS Code and select a connected Colab runtime.
2. Run the installation cell.
3. Restart the kernel if requested after installation.
4. Run the remaining cells in order.
5. Save the executed notebook and download the generated results archive before
   the runtime is removed.

TensorFlow is expected to be available in the Colab environment. The notebook
contains its helper functions and does not require a separate local Python module.

`RUN_PROFILE = "full"` runs the complete experiments, including the
324-combination XGBoost regression grid for each target. Repeated TensorFlow
training and threshold selection make this a lengthy run.

`RUN_PROFILE = "smoke"` uses smaller budgets to check the workflow.
Smoke scores should not be reported as research results.

Saved outputs can be read without rerunning the models. Version 3 expands the
Markdown explanations while preserving the code and outputs from version 2.

## Limitations

The holdout contains only 11 Fast-positive and 22 Monitor-positive cases.
The approximate 95% bootstrap intervals for F1 are 0.400–0.857 and 0.605–0.905,
respectively. These intervals condition on the fitted models and do not include
uncertainty from repeating model selection.

Earlier analyses already examined this dataset and its holdout results.
The current evaluation is therefore a retrospective check, not independent
external validation. Search scores may also be optimistic after selecting
the best settings.

The results depend on the tested models, settings and search budgets.
They support further investigation, but do not establish readiness for clinical
use. New data would be needed to assess performance under different conditions.

## Main Reference

Wang et al. (2022). *Infrared Thermography for Measuring Elevated Body Temperature:
Clinical Accuracy, Calibration, and Evaluation*. Sensors, 22, 215.

https://doi.org/10.3390/s22010215
