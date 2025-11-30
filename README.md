# Loan-Payback-Prediction
This project conducts multiple experiments in predicting loan payback from the Kaggle's Playground Series. 

## 1. Data Preparation

+ Loads train/test data from the competition directory

+ Removes unnecessary identifiers

+ Merges train + test for consistent feature engineering

+ Handles missing values for numeric and categorical features

## 2. Feature Engineering

The script creates several predictive features, including:

+ LTI (loan-to-income ratio)

+ Income-to-loan ratio

+ Monthly income estimate

+ Credit score binning

+ Group-level statistics (e.g., mean income by grade)

## 3. K-Fold Target Encoding

+ Custom implementation of a KFoldTargetEncoder

+ Applies encoding only to selected categorical variables

+ Prevents leakage by computing fold-based means

+ Stores mappings for test data

## 4. Categorical Encoding for Models

+ CatBoost uses raw categorical columns

+ XGBoost & LightGBM use OrdinalEncoder

## Expriment 1: 
This experiment implements a full machine-learning pipeline to predict loan repayment probability using a blended ensemble of XGBoost, LightGBM, and CatBoost by:

### Method: 
+ Trains 3 models using Stratified K-Fold (N=10).

+ Tracks out-of-fold predictions for blending.

+ Uses Nelder-Mead optimization to find the best blend weights.

+ Applies softmax normalization.

+ Maximizes AUC on the OOF predictions.

### Result: 
LGB Only provides the best result, with:
  Weights: XGB=0.000, LGB=1.000, CAT=0.000
  OOF AUC: 0.92195

### Feature Importance:
Based on the result, some features explorations are conducted to improve feature engineering. The explorations include:
+ Feature Importance Ranking 
+ Ablation Check
+ Pearson's Correlation
+ Greedy Feature Selection
=> Result shows that: marital_status, gender, interest_rate, loan_purpose, education_level can hurt the performance. 

## Experiment 2:
## Method:
+ Only LightGBM is trained.
+ Apply residual boosting via XGBoost.
+ Remove the listed hurt features.
+ Modify categorical encoding accordingly.

### Result: 
LightGBM OOF AUC: 0.92306
Combined OOF AUC (with residual boosting):  0.92235
Improvement:         -0.00072 (-0.072%)
=> LightGBM only provides the best result, with marital_status and loan_purpose removed.

## Experiment 3: 
## Method:
+ Blend Neural Network with LightGBM

### Result:
NN OOF AUC: 0.91162
Blended AUC: 0.92264

## Experiment 4:
### Method:
+ Base Models: LightGBM (gradient boosting)

+ Extra Trees Classifier (high-variance, randomized trees)

+ Ridge Logistic Regression (linear model with L2 regularization)

+ Meta-Model: Logistic Regression trained on OOF predictions from the base models

=> All model training uses K-Fold cross-validation, ensuring unbiased OOF predictions for stacking

### Result: 
LightGBM OOF AUC:     0.92306

Extra Trees OOF AUC:  0.90342

Ridge OOF AUC:        0.89116

Stacked Model AUC:    0.92267

Improvement:          -0.00039

Meta-model learned weights:
  LightGBM:     6.2609

  Extra Trees:  1.5277

  Ridge:        -0.3945

  Intercept:    -4.0701

## Experiment 5:
### Method: LightGBM Dart Variation
DART is a variant of boosting that applies dropout to decision trees.
Instead of always adding every new tree to the model, DART randomly drops existing trees during training,which:

+ reduces overfitting,

+ encourages model diversity,

+ creates more robust generalization.

A standard K-Fold cross-validation loop is used to generate:

+ OOF probabilities: oof_dart

+ Test predictions: test_dart

+ All folds report AUC, and a final out-of-fold AUC is computed

+ Blending after training both models
### Result: 
BLENDING GBDT + DART:

LightGBM GBDT AUC:  0.92306

LightGBM DART AUC:  0.92104

Blended AUC:        0.92262

✓ GBDT alone is best




