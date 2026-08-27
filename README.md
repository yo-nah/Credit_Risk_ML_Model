Credit Risk Classification & Loan Default Prediction

This machine learning project evaluates retail credit risk by predicting loan defaults using Logistic Regression, Random Forest, and XGBoost classifiers. 


Preprocesses a loan default dataset by mapping ordinal education variables, converting binary text to 1/0, and creating one-hot dummy variables for nominal features.

Engineers a customized Loan-to-Income (LTI) ratio feature to optimize model predictive power.

Splits observations into an 80/20 train-test structure and scales features via z-transformation to prevent data leakage.

Trains a balanced-weight Logistic Regression model, a Random Forest Classifier capturing non-linear relationships, and an XGBoost model optimized for logloss.

Evaluates classification performance utilizing Confusion Matrices, Classification Reports, ROC-AUC scores, and Gini Coefficients.

Adjusts the standard default probability cutoff to a custom 15% threshold to better align with real-world institutional risk tolerance.
