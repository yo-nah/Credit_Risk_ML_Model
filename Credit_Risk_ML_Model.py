import pandas as pd
import numpy as np

dataframe = pd.read_csv(r"Loan_default.csv")
dataframe = dataframe.drop(columns=['LoanID'], errors='ignore')

## Changing Y/N to binary 1/0
binary_cols = ['HasMortgage','HasDependents','HasCoSigner']
for col in binary_cols:
    dataframe[col] = dataframe[col].map({'Yes': 1,'No': 0})

## Making education ordinal    
education_mapping = {
    'High School':0,
    'Bachelor\'s':1,
    'Master\'s':2,
    'PhD':3
}

dataframe['Education']= dataframe['Education'].map(education_mapping)


## Making other nominal columns into "one-hot" dummy variables
nominal_cols = ['MaritalStatus', 'EmploymentType', 'LoanPurpose']
dataframe = pd.get_dummies(dataframe, columns=nominal_cols, drop_first=True, dtype=int)


## Seperating variables
x = dataframe.drop(columns=['Default'], errors='ignore')
y = dataframe['Default']

## Adding features to optimize the model
# Loan-to-Income Ratio (LTI)
x['LTI_Ratio'] = x['LoanAmount'] / (x['Income'] + 1)

## Seperate observations 80%/20% split for out-of-sample testing
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
    stratify=y
    )


## Scale features via z-transformation
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train_scaled= scaler.fit_transform(x_train)
x_test_scaled= scaler.transform(x_test)
## We use the mean and standard deviation learned from the training set to 
## scale the test set (why there isn't 'fit_'); otherwise it will be contaminated


## Logistic Regression is the standard form since it is simple, stable, and interpretable
from sklearn.linear_model import LogisticRegression
#model = LogisticRegression(max_iter=1000, random_state=42)
#model.fit(x_train_scaled, y_train)

## Using balanced weights will increase the penalty for missing a default, hopefully improving optimization
model_balanced = LogisticRegression(
    class_weight='balanced', 
    max_iter=1000, 
    random_state=42)
model_balanced.fit(x_train_scaled, y_train)



## Test on out-of-sample data
#y_pred = model.predict(x_test_scaled)
y_pred = model_balanced.predict(x_test_scaled)
## Generates a binary array of hard decisions (1 for predicted default, 0 for non-default)
## using a standard 50% probability threshold.
#y_prob = model.predict_proba(x_test_scaled)[:, 1]
y_prob = model_balanced.predict_proba(x_test_scaled)[:, 1]
## Returns the actual calculated Probability of Default (PD) as a decimal between
## 0.0 and 1.0 for each borrower.




## Evaluating Performance

from sklearn.metrics import confusion_matrix, classification_report

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
## 129 Good Loans wrongly flagged, 5,732 Bad Loans missed, 199 Defaults caught early...
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
## This model poorly predicts who will default (precision 0.61), and catches very few of those who
## actually default later (recall 0.03)


from sklearn.metrics import roc_auc_score

auc_score = roc_auc_score(y_test, y_prob)
gini_score = 2 * auc_score - 1
print(f"ROC-AUC Score: {auc_score:.4f}")
## = 0.7531; "Acceptable descrimination power for retail credit"... 0.8+ is "Strong performance"
## This means there is a ~75% chance it will assign a higher risk score to a defaulting borrower 
## than to a non-defaulting borrower
print(f"Gini Coefficient: {gini_score:.4f}")

## Because scikit-learn defaults to a 50% probability threshold (predict()), if a borrower
## has a 30% default risk (nearly triple the portfolio baseline of 11.6%) the default threshold
## still labels them "Safe." In real-world credit risk and model validation, we adjust the
## decision threshold (e.g., flagging anyone with a Probability of Default >15%) to catch
## more defaults based on the bank's risk tolerance.





#======If using the basic model, add this custom threshold=======#

## Changing the default probability cutoff from 50% to 15%:
custom_threshold = 0.15
y_pred_custom = (y_prob >= custom_threshold).astype(int)

from sklearn.metrics import classification_report
print(f"Classification Report (Threshold = {custom_threshold}):")
print(classification_report(y_test, y_pred_custom))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_custom))






##===== This particular dataset seems to perform better with Logistic Regression than with
## tree type models like Random Forest Classifier and XGBoost===============================##


##== Using Non-Linear Model and Random Forest Classifier ==##
## Unlike Logistic Regression, a Random Forest automatically captures non-linear relationships
## and complex interactions between features without needing interaction terms

from sklearn.ensemble import RandomForestClassifier

# Initialize and train Random Forest
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(x_train, y_train)
# Generate probability predictions
rf_y_prob = rf_model.predict_proba(x_test)[:, 1]
# Evaluate ROC-AUC
rf_auc = roc_auc_score(y_test, rf_y_prob)
print(f"Random Forest ROC-AUC Score: {rf_auc:.4f}")

## Examine coefficients to ensure they make economical sense
# Match feature names to their learned logistic regression coefficients
coefs = pd.DataFrame({
    'Feature': x.columns,
    #'Coefficient': model.coef_[0]
    'Coefficient': model_balanced.coef_[0]
}).sort_values(by='Coefficient', ascending=False)

print(coefs)


rand_forest = pd.DataFrame({
    'Feature': x.columns,
    'Importance': rf_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print(rand_forest)



##== Using XGBoost instead of Random Forest to improve probability distrubutions ==##
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    eval_metric='logloss',
    random_state=42
)

xgb_model.fit(x_train, y_train)

xgb_y_prob = xgb_model.predict_proba(x_test)[:, 1]

xgb_auc = roc_auc_score(y_test, xgb_y_prob)
print(f"XGBoost ROC-AUC Score: {xgb_auc:.4f}")



