import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, classification_report
from xgboost import XGBClassifier
import shap
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('hospital_readmission.csv')

print("=== DATASET OVERVIEW ===")
print(df.shape)
print(df.dtypes)
print(df.isnull().sum())
print(df['readmitted_30days'].value_counts())

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Exploratory Data Analysis', fontsize=16)

axes[0, 0].hist(df['age'], bins=20, color='steelblue', edgecolor='black')
axes[0, 0].set_title('Age Distribution')
axes[0, 0].set_xlabel('Age')

axes[0, 1].hist(df['time_in_hospital'], bins=15, color='coral', edgecolor='black')
axes[0, 1].set_title('Time in Hospital')
axes[0, 1].set_xlabel('Days')

readmit_counts = df['readmitted_30days'].value_counts()
axes[0, 2].bar(['Not Readmitted', 'Readmitted'], readmit_counts.values, color=['green', 'red'])
axes[0, 2].set_title('Readmission Distribution')

axes[1, 0].boxplot([df[df['readmitted_30days'] == 0]['age'],
                    df[df['readmitted_30days'] == 1]['age']])
axes[1, 0].set_xticklabels(['Not Readmitted', 'Readmitted'])
axes[1, 0].set_title('Age vs Readmission')

axes[1, 1].boxplot([df[df['readmitted_30days'] == 0]['num_diagnoses'],
                    df[df['readmitted_30days'] == 1]['num_diagnoses']])
axes[1, 1].set_xticklabels(['Not Readmitted', 'Readmitted'])
axes[1, 1].set_title('Diagnoses vs Readmission')

corr = df.corr()['readmitted_30days'].drop('readmitted_30days').sort_values()
axes[1, 2].barh(corr.index, corr.values, color='purple')
axes[1, 2].set_title('Feature Correlation with Readmission')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("EDA plots saved.")

X = df.drop('readmitted_30days', axis=1)
y = df['readmitted_30days']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                      use_label_encoder=False, eval_metric='logloss', random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

roc_auc = roc_auc_score(y_test, y_prob)
print(f"\n=== MODEL PERFORMANCE ===")
print(f"ROC-AUC Score: {roc_auc:.4f}")
print(classification_report(y_test, y_pred))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
axes[0].plot([0, 1], [0, 1], color='navy', linestyle='--')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC Curve')
axes[0].legend()

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
            xticklabels=['Not Readmitted', 'Readmitted'],
            yticklabels=['Not Readmitted', 'Readmitted'])
axes[1].set_title('Confusion Matrix')
axes[1].set_ylabel('Actual')
axes[1].set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('model_performance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Model performance plots saved.")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_scaled)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, plot_type='bar', show=False)
plt.title('SHAP Feature Importance')
plt.tight_layout()
plt.savefig('shap_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test, show=False)
plt.title('SHAP Summary Plot')
plt.tight_layout()
plt.savefig('shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("SHAP plots saved.")

def stratify_risk(prob):
    if prob < 0.3:
        return 'Low Risk'
    elif prob < 0.6:
        return 'Medium Risk'
    else:
        return 'High Risk'

results = X_test.copy()
results['readmission_probability'] = y_prob
results['actual'] = y_test.values
results['risk_category'] = results['readmission_probability'].apply(stratify_risk)

print("\n=== RISK STRATIFICATION ===")
print(results['risk_category'].value_counts())

risk_colors = {'Low Risk': 'green', 'Medium Risk': 'orange', 'High Risk': 'red'}
plt.figure(figsize=(8, 5))
risk_counts = results['risk_category'].value_counts()
bars = plt.bar(risk_counts.index, risk_counts.values,
               color=[risk_colors[r] for r in risk_counts.index])
plt.title('Patient Risk Stratification')
plt.xlabel('Risk Category')
plt.ylabel('Number of Patients')
for bar, val in zip(bars, risk_counts.values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
             str(val), ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('risk_stratification.png', dpi=150, bbox_inches='tight')
plt.close()
print("Risk stratification plot saved.")

results.to_csv('predictions_output.csv', index=False)
print("\nPredictions saved to predictions_output.csv")

print("\n=== SAMPLE PREDICTIONS ===")
print(results[['age', 'num_diagnoses', 'time_in_hospital',
               'readmission_probability', 'risk_category', 'actual']].head(10).to_string())
