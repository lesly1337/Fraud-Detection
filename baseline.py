import os

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report, precision_recall_curve, average_precision_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import matplotlib.pyplot as plt
import seaborn as sns


transaction_cols = ['TransactionID', 'isFraud', 'TransactionAmt', 'ProductCD', 'card4']
identity_cols = ['TransactionID', 'DeviceType']

train_transaction = pd.read_csv(os.path.join('data', 'train_transaction.csv'), usecols=transaction_cols)
train_identity = pd.read_csv(os.path.join('data', 'train_identity.csv'), usecols=identity_cols)

print(f"Загружено транзакций: {train_transaction.shape[0]}")
print(f"Загружено записей identity: {train_identity.shape[0]}")

df = pd.merge(train_transaction, train_identity, on='TransactionID', how='left')

del train_transaction, train_identity

numeric_features = ['TransactionAmt']
categorical_features = ['ProductCD', 'card4', 'DeviceType']

X = df[numeric_features + categorical_features]
y = df['isFraud']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

final_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
])

final_pipeline.fit(X_train, y_train)

y_pred_proba = final_pipeline.predict_proba(X_test)[:, 1]
y_pred_class = final_pipeline.predict(X_test)

auc_score = roc_auc_score(y_test, y_pred_proba)

print(f"\nROC-AUC: {auc_score:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_class))

ap_score = average_precision_score(y_test, y_pred_proba)
print(f"Average Precision (PR-AUC): {ap_score:.4f}")

precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='cyan', lw=2, label=f'PR курва (avg. pr. = {ap_score:.2f})')

baseline_ratio = sum(y_test) / len(y_test)
plt.plot([0, 1], [baseline_ratio, baseline_ratio], linestyle='--', color='gray', label=f'Baseline ({baseline_ratio:.3f})')

plt.xlabel('Recall (Полнота - сколько фрода поймали)')
plt.ylabel('Precision (Точность - сколько из пойманного реально фрод)')
plt.title('PR курва')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.show()

preprocessor = final_pipeline.named_steps['preprocessor']
classifier = final_pipeline.named_steps['classifier']

cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)

all_feature_names = numeric_features + list(cat_feature_names)

importance_df = pd.DataFrame({
    'Feature': all_feature_names,
    'Coefficient': classifier.coef_[0]
})

importance_df['Abs_Coefficient'] = importance_df['Coefficient'].abs()
importance_df = importance_df.sort_values(by='Abs_Coefficient', ascending=False)

print("\nТоп-10 самых важных признаков для нашей модели:")
print(importance_df[['Feature', 'Coefficient']].head(10))

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (15, 5)

plt.subplot(1, 3, 1)
sns.countplot(x='isFraud', data=df, hue='isFraud', palette='Set2', legend=False)
plt.title('Дисбаланс классов (isFraud)')
plt.ylabel('Количество транзакций')

plt.subplot(1, 3, 2)
sns.kdeplot(np.log1p(df[df['isFraud'] == 0]['TransactionAmt']), label='Normal (0)', fill=True, color='blue', alpha=0.3)
sns.kdeplot(np.log1p(df[df['isFraud'] == 1]['TransactionAmt']), label='Fraud (1)', fill=True, color='red', alpha=0.3)
plt.title('Логарифм суммы транзакции')
plt.legend()

plt.subplot(1, 3, 3)
device_fraud = df.groupby('DeviceType')['isFraud'].mean() * 100
sns.barplot(x=device_fraud.index, y=device_fraud.values, hue=device_fraud.index, palette='pastel', legend=False)
plt.title('% фрода по типу устройства')
plt.ylabel('Процент (%)')

plt.tight_layout()
plt.show()