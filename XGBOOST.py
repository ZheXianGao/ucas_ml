import pandas as pd
import numpy as np
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.pipeline import Pipeline

# ==========================================
# 1. 数据加载与清洗 (保持一致性)
# ==========================================
try:
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
except FileNotFoundError:
    # 演示用
    df = pd.DataFrame()
    print("请确保文件存在")

# 列名与空值处理
if 'Monthly Charges' in df.columns:
    df.rename(columns={'Monthly Charges': 'MonthlyCharges'}, inplace=True)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
mask = df['TotalCharges'].isna()
df.loc[mask, 'TotalCharges'] = df.loc[mask, 'MonthlyCharges'] * df.loc[mask, 'tenure']

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df.drop(columns=['customerID'], inplace=True)

# ==========================================
# 2. 特征工程
# ==========================================
numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
categorical_features = [col for col in df.columns if col not in numeric_features + ['Churn']]

X = df.drop(columns=['Churn'])
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 计算正负样本比例，用于处理不平衡
# scale_pos_weight = 负样本总数 / 正样本总数
# 这相当于 XGBoost 版的 class_weight='balanced'
ratio = float(np.sum(y_train == 0)) / np.sum(y_train == 1)
print(f"计算得出的类别权重比 (scale_pos_weight): {ratio:.2f}")

# 预处理管道
# XGBoost 其实可以处理数值，不需要 StandardScaler，但必须 OneHot 编码类别
preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
    ])

# ==========================================
# 3. 模型训练 (XGBoost)
# ==========================================

# 关键参数解释：
# n_estimators: 树的数量，越多越强，但也越慢
# learning_rate: 学习率，越小越稳，通常配合大的 n_estimators
# max_depth: 每棵树的深度，Boosting 此时一般用浅树 (3-6)
# scale_pos_weight: 专治类别不平衡
xgb_model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    scale_pos_weight=ratio,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)

clf_xgb = Pipeline(steps=[('preprocessor', preprocessor),
                          ('classifier', xgb_model)])

print("\n开始训练 XGBoost 集成模型...")
clf_xgb.fit(X_train, y_train)

# ==========================================
# 4. 评估
# ==========================================
y_pred = clf_xgb.predict(X_test)
y_pred_proba = clf_xgb.predict_proba(X_test)[:, 1]

print("\n" + "="*30)
print("集成学习 (XGBoost) - 评估报告")
print("="*30)
print(f"Accuracy : {clf_xgb.score(X_test, y_test):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_pred_proba):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================================
# 5. 特征重要性 (XGBoost 自带更准的度量)
# ==========================================
# 提取特征名
ohe_feature_names = (clf_xgb.named_steps['preprocessor']
                     .named_transformers_['cat']
                     .get_feature_names_out(categorical_features))
all_features = numeric_features + list(ohe_feature_names)

# 获取特征重要性 (Feature Importances)
importances = clf_xgb.named_steps['classifier'].feature_importances_
feat_df = pd.DataFrame({'Feature': all_features, 'Importance': importances})
feat_df = feat_df.sort_values(by='Importance', ascending=False)

print("\nXGBoost 认为最重要的前10个特征:")
print(feat_df.head(10))