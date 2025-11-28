import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import Pipeline

# ==========================================
# 1. 数据加载与预处理 (与逻辑回归保持一致)
# ==========================================
try:
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
except FileNotFoundError:
    print("文件未找到")

# 列名修正与数值清洗
if 'Monthly Charges' in df.columns:
    df.rename(columns={'Monthly Charges': 'MonthlyCharges'}, inplace=True)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
mask = df['TotalCharges'].isna()
df.loc[mask, 'TotalCharges'] = df.loc[mask, 'MonthlyCharges'] * df.loc[mask, 'tenure']

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df.drop(columns=['customerID'], inplace=True)

# ==========================================
# 2. 特征工程 (决策树不需要标准化，只需要编码)
# ==========================================
# 依然保留 TotalCharges, tenure 等数值列，但不做 StandardScaler
numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
categorical_features = [col for col in df.columns if col not in numeric_features + ['Churn']]

X = df.drop(columns=['Churn'])
y = df['Churn']

# 保持随机种子一致，确保对比公平
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 预处理管道
preprocessor = ColumnTransformer(
    transformers=[
        # 决策树不需要缩放数值特征，直接透传 (passthrough)
        ('num', 'passthrough', numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
    ])

# ==========================================
# 3. 模型训练 (Decision Tree)
# ==========================================

# max_depth=5: 限制树的深度，防止过拟合，同时方便画图展示
# min_samples_leaf=20: 确保每个叶子节点至少有20个样本，增加鲁棒性
dt_model = DecisionTreeClassifier(max_depth=5,
                                  min_samples_leaf=20,
                                  class_weight='balanced', # 同样处理不平衡
                                  random_state=42)

clf_dt = Pipeline(steps=[('preprocessor', preprocessor),
                         ('classifier', dt_model)])

print("开始训练决策树...")
clf_dt.fit(X_train, y_train)

# ==========================================
# 4. 评估
# ==========================================
y_pred = clf_dt.predict(X_test)
y_pred_proba = clf_dt.predict_proba(X_test)[:, 1]

print("\n" + "="*30)
print("决策树 (Depth=5) - 评估报告")
print("="*30)
print(f"Accuracy : {clf_dt.score(X_test, y_test):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_pred_proba):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================================
# 5. 可视化决策规则 (文本形式)
# ==========================================
# 为了看清树是怎么做判断的，我们提取特征名并打印顶部规则
ohe_feature_names = (clf_dt.named_steps['preprocessor']
                     .named_transformers_['cat']
                     .get_feature_names_out(categorical_features))
all_features = numeric_features + list(ohe_feature_names)

from sklearn.tree import export_text
tree_rules = export_text(clf_dt.named_steps['classifier'], feature_names=all_features, max_depth=2)
print("\n决策树规则摘要 (Top 2 Layers):")
print(tree_rules)

# 如果你想保存树的图片，取消下面注释
# plt.figure(figsize=(20,10))
# plot_tree(clf_dt.named_steps['classifier'], feature_names=all_features, filled=True, rounded=True, fontsize=10)
# plt.savefig('tree_visualization.png')
# print("决策树图片已保存为 tree_visualization.png")