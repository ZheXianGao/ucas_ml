import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_curve, roc_auc_score, accuracy_score, recall_score, \
    precision_score, f1_score

plt.style.use('seaborn-v0_8')
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ==========================================
# 1. 数据准备
# ==========================================
print("正在加载与预处理数据...")
try:
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
except FileNotFoundError:
    print("错误：未找到文件，请确保 CSV 文件在当前目录下。")
    exit()

# 修正列名与 TotalCharges 填充逻辑
if 'Monthly Charges' in df.columns:
    df.rename(columns={'Monthly Charges': 'MonthlyCharges'}, inplace=True)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
mask = df['TotalCharges'].isna()
df.loc[mask, 'TotalCharges'] = df.loc[mask, 'MonthlyCharges'] * df.loc[mask, 'tenure']

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df.drop(columns=['customerID'], inplace=True)

# 特征划分
numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
categorical_features = [col for col in df.columns if col not in numeric_features + ['Churn']]

X = df.drop(columns=['Churn'])
y = df['Churn']

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"训练集大小: {X_train.shape}, 测试集大小: {X_test.shape}")

# ==========================================
# 2. 定义模型管道
# ==========================================

# 预处理1：逻辑回归专用 (含标准化)
preprocessor_lr = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
    ])

# 预处理2：树模型专用 (不含标准化)
preprocessor_tree = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
    ])

# 模型 1: Logistic Regression
pipe_lr = Pipeline([
    ('preprocessor', preprocessor_lr),
    ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear', random_state=42))
])

# 模型 2: Decision Tree
pipe_dt = Pipeline([
    ('preprocessor', preprocessor_tree),
    ('classifier', DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, class_weight='balanced', random_state=42))
])

# 模型 3: XGBoost
ratio = float(np.sum(y_train == 0)) / np.sum(y_train == 1)
pipe_xgb = Pipeline([
    ('preprocessor', preprocessor_tree),
    ('classifier', XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=4,
                                 scale_pos_weight=ratio, eval_metric='logloss', use_label_encoder=False,
                                 random_state=42))
])

models = {
    "Logistic Regression": pipe_lr,
    "Decision Tree": pipe_dt,
    "XGBoost": pipe_xgb
}

# ==========================================
# 3. 训练与评估循环
# ==========================================
results_df = pd.DataFrame(columns=['Method', 'Accuracy', 'Recall (1)', 'Precision (1)', 'F1 (1)', 'AUC'])
plt.figure(figsize=(10, 8))

print("\n开始训练与评估...")

for name, model in models.items():
    # 训练
    model.fit(X_train, y_train)

    # 预测
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # 计算指标
    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    # 存入表格
    new_row = pd.DataFrame([{
        'Method': name, 'Accuracy': acc, 'Recall (1)': rec,
        'Precision (1)': prec, 'F1 (1)': f1, 'AUC': auc
    }])
    results_df = pd.concat([results_df, new_row], ignore_index=True)

    # 绘制 ROC 曲线
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.4f})', linewidth=2)

# ==========================================
# 4. 输出结果与绘图
# ==========================================

# 4.1 打印对比表
print("\n=== 性能对比表 ===")
print(results_df.round(4))

# 4.2 设置 ROC 曲线图样式
plt.plot([0, 1], [0, 1], 'k--', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend(loc='lower right')
plt.grid(True)
plt.savefig('ROC_Curve_Comparison.png')  # 保存图片
print("\nROC 曲线已保存为 'ROC_Curve_Comparison.png'")
# plt.show()

# 4.3 绘制特征重要性 (仅针对 XGBoost)
print("\n正在生成特征重要性图...")
xgb_model = models['XGBoost'].named_steps['classifier']
preprocessor = models['XGBoost'].named_steps['preprocessor']
ohe_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
feature_names = numeric_features + list(ohe_names)

importances = xgb_model.feature_importances_
feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_df = feat_df.sort_values(by='Importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feat_df, palette='viridis')
plt.title('Top 10 Feature Importance (XGBoost)')
plt.tight_layout()
plt.savefig('Feature_Importance.png')  # 保存图片
print("特征重要性图已保存为 'Feature_Importance.png'")
# plt.show()

print("\n实验结束！")