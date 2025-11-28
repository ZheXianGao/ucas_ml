import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline

# ==========================================
# 1. 数据加载与预处理
# ==========================================

# 读取数据
# 确保 CSV 文件头部的列名是 'MonthlyCharges' 而不是 'Monthly Charges'
try:
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    print("数据加载成功！")
except FileNotFoundError:
    print("错误：未找到文件，请确保 CSV 文件在当前目录下。")
    # 仅用于演示防报错，实际运行时请注释
    # df = pd.DataFrame({'TotalCharges': [' '], 'tenure': [0], 'MonthlyCharges': [0], 'Churn': ['No']})

# 【修正点 1】列名拼写检查与修正
# 很多版本的该数据集 'MonthlyCharges' 确实没有空格，但为了防止报错，我们做个保险
if 'Monthly Charges' in df.columns:
    df.rename(columns={'Monthly Charges': 'MonthlyCharges'}, inplace=True)

# 【修正点 2】更严谨的 TotalCharges 处理逻辑
# 先强制转数字，无法转换的（空格）变成 NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# 查找缺失值的行
mask = df['TotalCharges'].isna()
# 使用逻辑：TotalCharges ≈ MonthlyCharges * tenure 进行填充
# 对于 tenure=0 的新用户，计算结果自然为 0，这比直接 fillna(0) 更具通用性
df.loc[mask, 'TotalCharges'] = df.loc[mask, 'MonthlyCharges'] * df.loc[mask, 'tenure']

# 标签编码
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 删除无用列
df.drop(columns=['customerID'], inplace=True)

# ==========================================
# 2. 特征工程 (Feature Engineering)
# ==========================================

# 【修正点 3】重新划分数值与类别特征
# SeniorCitizen (0/1) 作为二元指示变量，放入数值组进行标准化更简洁
# MonthlyCharges (无空格)
numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']

# 类别型特征：自动排除数值特征和目标列
categorical_features = [col for col in df.columns if col not in numeric_features + ['Churn']]

print(f"数值特征组: {numeric_features}")
print(f"类别特征组 ({len(categorical_features)}个): {categorical_features}")

# 划分 X, y
X = df.drop(columns=['Churn'])
y = df['Churn']

# 划分训练/测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 构建预处理管道
# 逻辑回归必须标准化 (StandardScaler)
preprocessor = ColumnTransformer(
    transformers=[
        # 顺序很重要：先 'num' 后 'cat'，后续提取特征名时要对应
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
    ])

# ==========================================
# 3. 模型训练
# ==========================================

# 实例化模型
# solver='liblinear' 对小数据集(几千行)通常效果不错，也可以用默认的 'lbfgs'
model = LogisticRegression(max_iter=1000,
                           class_weight='balanced',
                           solver='liblinear',
                           random_state=42)

clf = Pipeline(steps=[('preprocessor', preprocessor),
                      ('classifier', model)])

print("\n开始训练逻辑回归模型...")
clf.fit(X_train, y_train)

# ==========================================
# 4. 评估与解释
# ==========================================

y_pred = clf.predict(X_test)
y_pred_proba = clf.predict_proba(X_test)[:, 1]

print("\n" + "="*30)
print("逻辑回归 - 修正版评估")
print("="*30)
print(f"Accuracy : {clf.score(X_test, y_test):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_pred_proba):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================================
# 5. 特征系数提取与对齐
# ==========================================

# 1. 获取 One-Hot 后的特征名
ohe_feature_names = (clf.named_steps['preprocessor']
                     .named_transformers_['cat']
                     .get_feature_names_out(categorical_features))

# 2. 拼接所有特征名 (顺序必须与 ColumnTransformer 中的 transformers 列表一致: num + cat)
all_features = numeric_features + list(ohe_feature_names)

# 3. 获取模型系数
coefficients = clf.named_steps['classifier'].coef_[0]

# 4. 组合成 DataFrame
coef_df = pd.DataFrame({'Feature': all_features, 'Coefficient': coefficients})
coef_df['Abs_Coefficient'] = coef_df['Coefficient'].abs()
coef_df = coef_df.sort_values(by='Abs_Coefficient', ascending=False)

print("\nTop 10 最具影响力的特征:")
print(coef_df[['Feature', 'Coefficient']].head(10))