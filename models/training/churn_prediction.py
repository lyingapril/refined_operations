import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report,
                             roc_curve)
from imblearn.over_sampling import SMOTE
import joblib


# 设置中文字体（Windows系统用以下配置，Linux/macOS需替换为对应中文字体）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 支持中文的字体列表
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示异常的问题

# 加载数据并准备标签
def load_data_and_prepare_labels(features_path, behavior_path):
    """加载特征数据并定义流失用户标签"""
    # 加载特征数据
    features = pd.read_csv(
        features_path,
        encoding='utf-8',
        sep=',',
        on_bad_lines='skip',
        engine='python'
    )
    
    # 加载行为数据确定流失标签
    behavior_df = pd.read_csv(
        behavior_path,
        encoding='utf-8',
        sep=',',
        on_bad_lines='skip',
        engine='python'
    )

    behavior_df['浏览时间'] = pd.to_datetime(behavior_df['浏览时间'])
    
    # 确定参考日期和时间窗口
    reference_date = behavior_df['浏览时间'].max()
    churn_window = pd.Timedelta(days=30)  # 30天无活跃视为流失
    active_window = pd.Timedelta(days=90)  # 过去90天有过活跃
    
    # 计算每个用户最后活跃时间
    last_active = behavior_df.groupby('用户ID')['浏览时间'].max().reset_index()
    last_active['最后活跃距今天数'] = (reference_date - last_active['浏览时间']).dt.days
    
    # 定义流失标签：过去30天无活跃但过去90天有活跃
    last_active['流失标签'] = ((last_active['最后活跃距今天数'] > churn_window.days) &
                             (last_active['最后活跃距今天数'] <= active_window.days)).astype(int)
    
    # 合并特征和标签
    data = features.merge(last_active[['用户ID', '流失标签']], on='用户ID', how='left')
    # 没有行为记录的用户视为流失
    data['流失标签'] = data['流失标签'].fillna(1)
    
    print(f"数据样本量: {len(data)}")
    print(f"流失用户比例: {data['流失标签'].mean():.2%}")
    
    return data

# 数据预处理与划分
def preprocess_and_split(data):
    """数据预处理和划分训练集测试集"""
    # 分离特征和标签
    X = data.drop(['用户ID', '流失标签'], axis=1)
    y = data['流失标签']
    
    # 处理缺失值
    X = X.fillna(X.median())
    
    # 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 处理样本不平衡
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    print(f"训练集原始样本分布: 非流失={sum(y_train==0)}, 流失={sum(y_train==1)}")
    print(f"训练集重采样后分布: 非流失={sum(y_train_resampled==0)}, 流失={sum(y_train_resampled==1)}")
    
    return X_train_resampled, X_test, y_train_resampled, y_test, scaler, X.columns

# 模型训练与评估
def train_and_evaluate_model(X_train, X_test, y_train, y_test, feature_names):
    """训练模型并评估性能"""
    # 初始化模型
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    )
    
    # 训练模型
    model.fit(X_train, y_train)
    
    # 预测
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # 评估指标
    print("\n模型评估指标:")
    print(f"准确率: {accuracy_score(y_test, y_pred):.4f}")
    print(f"精确率: {precision_score(y_test, y_pred):.4f}")
    print(f"召回率: {recall_score(y_test, y_pred):.4f}")
    print(f"F1分数: {f1_score(y_test, y_pred):.4f}")
    print(f"AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
    
    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['非流失', '流失'], 
                yticklabels=['非流失', '流失'])
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('混淆矩阵')
    plt.savefig('confusion_matrix.png')
    
    # ROC曲线
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc_score(y_test, y_pred_proba):.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('假正例率')
    plt.ylabel('真正例率')
    plt.title('ROC曲线')
    plt.legend()
    plt.savefig('roc_curve.png')
    
    # 特征重要性
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(indices[:10])), importances[indices[:10]])
    plt.xticks(range(len(indices[:10])), [feature_names[i] for i in indices[:10]], rotation=90)
    plt.title('特征重要性（TOP 10）')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    
    print("\n分类报告:")
    print(classification_report(y_test, y_pred))
    
    return model

# 生成流失风险评分
def generate_risk_scores(model, scaler, features, feature_names):
    """生成用户流失风险评分"""
    # 提取特征
    X = features.drop(['用户ID', '流失标签'], axis=1)
    X = X.fillna(X.median())
    X_scaled = scaler.transform(X)
    
    # 预测流失概率
    churn_prob = model.predict_proba(X_scaled)[:, 1]
    
    # 生成结果
    risk_scores = pd.DataFrame({
        '用户ID': features['用户ID'],
        '流失概率': churn_prob,
        '风险等级': pd.cut(
            churn_prob, 
            bins=[0, 0.3, 0.7, 1.0],
            labels=['低', '中', '高']
        )
    })
    
    # 保存结果
    risk_scores.to_csv('churn_risk_scores.csv', index=False)
    print("\n流失风险评分已保存至churn_risk_scores.csv")
    
    return risk_scores

# 主函数
def main():
    # 加载数据并准备标签
    data = load_data_and_prepare_labels('./data/processed/user_features.csv', './data/raw/user_behavior.csv')
    
    # 数据预处理与划分
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_and_split(data)
    
    # 模型训练与评估
    model = train_and_evaluate_model(X_train, X_test, y_train, y_test, feature_names)
    
    # 生成流失风险评分
    risk_scores = generate_risk_scores(model, scaler, data, feature_names)
    
    # 保存模型和标准化器
    joblib.dump(model, 'churn_model.pkl')
    joblib.dump(scaler, 'churn_scaler.pkl')
    print("流失预警模型已保存")

if __name__ == "__main__":
    main()
