import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 支持中文的字体列表
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示异常的问题
# 加载特征数据
def load_features():
    """加载预处理后的特征数据"""
    features = pd.read_csv(
        './data/raw/user_behavior.csv',
        encoding='utf-8',  # 支持带BOM的UTF-8文件（记事本保存的UTF-8常带BOM）
        sep=',',               # 明确指定逗号为分隔符
        on_bad_lines='skip',   # 兜底：跳过意外错误行
        engine='python'        # 用Python引擎解析（比C引擎兼容性更强）
    )
    # 选择RFM核心特征进行聚类
    rfm_features = features[['用户ID', '近3个月消费金额', '近3个月购买频次', '近1次购买时间距今天数']]
    return features, rfm_features

# 数据标准化
def scale_features(rfm_features):
    """标准化RFM特征"""
    scaler = StandardScaler()
    # 排除用户ID，对其他特征标准化
    scaled_data = scaler.fit_transform(rfm_features.drop('用户ID', axis=1))
    # 转换为DataFrame并保留用户ID
    scaled_df = pd.DataFrame(scaled_data, columns=['R_scaled', 'F_scaled', 'M_scaled'])
    scaled_df['用户ID'] = rfm_features['用户ID'].values
    return scaled_df, scaler

# 确定最佳K值
def find_optimal_k(scaled_df):
    """
    计算最优聚类数K（限制K≤样本数-1）
    scaled_df: 标准化后的特征数据（行=用户，列=特征）
    """
    n_samples = scaled_df.shape[0]  # 获取样本数（当前是6）
    max_k = min(10, n_samples - 1)  # K最大为“10”或“样本数-1”（取较小值，避免超范围）
    if max_k < 2:
        raise ValueError(f"样本数不足，至少需要2个样本才能聚类（当前样本数：{n_samples}）")
    
    wcss = []  # 簇内平方和（用于肘部法则）
    silhouette_scores = []  # 轮廓系数（用于评估聚类效果）
    k_range = range(2, max_k + 1)  # K的范围：2 ~ max_k（当前是2~5）
    
    print(f"开始计算K={k_range}的聚类指标（样本数：{n_samples}）")
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)  # n_init=10（避免警告）
        cluster_labels = kmeans.fit_predict(scaled_df)
        
        # 计算簇内平方和
        wcss.append(kmeans.inertia_)
        # 计算轮廓系数
        silhouette_avg = silhouette_score(scaled_df, cluster_labels)
        silhouette_scores.append(silhouette_avg)
        
        print(f"K={k}: 簇内平方和={kmeans.inertia_:.2f}, 轮廓系数={silhouette_avg:.4f}")
    
    # 可视化肘部法则（可选，帮助确定最优K）
    plt.figure(figsize=(12, 4))
    # 左图：肘部法则
    plt.subplot(1, 2, 1)
    plt.plot(k_range, wcss, 'bo-')
    plt.xlabel('聚类数量K')
    plt.ylabel('簇内平方和（WCSS）')
    plt.title('肘部法则确定最优K')
    # 右图：轮廓系数
    plt.subplot(1, 2, 2)
    plt.plot(k_range, silhouette_scores, 'ro-')
    plt.xlabel('聚类数量K')
    plt.ylabel('轮廓系数')
    plt.title('轮廓系数确定最优K')
    plt.tight_layout()
    plt.savefig('./models/evaluation/k_selection.png')  # 保存可视化结果
    plt.close()
    
    # 选择最优K：轮廓系数最大的K（若有多个相同，选较小的K）
    optimal_k = k_range[np.argmax(silhouette_scores)]
    print(f"最优聚类数K={optimal_k}（轮廓系数最大：{max(silhouette_scores):.4f}）")
    return optimal_k, silhouette_scores

# 训练KMeans聚类模型
def train_kmeans(scaled_df, optimal_k):
    """训练KMeans聚类模型"""
    X = scaled_df[['R_scaled', 'F_scaled', 'M_scaled']]
    kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
    scaled_df['cluster'] = kmeans.fit_predict(X)
    
    # 分析每个聚类的特征
    cluster_analysis = scaled_df.groupby('cluster').agg({
        'R_scaled': 'mean',
        'F_scaled': 'mean',
        'M_scaled': 'mean',
        '用户ID': 'count'
    }).rename(columns={'用户ID': '用户数量'})
    print("\n聚类分析结果:")
    print(cluster_analysis)
    
    return scaled_df, kmeans, cluster_analysis

# 定义用户分层标签
def label_user_segments(scaled_df, rfm_features, cluster_analysis):
    """为每个聚类分配用户分层标签"""
    # 合并原始RFM数据和聚类结果
    user_clusters = scaled_df[['用户ID', 'cluster']].merge(
        rfm_features, on='用户ID', how='left')
    
    # 根据聚类中心定义标签（这里以K=4为例）
    # 高价值用户：高消费(R)、高频次(F)、最近购买(M小)
    # 潜力用户：中高消费、中频次、较近购买
    # 一般用户：中低消费、低频次、较远购买
    # 流失风险用户：低消费、低频次、很久未购买
    
    # 按R和F降序，M升序排序聚类中心
    cluster_ranking = cluster_analysis.sort_values(
        by=['R_scaled', 'F_scaled', 'M_scaled'], 
        ascending=[False, False, True]
    ).index.tolist()
    
    # 分配标签
    label_mapping = {
        cluster_ranking[0]: '高价值用户',
        cluster_ranking[1]: '潜力用户',
        cluster_ranking[2]: '一般用户',
        cluster_ranking[3]: '流失风险用户'
    } if len(cluster_ranking) >= 4 else {
        i: f'用户群{i}' for i in cluster_ranking
    }
    
    user_clusters['分层标签'] = user_clusters['cluster'].map(label_mapping)
    
    # 生成分层依据
    def get_segment_reason(row):
        reasons = []
        if row['近3个月消费金额'] > user_clusters['近3个月消费金额'].quantile(0.7):
            reasons.append("近3个月消费金额高")
        elif row['近3个月消费金额'] < user_clusters['近3个月消费金额'].quantile(0.3):
            reasons.append("近3个月消费金额低")
            
        if row['近3个月购买频次'] > user_clusters['近3个月购买频次'].quantile(0.7):
            reasons.append("购买频次高")
        elif row['近3个月购买频次'] < user_clusters['近3个月购买频次'].quantile(0.3):
            reasons.append("购买频次低")
            
        if row['近1次购买时间距今天数'] < user_clusters['近1次购买时间距今天数'].quantile(0.3):
            reasons.append("近1次购买时间距今天数短")
        elif row['近1次购买时间距今天数'] > user_clusters['近1次购买时间距今天数'].quantile(0.7):
            reasons.append("近1次购买时间距今天数长")
            
        return "; ".join(reasons)
    
    user_clusters['分层依据'] = user_clusters.apply(get_segment_reason, axis=1)
    
    # 输出分层结果
    segment_counts = user_clusters['分层标签'].value_counts()
    print("\n用户分层统计:")
    print(segment_counts)
    
    return user_clusters[['用户ID', '分层标签', '分层依据']]

# 主函数
def main():
    # 1. 加载特征数据（确保是用户级特征，每行一个用户）
    feature_path = './data/processed/user_features.csv'
    df = pd.read_csv(
        feature_path,
        encoding='utf-8',
        sep=',',
        on_bad_lines='skip',
        engine='python'
    )
    print(f"加载特征数据: {df.shape[0]}个用户")
    
    # 2. 提取RFM核心特征（用于用户分层）
    rfm_features = ['近3个月消费金额', '近3个月购买频次', '近1次购买时间距今天数']
    rfm_df = df[rfm_features].copy()
    
    # 3. 特征标准化（KMeans对量纲敏感）
    scaler = StandardScaler()
    scaled_df = scaler.fit_transform(rfm_df)
    # 保存标准化器（后续部署用）
    joblib.dump(scaler, './models/saved/scaler.pkl')
    
    # 4. 找到最优聚类数K（关键：使用上面修改后的函数）
    optimal_k, silhouette_scores = find_optimal_k(scaled_df)
    
    # 5. 用最优K训练KMeans模型
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df['用户分层标签'] = kmeans.fit_predict(scaled_df)
    
    # 6. 保存模型和结果
    # 保存聚类模型
    joblib.dump(kmeans, './models/saved/kmeans_model.pkl')
    # 保存带分层标签的用户数据
    df.to_csv('./data/processed/user_with_segment.csv', index=False, encoding='utf-8')
    # 保存聚类评估指标
    metrics_df = pd.DataFrame({
        'K值': list(range(2, min(10, df.shape[0]-1)+1)),
        '轮廓系数': silhouette_scores  # 可从find_optimal_k中返回，或重新计算
    })
    metrics_df.to_csv('./models/evaluation/segmentation_metrics.csv', index=False, encoding='utf-8')

    print("用户分层模型训练完成！")
    print("分层结果预览：")
    print(df[['用户ID', '近3个月消费金额', '用户分层标签']].head())


if __name__ == "__main__":
    main()