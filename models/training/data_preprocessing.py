import pandas as pd
from datetime import datetime

# 数据加载
def load_data():
    # 关键修改：指定 encoding='utf-8'（处理UTF-8 BOM头）+ sep=','（明确分隔符）
    behavior_df = pd.read_csv(
        './data/raw/user_behavior.csv',
        encoding='utf-8',  # 支持带BOM的UTF-8文件（记事本保存的UTF-8常带BOM）
        sep=',',               # 明确指定逗号为分隔符
        on_bad_lines='skip',   # 兜底：跳过意外错误行
        engine='python'        # 用Python引擎解析（比C引擎兼容性更强）
    )
    # 其他文件读取也同步修改编码
    transaction_df = pd.read_csv(
        './data/raw/transactions.csv',
        encoding='utf-8',
        sep=',',
        on_bad_lines='skip',
        engine='python'
    )
    profile_df = pd.read_csv(
        './data/raw/user_profile.csv',
        encoding='utf-8',
        sep=',',
        on_bad_lines='skip',
        engine='python'
    )
    return behavior_df, transaction_df, profile_df

# 数据清洗
def clean_data(behavior_df, transaction_df):
    # 1. 转换时间字段为 datetime 类型（新增这一步）
    time_columns = ['浏览时间', '加购时间', '收藏时间']
    for col in time_columns:
        if col in behavior_df.columns:
            # 转换为 datetime 类型，错误格式的时间会被设为 NaT
            behavior_df[col] = pd.to_datetime(behavior_df[col], errors='coerce')
    
    # 2. 处理交易数据的时间字段（如果需要）
    if '支付时间' in transaction_df.columns:
        transaction_df['支付时间'] = pd.to_datetime(transaction_df['支付时间'], errors='coerce')
    
    # 3. 去重（保留最新的记录）
    behavior_clean = behavior_df.drop_duplicates(
        subset=['用户ID', '商品ID', '浏览时间'], 
        keep='last'
    ).copy()  # 使用 copy() 避免 SettingWithCopyWarning
    
    transaction_clean = transaction_df.drop_duplicates(
        subset=['用户ID', '订单ID'], 
        keep='last'
    ).copy()
    
    # 4. 处理异常值（浏览时长不能为负）
    behavior_clean = behavior_clean[behavior_clean['浏览时长（秒）'] >= 0]
    transaction_clean = transaction_clean[transaction_clean['订单金额（元）'] >= 0]
    
    # 5. 这里是原错误位置，现在时间字段已转换为 datetime 类型，可以安全使用 .dt 了
    behavior_clean['时间差'] = behavior_clean.groupby(['用户ID', '商品ID'])['浏览时间'].diff().dt.seconds
    
    return behavior_clean, transaction_clean
# 特征工程
def create_features(behavior_df, transaction_df, profile_df):
    """构建模型所需的特征"""
    # 设定参考日期（数据截止日期）
    reference_date = datetime(2025, 8, 1)
    
    # 1. RFM特征
    rfm_features = transaction_df.groupby('用户ID').agg({
        '订单金额（元）': 'sum',  # 近3个月消费金额(R)
        '订单ID': 'count',      # 近3个月购买频次(F)
        '支付时间': lambda x: (reference_date - x.max()).days  # 近1次购买时间距今天数(M)
    }).rename(columns={
        '订单金额（元）': '近3个月消费金额',
        '订单ID': '近3个月购买频次',
        '支付时间': '近1次购买时间距今天数'
    })
    
    # 2. 行为特征
    # 计算加购转化率和收藏转化率
    behavior_summary = behavior_df.groupby('用户ID').agg({
        '商品ID': 'count',  # 总浏览商品数
        '加购时间': lambda x: x.notna().sum(),  # 加购次数
        '收藏时间': lambda x: x.notna().sum()   # 收藏次数
    }).rename(columns={
        '商品ID': '总浏览次数',
        '加购时间': '加购次数',
        '收藏时间': '收藏次数'
    })
    
    behavior_summary['加购转化率'] = behavior_summary['加购次数'] / behavior_summary['总浏览次数']
    behavior_summary['收藏转化率'] = behavior_summary['收藏次数'] / behavior_summary['总浏览次数']
    behavior_summary = behavior_summary.fillna(0)  # 无浏览记录的用户转化率为0
    
    # 计算周均活跃天数
    behavior_df['日期'] = behavior_df['浏览时间'].dt.date
    active_days = behavior_df.groupby('用户ID')['日期'].nunique()  # 总活跃天数
    date_range = (behavior_df['日期'].max() - behavior_df['日期'].min()).days + 1  # 数据覆盖天数
    weeks = date_range / 7
    behavior_summary['周均活跃天数'] = active_days / weeks
    behavior_summary = behavior_summary.fillna(0)
    
    # 3. 合并所有特征
    features = pd.concat([rfm_features, behavior_summary[['加购转化率', '收藏转化率', '周均活跃天数']]], 
                         axis=1, join='outer').fillna(0)
    
    # 4. 关联用户基础信息
    profile_features = profile_df[['用户ID', '年龄', '性别', '地域']]
    # 将类别型变量转换为数值
    profile_features['性别'] = profile_features['性别'].map({'男': 0, '女': 1, '未知': 2})
    profile_features['地域'] = profile_features['地域'].astype('category').cat.codes
    
    # 最终特征集
    final_features = features.merge(profile_features, on='用户ID', how='left').fillna(-1)
    
    return final_features

# 主函数
def main():
    # 加载数据
    behavior_df, transaction_df, profile_df = load_data()
    print(f"原始数据量 - 行为数据: {len(behavior_df)}, 交易数据: {len(transaction_df)}, 画像数据: {len(profile_df)}")
    
    # 数据清洗
    behavior_clean, transaction_clean = clean_data(behavior_df, transaction_df)
    print(f"清洗后数据量 - 行为数据: {len(behavior_clean)}, 交易数据: {len(transaction_clean)}")
    
    # 特征工程
    features = create_features(behavior_clean, transaction_clean, profile_df)
    print(f"生成特征数据量: {len(features)}, 特征维度: {features.shape[1]-1}")  # 减去用户ID列
    
    # 保存特征数据
    features.to_csv('data/processed/user_features.csv', index=False)
    print("特征数据已保存至user_features.csv")

if __name__ == "__main__":
    main()
