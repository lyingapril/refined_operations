from fastapi import FastAPI, HTTPException
import pandas as pd
import joblib
import numpy as np
from pydantic import BaseModel
from typing import List, Dict, Optional

# 初始化FastAPI应用
app = FastAPI(title="电商用户精细化运营算法API")

# 加载模型和数据
def load_models_and_data():
    """加载训练好的模型和必要的数据"""
    try:
        # 加载模型
        kmeans_model = joblib.load('kmeans_model.pkl')
        scaler_rfm = joblib.load('scaler.pkl')
        churn_model = joblib.load('churn_model.pkl')
        churn_scaler = joblib.load('churn_scaler.pkl')
        
        # 加载特征列名
        features = pd.read_csv('user_features.csv')
        feature_names = features.drop(['用户ID'], axis=1).columns.tolist()
        
        # 加载用户特征数据（实际项目中会从数据库读取）
        user_features = features.set_index('用户ID').to_dict('index')
        
        # 加载商品数据用于推荐（简化版）
        products = pd.read_csv('products.csv')
        product_dict = products.set_index('商品ID')['商品名称'].to_dict()
        category_dict = products.groupby('品类')['商品ID'].apply(list).to_dict()
        
        print("模型和数据加载成功")
        return {
            'kmeans_model': kmeans_model,
            'scaler_rfm': scaler_rfm,
            'churn_model': churn_model,
            'churn_scaler': churn_scaler,
            'feature_names': feature_names,
            'user_features': user_features,
            'product_dict': product_dict,
            'category_dict': category_dict
        }
    except Exception as e:
        print(f"模型加载失败: {str(e)}")
        raise

# 全局变量存储模型和数据
model_data = load_models_and_data()

# 定义请求和响应模型
class UserRequest(BaseModel):
    user_id: int

class UserSegmentResponse(BaseModel):
    user_id: int
    segment: str
    reason: str

class ChurnRiskResponse(BaseModel):
    user_id: int
    churn_probability: float
    risk_level: str

class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: List[Dict[str, str]]

# 用户分层API
@app.post("/user-segment", response_model=UserSegmentResponse)
def get_user_segment(request: UserRequest):
    """获取用户分层结果"""
    user_id = request.user_id
    
    # 检查用户是否存在
    if user_id not in model_data['user_features']:
        raise HTTPException(status_code=404, detail=f"用户ID {user_id} 不存在")
    
    # 获取用户特征
    user_feature = model_data['user_features'][user_id]
    
    # 提取RFM特征
    rfm_features = [
        user_feature['近3个月消费金额'],
        user_feature['近3个月购买频次'],
        user_feature['近1次购买时间距今天数']
    ]
    
    # 标准化
    scaled_rfm = model_data['scaler_rfm'].transform([rfm_features])
    
    # 预测聚类
    cluster = model_data['kmeans_model'].predict(scaled_rfm)[0]
    
    # 确定分层标签（与训练时保持一致）
    segment_mapping = {0: '高价值用户', 1: '潜力用户', 2: '一般用户', 3: '流失风险用户'}
    segment = segment_mapping.get(cluster, f'用户群{cluster}')
    
    # 生成分层依据
    reason_parts = []
    if user_feature['近3个月消费金额'] > 1000:
        reason_parts.append("近3个月消费金额高")
    elif user_feature['近3个月消费金额'] < 300:
        reason_parts.append("近3个月消费金额低")
        
    if user_feature['近3个月购买频次'] > 3:
        reason_parts.append("购买频次高")
    elif user_feature['近3个月购买频次'] < 1:
        reason_parts.append("购买频次低")
        
    if user_feature['近1次购买时间距今天数'] < 15:
        reason_parts.append("近1次购买时间距今天数短")
    elif user_feature['近1次购买时间距今天数'] > 60:
        reason_parts.append("近1次购买时间距今天数长")
    
    reason = "; ".join(reason_parts) if reason_parts else "综合特征评估"
    
    return {
        "user_id": user_id,
        "segment": segment,
        "reason": reason
    }

# 流失预警API
@app.post("/churn-risk", response_model=ChurnRiskResponse)
def get_churn_risk(request: UserRequest):
    """获取用户流失风险评估"""
    user_id = request.user_id
    
    # 检查用户是否存在
    if user_id not in model_data['user_features']:
        raise HTTPException(status_code=404, detail=f"用户ID {user_id} 不存在")
    
    # 获取用户特征
    user_feature = model_data['user_features'][user_id]
    
    # 提取所有特征
    features = [user_feature[feat] for feat in model_data['feature_names']]
    
    # 标准化
    scaled_features = model_data['churn_scaler'].transform([features])
    
    # 预测流失概率
    churn_prob = model_data['churn_model'].predict_proba(scaled_features)[0][1]
    
    # 确定风险等级
    if churn_prob < 0.3:
        risk_level = "低"
    elif churn_prob < 0.7:
        risk_level = "中"
    else:
        risk_level = "高"
    
    return {
        "user_id": user_id,
        "churn_probability": round(float(churn_prob), 4),
        "risk_level": risk_level
    }

# 智能推荐API
@app.post("/recommendations", response_model=RecommendationResponse)
def get_recommendations(request: UserRequest, top_n: int = 5):
    """获取用户个性化推荐"""
    user_id = request.user_id
    
    # 检查用户是否存在
    if user_id not in model_data['user_features']:
        raise HTTPException(status_code=404, detail=f"用户ID {user_id} 不存在")
    
    # 获取用户特征和分层
    user_feature = model_data['user_features'][user_id]
    segment = get_user_segment(request).segment
    
    # 简化版推荐逻辑：基于用户分层和消费偏好
    # 实际项目中会使用更复杂的协同过滤+精排模型
    recommendations = []
    
    # 高价值用户：推荐新品和高端商品
    if segment == "高价值用户":
        recommended_category = ["电子产品", "高端家居"]
        
    # 潜力用户：推荐热门商品和促销商品
    elif segment == "潜力用户":
        recommended_category = ["美妆", "服饰"]
        
    # 一般用户：推荐性价比高的商品
    elif segment == "一般用户":
        recommended_category = ["日用品", "零食"]
        
    # 流失风险用户：推荐曾经购买过的品类
    else:  # 流失风险用户
        recommended_category = ["折扣商品", "复购率高的商品"]
    
    # 从推荐品类中选择商品
    for category in recommended_category:
        if category in model_data['category_dict']:
            product_ids = model_data['category_dict'][category][:top_n//len(recommended_category)]
            for pid in product_ids:
                recommendations.append({
                    "商品ID": str(pid),
                    "商品名称": model_data['product_dict'].get(pid, f"商品{pid}"),
                    "推荐理由": f"基于您的{segment}特征，为您推荐{category}"
                })
        if len(recommendations) >= top_n:
            break
    
    return {
        "user_id": user_id,
        "recommendations": recommendations[:top_n]
    }

# 健康检查接口
@app.get("/health")
def health_check():
    """API健康检查"""
    return {"status": "healthy", "message": "模型服务运行正常"}

# 启动说明：
# 1. 安装依赖：pip install fastapi uvicorn pandas scikit-learn joblib
# 2. 启动服务：uvicorn model_deployment:app --host 0.0.0.0 --port 8000
# 3. 访问API文档：http://localhost:8000/docs
