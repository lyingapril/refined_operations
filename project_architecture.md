## 项目文件夹结构

refined_operations/                  # 项目根目录
├── data/                            # 数据存储目录
│   ├── raw/                         # 原始数据（不可修改）
│   │   ├── user_behavior.csv        # 用户行为原始数据（浏览、加购、收藏）
│   │   ├── transactions.csv         # 交易原始数据（订单、支付、退货）
│   │   ├── user_profile.csv         # 用户画像原始数据（年龄、地域、偏好）
│   │   └── products.csv             # 商品原始数据（品类、价格、热度）
│   └── processed/                   # 处理后的数据（供模型使用）
│       ├── user_features.csv        # 特征工程生成的用户特征数据
│       └── train_test_data/         # 划分后的训练集/测试集
│           ├── train.csv
│           └── test.csv
│
├── models/                          # 模型相关文件
│   ├── training/                    # 模型训练代码
│   │   ├── data_preprocessing.py    # 数据清洗与特征工程代码
│   │   ├── user_segmentation.py     # 用户分层模型（KMeans）训练代码
│   │   └── churn_prediction.py      # 流失预警模型（XGBoost）训练代码
│   ├── saved/                       # 训练好的模型文件
│   │   ├── kmeans_model.pkl         # 用户分层模型（序列化文件）
│   │   ├── churn_model.pkl          # 流失预警模型（序列化文件）
│   │   ├── scaler.pkl               # RFM特征标准化器
│   │   └── churn_scaler.pkl         # 流失预警特征标准化器
│   └── evaluation/                  # 模型评估报告
│       ├── segmentation_metrics.csv # 用户分层模型评估指标（轮廓系数等）
│       └── churn_metrics.csv        # 流失预警模型评估指标（AUC、精确率等）
│
├── api/                             # API部署相关
│   └── model_deployment.py          # FastAPI接口代码（用户分层/流失预警/推荐）
│   
│
├── docs/                            # 文档目录
│   ├── 数据字典.md                  # 数据字段说明（来源、含义、清洗规则）
│   ├── 模型设计文档.md              # 模型算法原理、参数说明
│   ├── API接口文档.md               # 接口调用方式、请求/响应格式
│   └── 项目报告.md                  # 项目背景、目标、执行过程与效果
│
├── scripts/                         # 辅助脚本
│   ├── data_sync.py                 # 数据同步脚本（从数据库抽取数据到本地）
│   └── model_retrain.py             # 模型定期重训练脚本（定时任务调用）
│
├── README.md                        # 项目说明（环境搭建、运行步骤、注意事项）
└── requirements.txt                 # 项目依赖清单