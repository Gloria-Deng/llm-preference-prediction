# 大模型对话偏好预测（头尾保留截断、奖励校准与双模型推理）

**Kaggle LMSYS Chatbot Arena 人类偏好预测竞赛（LLM Classification Finetuning）** 的独立解决方案，针对长多轮对话在有限上下文窗口下的截断信息丢失与三分类（Model A / Model B / Tie）概率校准进行端到端优化。

---

## 核心方法与实验成绩

| 实验配置 | 验证与推理策略 | 公开榜 Log Loss（越低越好） |
|---|---|---|
| 仅保留前段基线 | 4,096 token 头部截断 | 0.82756 |
| 头尾保留改进（单分支） | `head_tail`（前 2,896 + 尾 1,200 token） | **0.82728** |
| **最终多模型融合（Sub `58907808`）** | **Gemma-2 + Llama-3 双模型 A/B 对称交换 TTA 融合** | **0.82657** |

### 原创技术拆解

1. **头尾非对称截断（`keep_head_and_tail`）**：
   多轮对话中用户最终偏好高度依赖对话结尾及尾部回答片段，纯头部截断（4,096 tokens）往往在长 Prompt 场景下丢失 Response B 末尾关键信息。固定保留前 `2,896` tokens 保留任务指令与早期上下文，保留最后 `1,200` tokens 保留收尾质量信号，总长度严格控制在 `4,096` 内。
2. **A/B 位置对称测试时增强（Swap TTA）**：
   对每条样本正反两次输入（`[Prompt, A, B]` 与 `[Prompt, B, A]`），对预测概率矩阵对齐列序后平均，消除自回归/奖励模型的位置偏置。
3. **奖励模型温度与平局率联合标定（`calibrate_reward.py`）**：
   通过 2,000 次 Bootstrap 重采样联合寻优温度缩放因子与 Tie 先验质量，抑制过自信概率对对数损失的惩罚。
4. **轻量级 TF-IDF + SVD 稀疏稠密混合基线（`train_tfidf_svd.py`）**：
   结合双语元语法 TF-IDF、128 维截断 SVD 与正反回复长度对比特征，提供低算力可复现参考基线。

---

## 仓库结构

```text
llm-preference-prediction/
├── src/
│   ├── head_tail.py            # 头尾保留截断算子（4,096 = 2,896 + 1,200）
│   ├── train_tfidf_svd.py      # TF-IDF + TruncatedSVD + 长度差特征 5 折基线
│   ├── calibrate_reward.py     # 奖励差值温度与平局率自助法联合标定
│   └── identity_prior_cv.py    # 组划分先验特征交叉验证诊断
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 验证头尾截断算子
python src/head_tail.py

# 2. 运行 5 折 TF-IDF + SVD 基线
python src/train_tfidf_svd.py --data-dir data --output outputs/tfidf_baseline.csv

# 3. 奖励温度与平局先验标定
python src/calibrate_reward.py --input outputs/reward_val.npz --output outputs/calibration.json
```
