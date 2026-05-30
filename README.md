# 深度学习基础大作业 — 股票趋势预测与模拟交易

## 项目结构

```
├── config.py              # 全局配置（路径、超参数）
├── data_loader.py         # 数据加载与预处理
├── features.py            # 特征工程（技术指标+截面排名）
├── dataset.py             # PyTorch滑动窗口数据集
├── model.py               # Bi-GRU + Multi-Head Attention
├── train.py               # 训练循环
├── evaluate.py            # IC/ICIR/方向正确率评估
├── backtest.py            # 历史回测模拟交易
├── predict.py             # 每日预测信号生成
├── plot_history.py        # 训练曲线绘图
├── update_incremental.py  # 增量更新（快速）
├── test_oos.py            # 样本外单日测试
├── main.py                # 主入口
├── requirements.txt       # 依赖
├── 实验报告.tex / .pdf     # LaTeX实验报告
├── cache/                 # 处理后的特征缓存（不上传）
├── checkpoints/           # 模型权重（不上传）
└── predictions/           # 每日预测输出（不上传）
```

## 环境配置

```bash
conda activate env_pytorch
pip install -r requirements.txt
```

## 首次使用

```bash
# 1. 构建数据缓存（首次耗时较长，后续跳过）
python main.py prepare

# 2. 训练模型（30 epochs, ~30分钟）
python main.py train

# 3. 生成预测信号
python predict.py
```

## 模拟交易比赛 —— 每日操作流程

比赛期间（6月1日—12日），**每天盘后约18:00-19:00**执行以下步骤：

### 步骤1：更新数据并增量训练（~8分钟）

```bash
python update_incremental.py --epochs 5
```

这一步会：
- 读取盘后新增的CSV文件
- 增量计算新日期的特征
- 从上次checkpoint恢复训练5个epoch

### 步骤2：生成次日交易信号（~2分钟）

```bash
python predict.py
```

### 步骤3：查看信号

打开 `predictions/latest_predictions.csv`，内容示例：

| rank | ts_code | name | score | last_close |
|------|---------|------|-------|------------|
| 1 | 600375.SH | 汉马科技 | 0.1927 | 4.30 |
| 2 | 600138.SH | 中青旅 | 0.1708 | 7.75 |
| ... | ... | ... | ... | ... |

### 步骤4：在同花顺APP交易（次日上午9:30-11:30）

**第1天（6月1日）：**
- 买入score最高的**前20只**股票，等权满仓

**每天调仓：**
- **卖出**：持仓中score最低的3只
- **买入**：全市场score最高的3只（不在持仓中）
- 收盘前确保满仓

## 交易策略规则

| 参数 | 值 | 说明 |
|------|-----|------|
| 持仓数 | 20只 | 等权分配 |
| 日换仓 | 3只 | 卖出最低3只，买入最高3只 |
| 手续费 | 万三 | 双向 |
| 印花税 | 千一 | 仅卖出 |
| 最小交易单位 | 100股（1手） | A股规则 |
| 交易机制 | T+1 | 当日买入次日才能卖出 |

## 模型信息

- 架构：Bi-GRU + Multi-Head Attention（232K参数）
- 特征：47维（技术指标+截面排名+资金流向）
- 训练数据：2019-01 ~ 2024-12（A股非ST非北交所）
- 验证集表现：IC=0.1024, ICIR=0.7133（2025年）
