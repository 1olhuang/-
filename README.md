# 数据挖掘实验

该项目提供一个完整的数据挖掘与分析示例，使用 Python 对经典葡萄酒数据集进行分类，包括数据获取、预处理、建模、评估和报告生成。

## 环境准备

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 运行示例

```bash
python analysis_pipeline.py --output-dir outputs
```

运行后会在指定目录生成：

- `report.md`：包含背景、目标、流程、结果分析与总结的 Markdown 报告。
- `correlation_heatmap.png`：特征相关性热力图。
- `confusion_matrix.png`：最佳模型混淆矩阵。
- `feature_importance.png`（若模型支持）：特征重要性可视化。
