from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_wine
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42


@dataclass
class ModelResult:
    name: str
    accuracy: float
    macro_f1: float
    report: Dict[str, Dict[str, float]]
    confusion: np.ndarray


def load_dataset() -> Tuple[pd.DataFrame, pd.Series]:
    """加载葡萄酒分类数据集并返回特征和标签。"""
    wine = load_wine(as_frame=True)
    df = wine.frame
    feature_df = df.drop(columns=["target"])
    target = df["target"]
    return feature_df, target


def build_preprocessor(feature_df: pd.DataFrame) -> ColumnTransformer:
    """构建数值特征的预处理流程。"""
    numeric_features = list(feature_df.columns)
    numeric_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("numeric", numeric_transformer, numeric_features)]
    )


def build_models(preprocessor: ColumnTransformer) -> Dict[str, Pipeline]:
    """准备多种算法模型以供比较。"""
    models = {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=500, multi_class="multinomial", random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=None,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "classifier",
                    GradientBoostingClassifier(random_state=RANDOM_STATE),
                ),
            ]
        ),
    }
    return models


def evaluate_models(
    models: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[List[ModelResult], str, Pipeline]:
    """训练并评估所有模型，返回按宏平均 F1 排序的结果及最佳模型。"""
    results: List[ModelResult] = []
    best_name = ""
    best_model: Pipeline | None = None
    best_score = -np.inf

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro")
        report_dict = classification_report(y_test, preds, output_dict=True, zero_division=0)
        conf = confusion_matrix(y_test, preds)

        results.append(
            ModelResult(
                name=name,
                accuracy=acc,
                macro_f1=macro_f1,
                report=report_dict,
                confusion=conf,
            )
        )
        if macro_f1 > best_score:
            best_score = macro_f1
            best_name = name
            best_model = model

    results.sort(key=lambda r: r.macro_f1, reverse=True)
    assert best_model is not None
    return results, best_name, best_model


def plot_correlation_heatmap(feature_df: pd.DataFrame, output_dir: Path) -> Path:
    """绘制特征相关性热力图。"""
    corr = feature_df.corr()
    plt.figure(figsize=(12, 9))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, square=True)
    plt.title("特征相关性热力图")
    heatmap_path = output_dir / "correlation_heatmap.png"
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=300)
    plt.close()
    return heatmap_path


def plot_confusion(best_result: ModelResult, output_dir: Path, class_names: List[str]) -> Path:
    """绘制最佳模型的混淆矩阵。"""
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        best_result.confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.ylabel("真实标签")
    plt.xlabel("预测标签")
    plt.title(f"{best_result.name} 混淆矩阵")
    conf_path = output_dir / "confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(conf_path, dpi=300)
    plt.close()
    return conf_path


def plot_feature_importance(
    best_model_name: str, best_model: Pipeline, feature_names: List[str], output_dir: Path
) -> Path | None:
    """根据模型类型绘制特征重要性或系数。"""
    classifier = best_model.named_steps["classifier"]
    importance_values: np.ndarray | None = None
    title = ""

    if hasattr(classifier, "feature_importances_"):
        importance_values = classifier.feature_importances_
        title = f"{best_model_name} 特征重要性"
    elif hasattr(classifier, "coef_"):
        importance_values = np.abs(classifier.coef_).mean(axis=0)
        title = f"{best_model_name} 特征系数"

    if importance_values is None:
        return None

    sorted_idx = np.argsort(importance_values)[::-1]
    plt.figure(figsize=(10, 6))
    sns.barplot(
        x=importance_values[sorted_idx],
        y=np.array(feature_names)[sorted_idx],
        palette="viridis",
        orient="h",
    )
    plt.title(title)
    plt.xlabel("重要性")
    plt.ylabel("特征")
    plt.tight_layout()
    importance_path = output_dir / "feature_importance.png"
    plt.savefig(importance_path, dpi=300)
    plt.close()
    return importance_path


def build_report_content(
    results: List[ModelResult],
    best_name: str,
    heatmap_path: Path,
    confusion_path: Path,
    importance_path: Path | None,
) -> str:
    """生成符合结构要求的 Markdown 报告内容。"""
    results_table = pd.DataFrame(
        [
            {
                "模型": r.name,
                "Accuracy": round(r.accuracy, 4),
                "Macro F1": round(r.macro_f1, 4),
            }
            for r in results
        ]
    ).to_markdown(index=False)

    background = (
        "本报告围绕经典葡萄酒化学成分数据集展开，"
        "目标是通过监督学习算法对不同产区的葡萄酒进行分类，验证特征对风味类别的区分能力。"
    )
    objectives = (
        "构建端到端数据挖掘流程，比较多种模型表现，"
        "并提炼关键特征与误分类模式，为后续质量检测自动化提供依据。"
    )
    workflow = (
        "数据获取 → 数值标准化预处理 → 模型构建（逻辑回归、随机森林、梯度提升）→ "
        "性能评估（Accuracy、Macro F1、混淆矩阵）→ 可视化与结果解读"
    )
    conclusion = (
        f"综合评估，最佳模型为 **{best_name}**，"
        "表现稳定且对特征分布鲁棒。未来可尝试加入特征选择、"
        "超参数搜索与模型集成以进一步提升泛化能力。"
    )

    image_section = f"![特征相关性热力图]({heatmap_path})\n\n![最佳模型混淆矩阵]({confusion_path})"
    if importance_path is not None:
        image_section += f"\n\n![特征重要性]({importance_path})"

    report = f"""
# 数据挖掘与分析报告（葡萄酒分类示例）

## 1. 背景
{background}

## 2. 项目目标
{objectives}

## 3. 实验流程
- {workflow}
- 数据预处理：针对数值特征进行标准化，避免量纲差异影响模型。
- 模型评估：采用独立测试集，重点关注宏平均 F1 以衡量多类别平衡性。

## 4. 实验结果分析
### 4.1 评估指标
{results_table}

### 4.2 可视化
{image_section}

## 5. 总结
{conclusion}
"""
    return report.strip() + "\n"


def save_report(content: str, output_dir: Path) -> Path:
    report_path = output_dir / "report.md"
    report_path.write_text(content, encoding="utf-8")
    return report_path


def run_pipeline(output_dir: Path) -> None:
    """执行完整的数据挖掘流程并保存报告与可视化结果。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    features, target = load_dataset()
    class_names = sorted(target.unique())
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=RANDOM_STATE, stratify=target
    )
    preprocessor = build_preprocessor(features)
    models = build_models(preprocessor)
    results, best_name, best_model = evaluate_models(models, X_train, X_test, y_train, y_test)

    heatmap_path = plot_correlation_heatmap(features, output_dir)
    best_result = next(r for r in results if r.name == best_name)
    confusion_path = plot_confusion(best_result, output_dir, class_names)
    importance_path = plot_feature_importance(best_name, best_model, list(features.columns), output_dir)

    report_content = build_report_content(
        results, best_name, heatmap_path, confusion_path, importance_path
    )
    report_path = save_report(report_content, output_dir)
    print(f"完成！报告已生成：{report_path}")


def parse_args() -> Path:
    import argparse

    parser = argparse.ArgumentParser(description="数据挖掘与分析流程（葡萄酒分类示例）")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="保存报告与图表的目录（默认：outputs）",
    )
    args = parser.parse_args()
    return args.output_dir


if __name__ == "__main__":
    output_dir = parse_args()
    run_pipeline(output_dir)
