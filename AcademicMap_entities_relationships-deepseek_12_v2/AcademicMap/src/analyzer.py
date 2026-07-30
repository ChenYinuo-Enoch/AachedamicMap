import os
from pathlib import Path

# 避免部分环境下 ~/.matplotlib 不可写导致告警或失败
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


def build_dataframe(structured_records):
    df = pd.DataFrame(structured_records)
    if df.empty:
        raise ValueError("No structured records available for analysis")

    # dataset 列表展开为字符串，便于 CSV
    df["dataset"] = df["dataset"].apply(lambda x: x if isinstance(x, list) else [])
    df["dataset_joined"] = df["dataset"].apply(lambda x: " | ".join(x))
    return df


def save_research_database_csv(df: pd.DataFrame, csv_path: str):
    out = df.copy()
    ordered_cols = [
        "paper_id",
        "year",
        "title",
        "top_theme",
        "topic_candidate",
        "research_field",
        "method_family",
        "method_design",
        "application_scenario",
        "task",
        "method_type",
        "core_technique",
        "dataset_joined",
        "domain",
        "url",
        "source_file",
    ]
    keep = [c for c in ordered_cols if c in out.columns]
    out[keep].to_csv(csv_path, index=False, encoding="utf-8")


def plot_trends(df: pd.DataFrame, plot_path: str):
    Path(plot_path).parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(22, 6))

    # 1) task distribution
    task_counts = df["task"].value_counts().head(12)
    task_counts.plot(kind="bar", ax=axes[0], color="#2a9d8f")
    axes[0].set_title("Top Tasks")
    axes[0].set_xlabel("Task")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=45)

    # 2) method trend by year
    trend = (
        df.groupby(["year", "method_type"]).size().reset_index(name="count").pivot(index="year", columns="method_type", values="count").fillna(0)
    )
    trend.plot(ax=axes[1], marker="o")
    axes[1].set_title("Method Trend by Year")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Count")

    # 3) dataset frequency
    ds = df.explode("dataset")
    ds["dataset"] = ds["dataset"].fillna("")
    ds = ds[ds["dataset"].str.len() > 0]
    if not ds.empty:
        ds_counts = ds["dataset"].value_counts().head(15)
        ds_counts.plot(kind="bar", ax=axes[2], color="#e76f51")
    axes[2].set_title("Top Datasets")
    axes[2].set_xlabel("Dataset")
    axes[2].set_ylabel("Count")
    axes[2].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close(fig)
