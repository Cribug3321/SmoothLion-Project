import glob
import json
import os

import matplotlib.pyplot as plt
import pandas as pd


def load_runs(prefix="main_"):
    summaries = []
    histories = {}
    for path in sorted(glob.glob(f"results/{prefix}*_summary.json")):
        with open(path, "r", encoding="utf-8") as f:
            s = json.load(f)
        name = s["run_name"]
        hist_path = f"results/{name}_history.csv"
        if os.path.exists(hist_path):
            summaries.append(s)
            histories[name] = pd.read_csv(hist_path)
    return summaries, histories


def plot_main_comparison():
    os.makedirs("figures", exist_ok=True)
    summaries, histories = load_runs("main_")
    if not summaries:
        print("未找到 main_ 开头的实验结果，请先运行主对比实验。")
        return

    # 图 1：Training Loss 与 Test Accuracy 收敛曲线
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)
    for s in summaries:
        name = s["run_name"]
        label = name.replace("main_", "").upper()
        df = histories[name]
        axes[0].plot(df["epoch"], df["train_loss"], label=label, linewidth=1.8)
        axes[1].plot(df["epoch"], df["test_acc"], label=label, linewidth=1.8)

    axes[0].set_title("Training Loss vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].set_title("Test Accuracy vs. Epoch (CIFAR-10 / ResNet-18)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("figures/fig1_convergence.png", dpi=300)
    plt.close()

    # 图 2：后期 Batch Loss 震荡标准差 & 优化器状态显存对比
    labels = [s["run_name"].replace("main_", "").upper() for s in summaries]
    late_stds = [s["late_loss_std"] for s in summaries]
    opt_mems = [s["opt_state_mb"] for s in summaries]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
    axes[0].bar(labels, late_stds, color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
    axes[0].set_title("Late-Stage Batch Loss Oscillation (Last 10 Epochs Std)")
    axes[0].set_ylabel("Batch Loss Std (Lower is Smoother)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(labels, opt_mems, color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
    axes[1].set_title("Optimizer State Memory Footprint")
    axes[1].set_ylabel("Memory (MB)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("figures/fig2_oscillation_and_memory.png", dpi=300)
    plt.close()

    # 终端打印 Markdown 汇总表，直接复制到报告里
    print("\n### 主对比实验汇总表（可直接复制到报告）\n")
    print("| Optimizer | Best Acc (%) | Final Acc (%) | Late Loss Std | Opt State (MB) | Time (s) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for s in summaries:
        label = s["run_name"].replace("main_", "")
        print(f"| {label} | {s['best_test_acc']:.2f} | {s['final_test_acc']:.2f} | "
              f"{s['late_loss_std']:.4f} | {s['opt_state_mb']:.2f} | {s['total_time_sec']:.1f} |")
    print("\n图表已保存到 figures/ 目录。")


def plot_alpha_ablation():
    summaries, _ = load_runs("ablation_alpha_")
    if not summaries:
        return
    summaries.sort(key=lambda x: x["config"]["alpha"])
    alphas = [str(s["config"]["alpha"]) for s in summaries]
    accs = [s["best_test_acc"] for s in summaries]
    stds = [s["late_loss_std"] for s in summaries]

    fig, ax1 = plt.subplots(figsize=(7, 4.2), dpi=300)
    ax1.plot(alphas, accs, marker="o", color="#C44E52", linewidth=2, label="Best Test Acc (%)")
    ax1.set_xlabel("Smoothing Factor alpha")
    ax1.set_ylabel("Best Test Accuracy (%)", color="#C44E52")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(alphas, stds, marker="s", linestyle="--", color="#4C72B0", linewidth=2, label="Late Loss Std")
    ax2.set_ylabel("Late-Stage Batch Loss Std", color="#4C72B0")

    plt.title("Smooth-Lion Sensitivity to Smoothing Factor alpha")
    plt.tight_layout()
    plt.savefig("figures/fig3_alpha_ablation.png", dpi=300)
    plt.close()
    print("消融图已保存到 figures/fig3_alpha_ablation.png")


if __name__ == "__main__":
    plot_main_comparison()
    plot_alpha_ablation()