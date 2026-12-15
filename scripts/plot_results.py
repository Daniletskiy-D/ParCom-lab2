#!/usr/bin/env python3
"""Построение графиков результатов лабораторной работы №1."""

from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGES_DIR = PROJECT_DIR / "images"

SIZES = ["200x100", "1000x1000", "6000x6000"]

SEQUENTIAL = [0.0042, 0.2121, 7.2630]

SEND_RECV = {
    2: [0.0158, 0.2009, 5.6764],
    4: [0.0159, 0.1169, 3.6694],
    8: [0.0146, 0.1175, 3.5594],
}

SCATTERV = {
    2: [0.0079, 0.1236, 3.8581],
    4: [0.0066, 0.0698, 2.0211],
    8: [0.0069, 0.0632, 1.3318],
}


def calculate_speedup(parallel_times):
    """Расчёт ускорения параллельной программы."""
    return [
        sequential / parallel
        for sequential, parallel in zip(SEQUENTIAL, parallel_times)
    ]


def plot_execution_time():
    """Построение графиков времени выполнения для трёх задач."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    labels = [
        "Sequential",
        "Send/Recv 2",
        "Send/Recv 4",
        "Send/Recv 8",
        "Scatterv 2",
        "Scatterv 4",
        "Scatterv 8"
    ]

    for i, ax in enumerate(axes):
        times = [
            SEQUENTIAL[i],
            SEND_RECV[2][i],
            SEND_RECV[4][i],
            SEND_RECV[8][i],
            SCATTERV[2][i],
            SCATTERV[4][i],
            SCATTERV[8][i]
        ]

        bars = ax.bar(labels, times)

        ax.set_title(f"Task {chr(65 + i)}: {SIZES[i]}")
        ax.set_ylabel("Execution time (seconds)")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.3)

        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)

    fig.suptitle("Execution time comparison")
    fig.tight_layout()

    plt.savefig(
        IMAGES_DIR / "execution_time.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()


def plot_speedup():
    """Построение графика ускорения."""
    plt.figure(figsize=(10, 6))

    for processes, times in SEND_RECV.items():
        speedup = calculate_speedup(times)
        plt.plot(
            SIZES, speedup, marker="o",
            linestyle="--",
            label=f"Send/Recv ({processes} processes)"
        )

    for processes, times in SCATTERV.items():
        speedup = calculate_speedup(times)
        plt.plot(
            SIZES, speedup, marker="s",
            label=f"Scatterv/Gatherv ({processes} processes)"
        )

    plt.axhline(1, linestyle=":", label="No speedup")
    plt.xlabel("Matrix size")
    plt.ylabel("Speedup")
    plt.title("Parallel speedup")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "speedup.png", dpi=200)
    plt.close()


def plot_efficiency():
    """Построение графика эффективности."""
    plt.figure(figsize=(10, 6))

    for processes, times in SEND_RECV.items():
        speedup = calculate_speedup(times)
        efficiency = [value / processes for value in speedup]

        plt.plot(
            SIZES, efficiency, marker="o",
            linestyle="--",
            label=f"Send/Recv ({processes} processes)"
        )

    for processes, times in SCATTERV.items():
        speedup = calculate_speedup(times)
        efficiency = [value / processes for value in speedup]

        plt.plot(
            SIZES, efficiency, marker="s",
            label=f"Scatterv/Gatherv ({processes} processes)"
        )

    plt.axhline(1, linestyle=":", label="Ideal efficiency")
    plt.xlabel("Matrix size")
    plt.ylabel("Efficiency")
    plt.title("Parallel efficiency")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "efficiency.png", dpi=200)
    plt.close()


def main():
    """Построение и сохранение всех графиков."""
    IMAGES_DIR.mkdir(exist_ok=True)

    plot_execution_time()
    plot_speedup()
    plot_efficiency()

    print("Графики успешно созданы в каталоге images/.")


if __name__ == "__main__":
    main()
