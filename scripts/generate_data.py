from pathlib import Path
import argparse

import numpy as np


def generate_data(rows, cols, output_dir, seed):
    """Создаёт матрицу A, вектор x и файл с их размерами."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Инициализируем генератор случайных чисел
    rng = np.random.default_rng(seed)

    # Создаём матрицу A размером rows × cols
    matrix = rng.integers(
        1, 11,
        size=(rows, cols)
    ).astype(np.float64)

    # Создаём вектор x длиной rows
    vector = rng.integers(
        1, 11,
        size=rows
    ).astype(np.float64)

    # Сохраняем размеры: сначала N (столбцы), затем M (строки)
    np.savetxt(
        output_dir / "in.dat",
        [cols, rows],
        fmt="%d"
    )

    # Сохраняем элементы матрицы и вектора
    np.savetxt(output_dir / "AData.dat", matrix, fmt="%.1f")
    np.savetxt(output_dir / "xData.dat", vector, fmt="%.1f")

    print(f"Данные сохранены в: {output_dir}")
    print(f"Размер матрицы A: {rows} × {cols}")
    print(f"Длина вектора x: {rows}")
    print(f"Начальное значение генератора: {seed}")


def main():
    parser = argparse.ArgumentParser(
        description="Генерация данных для лабораторной работы №2"
    )

    parser.add_argument(
        "--rows",
        type=int,
        default=1000,
        help="Количество строк матрицы (по умолчанию 1000)"
    )

    parser.add_argument(
        "--cols",
        type=int,
        default=500,
        help="Количество столбцов матрицы (по умолчанию 500)"
    )

    parser.add_argument(
        "--output",
        default="data",
        help="Каталог для сохранения файлов"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=15,
        help="Начальное значение генератора случайных чисел"
    )

    args = parser.parse_args()

    if args.rows <= 0 or args.cols <= 0:
        parser.error("Размеры матрицы должны быть положительными")

    generate_data(
        args.rows,
        args.cols,
        args.output,
        args.seed
    )


if __name__ == "__main__":
    main()