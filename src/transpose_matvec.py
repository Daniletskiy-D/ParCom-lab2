import argparse
from pathlib import Path

from mpi4py import MPI
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Загружаем исходные данные на нулевом процессе
    if rank == 0:
        data_dir = Path(args.data_dir)

        # В файле сначала записано N (столбцы), затем M (строки)
        N, M = map(int, np.loadtxt(data_dir / "in.dat", dtype=int))

        A = np.loadtxt(data_dir / "AData.dat").reshape(M, N)
        x = np.loadtxt(data_dir / "xData.dat").reshape(M)
    else:
        M = N = None
        A = x = None

    # Передаём размеры матрицы всем процессам
    M, N = comm.bcast((M, N), root=0)

    # Распределяем строки матрицы между процессами
    counts = np.array(
        [M // size + (i < M % size) for i in range(size)],
        dtype=np.int32
    )

    displs = np.zeros(size, dtype=np.int32)
    displs[1:] = np.cumsum(counts[:-1])

    # Для матрицы учитываем количество столбцов
    matrix_counts = counts * N
    matrix_displs = displs * N

    # Выделяем память для локальных частей матрицы и вектора
    local_A = np.empty((counts[rank], N), dtype=np.float64)
    local_x = np.empty(counts[rank], dtype=np.float64)

    comm.Barrier()
    parallel_start = MPI.Wtime()

    # Распределяем матрицу и соответствующие части вектора
    comm.Scatterv(
        [A, matrix_counts, matrix_displs, MPI.DOUBLE]
        if rank == 0 else None,
        local_A,
        root=0
    )

    comm.Scatterv(
        [x, counts, displs, MPI.DOUBLE]
        if rank == 0 else None,
        local_x,
        root=0
    )

    # Вычисляем локальный вклад в результирующий вектор
    local_b = np.dot(local_A.T, local_x)

    # Объединяем локальные результаты на нулевом процессе
    if rank == 0:
        global_b = np.empty(N, dtype=np.float64)
    else:
        global_b = None

    comm.Reduce(
        local_b,
        global_b,
        op=MPI.SUM,
        root=0
    )

    comm.Barrier()
    parallel_time = MPI.Wtime() - parallel_start

    # Учитываем время самого медленного процесса
    max_parallel_time = comm.reduce(
        parallel_time,
        op=MPI.MAX,
        root=0
    )

    # Проверяем параллельный результат
    if rank == 0:
        sequential_start = MPI.Wtime()
        sequential_b = np.dot(A.T, x)
        sequential_time = MPI.Wtime() - sequential_start

        print(f"Размер матрицы: {M} × {N}")
        print(f"Количество процессов: {size}")
        print(
            f"Результаты совпадают: "
            f"{np.allclose(global_b, sequential_b)}"
        )
        print(
            f"Максимальная абсолютная ошибка: "
            f"{np.max(np.abs(global_b - sequential_b)):.12e}"
        )
        print(f"Время параллельного вычисления: "
              f"{max_parallel_time:.6f} сек.")
        print(f"Время последовательного вычисления: "
              f"{sequential_time:.6f} сек.")


if __name__ == "__main__":
    main()