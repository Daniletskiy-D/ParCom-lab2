
from mpi4py import MPI
import numpy as np
import sys


def main():
    # Получаем коммуникатор, номер процесса и общее количество процессов
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Определяем количество элементов исходного вектора
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 10

    # Распределяем элементы между процессами
    counts = np.array(
        [M // size + (i < M % size) for i in range(size)],
        dtype=np.int32
    )

    # Вычисляем смещения для каждого процесса
    displs = np.zeros(size, dtype=np.int32)
    displs[1:] = np.cumsum(counts[:-1])

    # Создаем исходный вектор на нулевом процессе
    if rank == 0:
        a = np.arange(1, M + 1, dtype=np.float64)
    else:
        a = None

    # Выделяем память для локальной части вектора
    local_a = np.empty(counts[rank], dtype=np.float64)

    # Синхронизируем процессы перед началом вычислений
    comm.Barrier()
    parallel_start = MPI.Wtime()

    # Распределяем вектор между процессами
    comm.Scatterv(
        [a, counts, displs, MPI.DOUBLE] if rank == 0 else None,
        local_a,
        root=0
    )

    # Вычисляем локальное скалярное произведение
    local_dot = np.array(
        [np.dot(local_a, local_a)],
        dtype=np.float64
    )

    # Подготавливаем массив для итогового результата
    if rank == 0:
        global_dot = np.zeros(1, dtype=np.float64)
    else:
        global_dot = None

    # Собираем локальные результаты на нулевом процессе
    comm.Reduce(
        local_dot,
        global_dot,
        op=MPI.SUM,
        root=0
    )

    # Дожидаемся завершения всех процессов
    comm.Barrier()

    # Измеряем время выполнения на каждом процессе
    parallel_time = MPI.Wtime() - parallel_start

    # Находим максимальное время среди всех процессов
    max_parallel_time = comm.reduce(
        parallel_time,
        op=MPI.MAX,
        root=0
    )

    # Проверяем результат последовательным вычислением
    if rank == 0:
        # Измеряем время последовательного вычисления
        sequential_start = MPI.Wtime()
        sequential_dot = np.dot(a, a)
        sequential_time = MPI.Wtime() - sequential_start

        # Выводим результаты
        print(f"Количество элементов: {M}")
        print(f"Количество процессов: {size}")
        print(f"Параллельный результат: {global_dot[0]}")
        print(f"Последовательный результат: {sequential_dot}")
        print(
            f"Результаты совпадают: "
            f"{np.isclose(global_dot[0], sequential_dot)}"
        )
        print(
            f"Время параллельного вычисления: "
            f"{max_parallel_time:.6f} сек."
        )
        print(
            f"Время последовательного вычисления: "
            f"{sequential_time:.6f} сек."
        )


if __name__ == "__main__":
    main()
