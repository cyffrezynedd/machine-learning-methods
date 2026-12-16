def count_terms_above(limit=4):
    total = 0.0
    n = 0
    while total <= limit:
        n += 1
        total += 1 / n
    return n, total


def is_prime(num):
    if num < 2:
        return False
    for i in range(2, int(num ** 0.5) + 1):
        if num % i == 0:
            return False
    return True


def process_argument(arg):
    if isinstance(arg, list):
        unique = []
        for item in arg:
            if item not in unique:
                unique.append(item)

        first_pos_index = None
        for idx, item in enumerate(unique):
            if isinstance(item, (int, float)) and not isinstance(item, bool) and item > 0:
                first_pos_index = idx
                break

        if first_pos_index is None:
            sum_after = 0
        else:
            sum_after = sum(
                x for x in unique[first_pos_index + 1:]
                if isinstance(x, (int, float)) and not isinstance(x, bool)
            )
        return unique, sum_after

    elif isinstance(arg, dict):
        return dict(sorted(arg.items(), key=lambda item: item[1], reverse=True))

    elif isinstance(arg, int) and not isinstance(arg, bool):
        return is_prime(arg)

    elif isinstance(arg, str):
        return [ord(ch) for ch in arg]

    else:
        raise TypeError("Неподдерживаемый тип аргумента.")


def find_negative_row(matrix):
    for idx, row in enumerate(matrix):
        if row and all(x < 0 for x in row):
            return idx, sum(row)
    return None


def run_task1():
    try:
        n, total = count_terms_above(4)
        print(f"Необходимое количество слагаемых: {n}")
        print(f"Полученная сумма: {total:.6f}")
    except Exception as e:
        print(f"Ошибка при выполнении задания 1: {e}")
    finally:
        print("Задание 1 завершено.")


def run_task2():
    try:
        sample_list = [-5, 0, -5, 3, 4, 3, 7, -2]
        unique_list, sum_after = process_argument(sample_list)
        print("Список:", sample_list)
        print("Без повторений:", unique_list)
        print("Сумма после первого положительного элемента:", sum_after)

        sample_dict = {"a": 15, "b": 42, "c": 8, "d": 23}
        sorted_dict = process_argument(sample_dict)
        print("Словарь:", sample_dict)
        print("Отсортированный по убыванию значений:", sorted_dict)

        sample_num = 29
        print(f"Число {sample_num} простое:", process_argument(sample_num))

        sample_str = "Python!"
        print(f"Коды Unicode для '{sample_str}':", process_argument(sample_str))
    except Exception as e:
        print(f"Ошибка при выполнении задания 2: {e}")
    finally:
        print("Задание 2 завершено.")


def run_task3():
    try:
        rows = int(input("Введите количество строк матрицы: "))
        cols = int(input("Введите количество столбцов матрицы: "))
        if rows <= 0 or cols <= 0:
            raise ValueError("Размеры матрицы должны быть положительными.")

        matrix = []
        for i in range(rows):
            row = list(map(int, input(f"Введите {cols} элементов строки {i + 1} через пробел: ").split()))
            if len(row) != cols:
                raise ValueError("Количество элементов не соответствует заданному числу столбцов.")
            matrix.append(row)

        result = find_negative_row(matrix)
        if result is None:
            print("Строк, где все элементы отрицательны, не найдено.")
        else:
            row_idx, row_sum = result
            print(f"Первая полностью отрицательная строка: индекс {row_idx} (строка {row_idx + 1})")
            print(f"Сумма элементов этой строки: {row_sum}")
    except ValueError as e:
        print(f"Ошибка ввода: {e}")
    except Exception as e:
        print(f"Непредвиденная ошибка: {e}")
    finally:
        print("Задание 3 завершено.")


def run_task4():
    try:
        a = float(input("Введите делимое: "))
        b = float(input("Введите делитель: "))
        result = a / b
    except ValueError:
        print("Ошибка: введено не число.")
    except ZeroDivisionError:
        print("Ошибка: деление на ноль невозможно.")
    else:
        print(f"Результат деления: {result}")
    finally:
        print("Блок finally выполнен: ресурсы освобождены, работа завершена.")


def main():
    while True:
        print("\n=== Часть 2 (Вариант 24) ===")
        print("1. Задание 1 (Сумма ряда > 4)")
        print("2. Задание 2 (Универсальная функция)")
        print("3. Задание 3 (Отрицательная строка матрицы)")
        print("4. Задание 4 (Демонстрация try/except/finally)")
        print("0. Выход")

        choice = input("Выберите задание: ").strip()
        try:
            if choice == "1":
                run_task1()
            elif choice == "2":
                run_task2()
            elif choice == "3":
                run_task3()
            elif choice == "4":
                run_task4()
            elif choice == "0":
                break
            else:
                print("Неверный выбор.")
        except Exception as e:
            print(f"Ошибка в главном меню: {e}")
        finally:
            print("---")


if __name__ == "__main__":
    main()