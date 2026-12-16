def task1():
    animals = (
        "Обезьяна", "Петух", "Собака", "Свинья",
        "Крыса", "Бык", "Тигр", "Кролик",
        "Дракон", "Змея", "Лошадь", "Коза"
    )
    while True:
        raw = input("Введите год (0 для выхода в меню): ")
        try:
            year = int(raw)
        except ValueError:
            print("Ошибка: введите целое число.")
            continue

        if year == 0:
            break
        if year < 0:
            print("Ошибка: год должен быть положительным числом.")
            continue

        print(f"{year} — год: {animals[year % 12]}")


def task2():
    text = input("Введите строку: ")
    words = []
    current_word = ""
    for ch in text:
        if ch.isalpha():
            current_word += ch
        else:
            if current_word:
                words.append(current_word)
                current_word = ""
    if current_word:
        words.append(current_word)

    even_length_words = 0
    for word in words:
        if len(word) % 2 == 0:
            even_length_words += 1

    letter_counts = {}
    for ch in text:
        if ch.isalpha():
            lower_ch = ch.lower()
            letter_counts[lower_ch] = letter_counts.get(lower_ch, 0) + 1

    print("Количество слов четной длины:", even_length_words)
    print("Частота вхождения каждой буквы:")
    for letter, count in letter_counts.items():
        print(f"{letter}: {count}")


def task3():
    try:
        nums = list(map(int, input("Введите числа через пробел: ").split()))
    except ValueError:
        print("Ошибка: введите целые числа через пробел.")
        return

    counts = {}
    for num in nums:
        counts[num] = counts.get(num, 0) + 1

    pairs = 0
    for count in counts.values():
        pairs += count * (count - 1) // 2

    print("Количество пар равных элементов:", pairs)


def task4():
    my_dict = {'a': 111, 'b': 122, 'c': 566, 'd': 405, 'e': 21, 'f': 266}
    top_keys = sorted(my_dict, key=my_dict.get, reverse=True)[:3]
    print("Три ключа с самыми высокими значениями:", top_keys)


def task5():
    auto_parts = {
        "Масляный фильтр": ["бумага, металлический корпус, уплотнительное кольцо", 25, 10],
        "Тормозные колодки": ["стальная основа, фрикционная накладка", 120, 6],
        "Свеча зажигания": ["керамический изолятор, никелевый электрод", 18, 20],
        "Воздушный фильтр": ["синтетическое волокно, пластиковая рамка", 35, 8],
        "Аккумулятор": ["свинцовые пластины, электролит, пластиковый корпус", 310, 4]
    }

    while True:
        print("\nМеню «Магазин автозапчастей»:")
        print("1. Просмотр описания")
        print("2. Просмотр цены")
        print("3. Просмотр количества")
        print("4. Вся информация")
        print("5. Покупка")
        print("6. До свидания")

        choice = input("Выберите пункт меню (1-6): ").strip()

        if choice == "1":
            for name, info in auto_parts.items():
                print(f"{name} – {info[0]}")
        elif choice == "2":
            for name, info in auto_parts.items():
                print(f"{name} – {info[1]} руб.")
        elif choice == "3":
            for name, info in auto_parts.items():
                print(f"{name} – {info[2]} шт.")
        elif choice == "4":
            for name, info in auto_parts.items():
                print(f"{name}: состав — {info[0]}; цена — {info[1]} руб.; количество — {info[2]} шт.")
        elif choice == "5":
            total_price = 0
            while True:
                product_name = input("Введите название продукции (или 'n' для выхода): ").strip()
                if product_name.lower() == "n":
                    break
                if product_name not in auto_parts:
                    print("Товар не найден.")
                    continue

                raw_qty = input("Введите количество (шт.): ").strip()
                try:
                    qty = int(raw_qty)
                except ValueError:
                    print("Ошибка: введите целое число.")
                    continue

                if qty <= 0:
                    print("Ошибка: количество должно быть больше нуля.")
                    continue

                available = auto_parts[product_name][2]
                if qty > available:
                    print(f"Недостаточно товара на складе. Доступно: {available} шт.")
                    continue

                auto_parts[product_name][2] -= qty
                cost = auto_parts[product_name][1] * qty
                total_price += cost
                print(f"Добавлено: {product_name} x {qty} шт. на сумму {cost} руб.")

            print(f"Общая стоимость выбранных товаров: {total_price} руб.")
            print("Остаток товаров в магазине:")
            for name, info in auto_parts.items():
                print(f"{name} – {info[2]} шт.")
        elif choice == "6":
            print("До свидания!")
            break
        else:
            print("Неверный пункт меню. Введите число от 1 до 6.")


def task6():
    try:
        numbers = tuple(map(int, input("Введите целые числа через пробел: ").split()))
    except ValueError:
        print("Ошибка: введите целые числа через пробел.")
        return

    if not numbers:
        print("Кортеж пуст.")
    else:
        evens = [num for num in numbers if num % 2 == 0]
        if evens:
            print("Наименьший четный элемент:", min(evens))
        else:
            print("Четных элементов нет. Первый элемент:", numbers[0])


def main():
    while True:
        print("\n=== Часть 1 (Вариант 24) ===")
        print("1. Задание 1 (Китайский календарь)")
        print("2. Задание 2 (Анализ строки)")
        print("3. Задание 3 (Пары равных элементов)")
        print("4. Задание 4 (Три максимальных ключа словаря)")
        print("5. Задание 5 (Магазин автозапчастей)")
        print("6. Задание 6 (Наименьший четный элемент кортежа)")
        print("0. Выход")

        choice = input("Выберите задание: ").strip()
        if choice == "1":
            task1()
        elif choice == "2":
            task2()
        elif choice == "3":
            task3()
        elif choice == "4":
            task4()
        elif choice == "5":
            task5()
        elif choice == "6":
            task6()
        elif choice == "0":
            break
        else:
            print("Неверный выбор.")


if __name__ == "__main__":
    main()