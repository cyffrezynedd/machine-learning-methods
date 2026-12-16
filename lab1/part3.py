import math


class Triangle:
    def __init__(self, a, b, c):
        self.a = a
        self.b = b
        self.c = c

    def exists(self):
        return (
            self.a > 0 and self.b > 0 and self.c > 0
            and self.a + self.b > self.c
            and self.a + self.c > self.b
            and self.b + self.c > self.a
        )

    def perimeter(self):
        if not self.exists():
            return None
        return self.a + self.b + self.c

    def area(self):
        if not self.exists():
            return None
        p = self.perimeter() / 2
        return math.sqrt(p * (p - self.a) * (p - self.b) * (p - self.c))


class Country:
    def __init__(self, name, capital, area, population):
        self.name = name
        self.capital = capital
        self.area = area
        self.population = population

    def __str__(self):
        return f"{self.name} (столица: {self.capital}, площадь: {self.area} км², население: {self.population} чел.)"


class Transport:
    def __init__(self, name, speed, price_per_km):
        self.name = name
        self.speed = speed
        self.price_per_km = price_per_km

    def move_method(self):
        return "Передвижение"

    def calculate_time(self, distance):
        return distance / self.speed

    def calculate_cost(self, distance):
        return distance * self.price_per_km

    def save_to_file(self, filename, content):
        with open(filename, "w", encoding="utf-8") as file:
            file.write(content)


class Plane(Transport):
    def move_method(self):
        return "По воздуху"


class Train(Transport):
    def move_method(self):
        return "По железной дороге"


class Car(Transport):
    def move_method(self):
        return "По автомобильной дороге"


class BankAccount:
    bank_name = "GlobalBank"
    total_accounts = 0
    interest_rate = 0.05

    def __init__(self, owner, balance=0.0):
        self.owner = owner
        self.balance = balance
        BankAccount.total_accounts += 1

    def deposit(self, amount):
        if self.is_valid_amount(amount):
            self.balance += amount
            return True
        return False

    def withdraw(self, amount):
        if self.is_valid_amount(amount) and amount <= self.balance:
            self.balance -= amount
            return True
        return False

    def get_info(self):
        return f"Владелец: {self.owner}, Баланс: {self.balance:.2f}, Банк: {self.bank_name}"

    @classmethod
    def from_string(cls, data_str):
        owner, balance_str = data_str.split(":")
        return cls(owner.strip(), float(balance_str.strip()))

    @classmethod
    def set_interest_rate(cls, new_rate):
        cls.interest_rate = new_rate

    @classmethod
    def get_total_accounts(cls):
        return cls.total_accounts

    @staticmethod
    def is_valid_amount(amount):
        return isinstance(amount, (int, float)) and amount > 0

    @staticmethod
    def calculate_yearly_profit(amount, rate):
        return amount * rate


def run_task1():
    t1 = Triangle(3, 4, 5)
    t2 = Triangle(1, 2, 10)
    for idx, t in enumerate((t1, t2), start=1):
        print(f"Треугольник {idx} ({t.a}, {t.b}, {t.c}):")
        print("  Существует:", t.exists())
        print("  Периметр:", t.perimeter())
        print("  Площадь:", t.area())


def run_task2():
    countries = [
        Country("Беларусь", "Минск", 207600, 9200000),
        Country("Польша", "Варшава", 312696, 37750000),
        Country("Германия", "Берлин", 357588, 83200000),
        Country("Франция", "Париж", 551695, 67800000),
        Country("Швейцария", "Берн", 41285, 8700000)
    ]

    try:
        min_area = float(input("Введите минимальную площадь (км²): "))
        min_pop = int(input("Введите минимальную численность населения: "))
    except ValueError:
        print("Ошибка: введите числовые значения.")
        return

    print("\nСтраны с площадью не менее заданной:")
    found_area = [c for c in countries if c.area >= min_area]
    if found_area:
        for c in found_area:
            print(" ", c)
    else:
        print("  Не найдено.")

    print("\nСтраны с численностью населения не менее заданной:")
    found_pop = [c for c in countries if c.population >= min_pop]
    if found_pop:
        for c in found_pop:
            print(" ", c)
    else:
        print("  Не найдено.")


def run_task3():
    routes = {
        "Минск — Москва": 715,
        "Минск — Варшава": 550,
        "Минск — Берлин": 1060
    }
    transports = [
        Plane("Самолет Boeing 737", 800, 0.45),
        Train("Поезд Интерсити", 110, 0.12),
        Car("Автомобиль Sedan", 90, 0.18)
    ]

    lines = []
    for route_name, distance in routes.items():
        lines.append(f"Маршрут: {route_name} ({distance} км)")
        best_time = None
        fastest_transport = None
        best_cost = None
        cheapest_transport = None

        for tr in transports:
            t_hours = tr.calculate_time(distance)
            cost = tr.calculate_cost(distance)
            lines.append(
                f"  {tr.name} ({tr.move_method()}): время = {t_hours:.2f} ч, стоимость = {cost:.2f} у.е."
            )
            if best_time is None or t_hours < best_time:
                best_time = t_hours
                fastest_transport = tr.name
            if best_cost is None or cost < best_cost:
                best_cost = cost
                cheapest_transport = tr.name

        lines.append(f"  Самая быстрая поездка: {fastest_transport} ({best_time:.2f} ч)")
        lines.append(f"  Самая экономичная поездка: {cheapest_transport} ({best_cost:.2f} у.е.)\n")

    report = "\n".join(lines)
    print(report)
    transports[0].save_to_file("trips_report.txt", report)
    print("Информация сохранена в файл trips_report.txt")


def run_task4():
    acc1 = BankAccount("Алексей", 1000)
    acc2 = BankAccount.from_string("Мария:2500")

    acc1.deposit(500)
    acc2.withdraw(300)

    print(acc1.get_info())
    print(acc2.get_info())
    print("Всего счетов:", BankAccount.get_total_accounts())

    BankAccount.set_interest_rate(0.08)
    print("Новая годовая ставка:", BankAccount.interest_rate)
    print("Валидность суммы -50:", BankAccount.is_valid_amount(-50))
    print("Годовой доход с 1000 по ставке 8%:", BankAccount.calculate_yearly_profit(1000, BankAccount.interest_rate))


def main():
    while True:
        print("\n=== Часть 3 (Вариант 24) ===")
        print("1. Задание 1 (Класс Triangle)")
        print("2. Задание 2 (Класс Country)")
        print("3. Задание 3 (Транспорт и файл)")
        print("4. Задание 4 (Собственный класс BankAccount)")
        print("0. Выход")

        choice = input("Выберите задание: ").strip()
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


if __name__ == "__main__":
    main()