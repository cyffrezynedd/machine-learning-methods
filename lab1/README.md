# Laboratory Work 1: Python Fundamentals, Functions, and Object-Oriented Programming

**Variant:** 24

## Objective

Reinforce core Python programming skills required for subsequent machine learning tasks: built-in data structures, control flow, modular function design, structured exception handling, file I/O, and object-oriented programming (encapsulation, inheritance, polymorphism, class/static methods).

## Files Overview

- `part1.py` — Built-in data types, strings, lists, tuples, dictionaries, and interactive CLI menu logic.
- `part2.py` — Custom functions, algorithmic series/matrix processing, type dispatching, and exception handling.
- `part3.py` — Object-oriented design, class hierarchies, polymorphism, and file reporting.

---

## Detailed Description

### Part 1 (`part1.py`)

Interactive menu executing six tasks:

1. **Chinese Zodiac Calendar (`task1`)**: Maps a user-entered positive year to the corresponding 12-year cycle animal (`year % 12`) with input validation.
2. **String Analysis (`task2`)**: Extracts alphabetical words from input text, counts words of even length, and computes case-insensitive letter frequencies.
3. **Equal Element Pairs (`task3`)**: Counts the number of equal-value pairs in an integer sequence in $O(n)$ time using a frequency map and the combinatorial formula $k(k - 1) / 2$.
4. **Top Dictionary Keys (`task4`)**: Retrieves the three keys associated with the highest numeric values in a dictionary.
5. **Auto Parts Store CLI (`task5`)**: Implements a console inventory and checkout system backed by a dictionary (`{product: [description, price, stock]}`), supporting catalog inspection, stock validation, purchase calculation, and inventory updates.
6. **Tuple Minimum Even Element (`task6`)**: Finds the smallest even integer in a tuple or falls back to the first element if no even numbers are present.

### Part 2 (`part2.py`)

Modular functions with `try / except / else / finally` error handling:

1. **Harmonic Series Threshold (`count_terms_above`)**: Computes the minimum number of terms $n$ required for $\sum_{k=1}^{n} \frac{1}{k}$ to exceed a given limit (default `4`).
2. **Polymorphic Argument Processor (`process_argument`)**: Dispatches behavior based on input type:
   - `list`: Deduplicates elements preserving order and sums numeric values appearing after the first positive number.
   - `dict`: Returns a dictionary sorted by values in descending order.
   - `int`: Checks primality (`is_prime`) via trial division up to $\sqrt{n}$.
   - `str`: Converts characters to a list of Unicode code points (`ord`).
   - Other types: Raises `TypeError`.
3. **Negative Matrix Row Search (`find_negative_row`)**: Validates matrix dimensions and locates the first row containing exclusively negative integers, returning its index and element sum.
4. **Exception Handling Demo (`run_task4`)**: Demonstrates handling `ValueError` and `ZeroDivisionError` alongside `else` and `finally` blocks during division.

### Part 3 (`part3.py`)

Object-oriented programming tasks:

1. **`Triangle` (`run_task1`)**: Validates triangle existence via the triangle inequality and computes perimeter and area using Heron's formula.
2. **`Country` (`run_task2`)**: Stores country metadata (`name`, `capital`, `area`, `population`) with custom `__str__` formatting and filters records by minimum area and population thresholds.
3. **Transport Hierarchy (`Transport`, `Plane`, `Train`, `Car` — `run_task3`)**: Demonstrates inheritance and method overriding (`move_method`). Evaluates travel time and cost across three routes (*Minsk — Moscow*, *Minsk — Warsaw*, *Minsk — Berlin*), identifies the fastest and most economical options, and writes the report to `trips_report.txt`.
4. **`BankAccount` (`run_task4`)**: Demonstrates instance methods (`deposit`, `withdraw`, `get_info`), class attributes (`bank_name`, `total_accounts`, `interest_rate`), `@classmethod` (`from_string`, `set_interest_rate`, `get_total_accounts`), and `@staticmethod` (`is_valid_amount`, `calculate_yearly_profit`).

---

## How to Run

Execute each module independently from the `lab1` directory:

```bash
cd lab1
python part1.py
python part2.py
python part3.py
```

Note: Running `part3.py` (Task 3) generates a `trips_report.txt` output file in the current working directory.