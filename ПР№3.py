
"""
Завдання.
Побудувати рівняння лінійної регресії та графік регресії. Для розвʼязання задачі використати мову програмування Python. Рекомендовані бібліотеки для виконання завдання: pandas, sklearn, matplotlib.

Варіант 5
Кількість змінних vs Кількість помилок:
 10, 20, 30, 15, 25, 35, 40, 28, 18, 32
 1, 2, 4, 1, 3, 5, 6, 4, 2, 5

"""
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Вхідні дані: кількість змінних (незалежна змінна) - Варіант 5
variable_count = [10, 20, 30, 15, 25, 35, 40, 28, 18, 32]

# Явно задана вибірка кількості помилок (залежна змінна)
error_count = [1, 2, 4, 1, 3, 5, 6, 4, 2, 5]

df = pd.DataFrame({
    'Кількість змінних': variable_count,
    'Кількість помилок': error_count
})

X = df[['Кількість змінних']]
y = df['Кількість помилок'] 

model = LinearRegression()

model.fit(X, y)

df['Прогноз помилок'] = model.predict(X)

plt.figure(figsize=(8, 6))

plt.scatter(df['Кількість змінних'], df['Кількість помилок'], color='blue', label='Реальні дані')

plt.plot(df['Кількість змінних'], df['Прогноз помилок'], color='red', label='Лінія регресії')

plt.title('Лінійна регресія: Кількість помилок vs Кількість змінних')
plt.xlabel('Кількість змінних')
plt.ylabel('Кількість помилок')
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("regression_variant_5.png")

plt.show()

slope = model.coef_[0]       
intercept = model.intercept_ 

print(f"Рівняння прямої регресії: Помилки = {slope:.4f} * Змінні + {intercept:.4f}")