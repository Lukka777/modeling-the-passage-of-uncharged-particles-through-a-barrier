# lab1_random_distributions.py
# Лабораторна робота №1:
# "Моделювання розподілів випадкових величин"

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# Допоміжні PDF-функції (аналітичні)
# -----------------------------

def pdf_exp(x, Sigma):
    """Щільність експоненційного розподілу f(x) = Sigma * exp(-Sigma x), x>0."""
    f = Sigma * np.exp(-Sigma * x)
    f[x < 0] = 0.0
    return f


def pdf_linear(x, a):
    """Щільність лінійного розподілу f(x) = 2x/a^2, 0<=x<=a."""
    f = 2.0 * x / (a ** 2)
    f[(x < 0) | (x > a)] = 0.0
    return f


def pdf_quadratic(x, a):
    """Щільність квадратичного розподілу f(x) = 3x^2/a^3, 0<=x<=a."""
    f = 3.0 * x ** 2 / (a ** 3)
    f[(x < 0) | (x > a)] = 0.0
    return f


# -----------------------------
# 1. Рівномірний розподіл на [0,1] + гістограма
# -----------------------------

def task1_uniform_hist(N=10000, nbins=50):
    """Генерує N рівномірних випадкових величин на [0,1] та будує гістограму."""
    u = np.random.rand(N)

    plt.figure()
    plt.hist(u, bins=nbins, density=True, edgecolor='black', alpha=0.7)
    plt.plot([0, 1], [1, 1], 'r-', label='Аналітична щільність f(x)=1 на [0,1]')
    plt.xlabel('x')
    plt.ylabel('Щільність')
    plt.title('Рівномірний розподіл на [0,1]')
    plt.legend()
    plt.grid(True)


# -----------------------------
# 2. Метод оберненої функції
#    Експоненційний, лінійний, квадратичний
# -----------------------------

def sample_exp_inverse(N, Sigma):
    """Експоненційний розподіл через метод оберненої функції."""
    gamma = np.random.rand(N)
    # x = -ln(1 - gamma)/Sigma (1-gamma теж ~U(0,1))
    x = -np.log(1.0 - gamma) / Sigma
    return x


def sample_linear_inverse(N, a):
    """Лінійний розподіл f(x) ~ x на [0,a] через метод оберненої функції.
       F(x) = x^2 / a^2 => x = a * sqrt(gamma)."""
    gamma = np.random.rand(N)
    x = a * np.sqrt(gamma)
    return x


def sample_quadratic_inverse(N, a):
    """Квадратичний розподіл f(x) ~ x^2 на [0,a].
       F(x) = x^3 / a^3 => x = a * gamma^(1/3)."""
    gamma = np.random.rand(N)
    x = a * (gamma ** (1.0 / 3.0))
    return x


def task2_inverse_methods(N=10000, Sigma=1.0, a=1.0, nbins=50):
    """Демонстрація методу оберненої функції для трьох розподілів."""
    # Експоненційний
    x_exp = sample_exp_inverse(N, Sigma)
    xs = np.linspace(0, np.percentile(x_exp, 99), 200)
    plt.figure()
    plt.hist(x_exp, bins=nbins, density=True, alpha=0.7, edgecolor='black', label='Гістограма')
    plt.plot(xs, pdf_exp(xs, Sigma), 'r-', label='Аналітика')
    plt.xlabel('x')
    plt.ylabel('Щільність')
    plt.title(f'Експоненційний розподіл (Sigma={Sigma}, метод оберненої функції)')
    plt.legend()
    plt.grid(True)

    # Лінійний
    x_lin = sample_linear_inverse(N, a)
    xs = np.linspace(0, a, 200)
    plt.figure()
    plt.hist(x_lin, bins=nbins, density=True, alpha=0.7, edgecolor='black', label='Гістограма')
    plt.plot(xs, pdf_linear(xs, a), 'r-', label='Аналітика')
    plt.xlabel('x')
    plt.ylabel('Щільність')
    plt.title(f'Лінійний розподіл на [0,{a}] (метод оберненої функції)')
    plt.legend()
    plt.grid(True)

    # Квадратичний
    x_quad = sample_quadratic_inverse(N, a)
    xs = np.linspace(0, a, 200)
    plt.figure()
    plt.hist(x_quad, bins=nbins, density=True, alpha=0.7, edgecolor='black', label='Гістограма')
    plt.plot(xs, pdf_quadratic(xs, a), 'r-', label='Аналітика')
    plt.xlabel('x')
    plt.ylabel('Щільність')
    plt.title(f'Квадратичний розподіл на [0,{a}] (метод оберненої функції)')
    plt.legend()
    plt.grid(True)

    return x_exp, x_lin, x_quad


# -----------------------------
# 3. Табличний метод (загальна реалізація)
# -----------------------------

def make_tabular_sampler(pdf_func, x_min, x_max, n_grid=1000):
    """
    Будує табличний сэмплер для заданої pdf_func на [x_min, x_max].

    1) Дискретизуємо інтервал на n_grid точок.
    2) Рахуємо pdf, нормуємо, рахуємо CDF.
    3) Для кожного U ~ U(0,1) шукаємо x через інтерполяцію по CDF.
    """
    x_grid = np.linspace(x_min, x_max, n_grid)
    pdf_vals = pdf_func(x_grid)
    pdf_vals[pdf_vals < 0] = 0.0

    # Чисельно нормуємо на одиничну площу
    dx = x_grid[1] - x_grid[0]
    cdf = np.cumsum(pdf_vals) * dx
    cdf = cdf / cdf[-1]

    def sampler(N):
        u = np.random.rand(N)
        # знаходимо індекси, де CDF >= u
        idx = np.searchsorted(cdf, u, side='right')
        # обмеження на межах масиву
        idx[idx == 0] = 1
        idx[idx >= len(x_grid)] = len(x_grid) - 1

        x0 = x_grid[idx - 1]
        x1 = x_grid[idx]
        c0 = cdf[idx - 1]
        c1 = cdf[idx]

        # лінійна інтерполяція всередині відрізка
        t = (u - c0) / (c1 - c0 + 1e-12)
        return x0 + t * (x1 - x0)

    return sampler


def task3_tabular_methods(N=10000, Sigma=1.0, a=1.0, nbins=50):
    """Табличний метод для експоненційного, лінійного та квадратичного розподілів."""
    # Експоненційний: практично нескінченний інтервал, обріжемо, наприклад, до 10/Sigma
    x_max_exp = 10.0 / Sigma
    exp_tab_sampler = make_tabular_sampler(lambda x: pdf_exp(x, Sigma),
                                           x_min=0.0, x_max=x_max_exp, n_grid=2000)
    x_exp_tab = exp_tab_sampler(N)
    xs = np.linspace(0, x_max_exp, 200)
    plt.figure()
    plt.hist(x_exp_tab, bins=nbins, density=True, alpha=0.7, edgecolor='black', label='Гістограма (табличний)')
    plt.plot(xs, pdf_exp(xs, Sigma), 'r-', label='Аналітика')
    plt.xlabel('x')
    plt.ylabel('Щільність')
    plt.title(f'Експоненційний розподіл (табличний метод, Sigma={Sigma})')
    plt.legend()
    plt.grid(True)

    # Лінійний
    lin_tab_sampler = make_tabular_sampler(lambda x: pdf_linear(x, a),
                                           x_min=0.0, x_max=a, n_grid=2000)
    x_lin_tab = lin_tab_sampler(N)
    xs = np.linspace(0, a, 200)
    plt.figure()
    plt.hist(x_lin_tab, bins=nbins, density=True, alpha=0.7, edgecolor='black', label='Гістограма (табличний)')
    plt.plot(xs, pdf_linear(xs, a), 'r-', label='Аналітика')
    plt.xlabel('x')
    plt.ylabel('Щільність')
    plt.title(f'Лінійний розподіл (табличний метод) на [0,{a}]')
    plt.legend()
    plt.grid(True)

    # Квадратичний
    quad_tab_sampler = make_tabular_sampler(lambda x: pdf_quadratic(x, a),
                                            x_min=0.0, x_max=a, n_grid=2000)
    x_quad_tab = quad_tab_sampler(N)
    xs = np.linspace(0, a, 200)
    plt.figure()
    plt.hist(x_quad_tab, bins=nbins, density=True, alpha=0.7, edgecolor='black', label='Гістограма (табличний)')
    plt.plot(xs, pdf_quadratic(xs, a), 'r-', label='Аналітика')
    plt.xlabel('x')
    plt.ylabel('Щільність')
    plt.title(f'Квадратичний розподіл (табличний метод) на [0,{a}]')
    plt.legend()
    plt.grid(True)

    return x_exp_tab, x_lin_tab, x_quad_tab


# -----------------------------
# 4. Метод виключення (rejection sampling)
#    Трикутник і коло
# -----------------------------

def point_in_triangle(p, v0, v1, v2):
    """Перевірка, чи належить точка p трикутнику (v0,v1,v2) через барицентричні координати."""
    x, y = p
    x0, y0 = v0
    x1, y1 = v1
    x2, y2 = v2

    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(denom) < 1e-14:
        return False

    a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / denom
    b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / denom
    c = 1.0 - a - b

    return (a >= 0) and (b >= 0) and (c >= 0)


def sample_triangle_rejection(N, a, b, max_iter=10_000_000):
    """
    Генерує N точок рівномірно в трикутнику з вершинами (0,0), (a,0), (b,a)
    методом відкидання точок з описаного прямокутника.
    """
    v0 = (0.0, 0.0)
    v1 = (a, 0.0)
    v2 = (b, a)

    x_min = min(0.0, a, b)
    x_max = max(0.0, a, b)
    y_min = 0.0
    y_max = a

    xs = []
    ys = []
    attempts = 0

    while len(xs) < N and attempts < max_iter:
        X = np.random.uniform(x_min, x_max)
        Y = np.random.uniform(y_min, y_max)
        attempts += 1
        if point_in_triangle((X, Y), v0, v1, v2):
            xs.append(X)
            ys.append(Y)

    if len(xs) < N:
        print(f"Увага: вдалося згенерувати лише {len(xs)} точок із {N}, збільшіть max_iter.")

    return np.array(xs), np.array(ys)


def sample_circle_rejection(N, x0, y0, R, max_iter=10_000_000):
    """
    Генерує N точок рівномірно в колі з центром (x0,y0) та радіусом R
    методом відкидання із описаного квадрата.
    """
    xs = []
    ys = []
    attempts = 0

    while len(xs) < N and attempts < max_iter:
        X = np.random.uniform(x0 - R, x0 + R)
        Y = np.random.uniform(y0 - R, y0 + R)
        attempts += 1
        if (X - x0) ** 2 + (Y - y0) ** 2 <= R ** 2:
            xs.append(X)
            ys.append(Y)

    if len(xs) < N:
        print(f"Увага: вдалося згенерувати лише {len(xs)} точок із {N}, збільшіть max_iter.")

    return np.array(xs), np.array(ys)


def task4_rejection_examples(N=5000, a=1.0, b=0.3, x0=0.0, y0=0.0, R=1.0):
    """Приклади генерації точок у трикутнику та колі методом виключення."""
    # Трикутник
    x_tri, y_tri = sample_triangle_rejection(N, a, b)
    plt.figure()
    plt.scatter(x_tri, y_tri, s=5)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(f'Рівномірний розподіл у трикутнику (0,0), ({a},0), ({b},{a})')
    plt.axis('equal')
    plt.grid(True)

    # Коло
    x_c, y_c = sample_circle_rejection(N, x0, y0, R)
    plt.figure()
    plt.scatter(x_c, y_c, s=5)
    circle = plt.Circle((x0, y0), R, fill=False, color='r')
    plt.gca().add_patch(circle)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(f'Рівномірний розподіл в колі центру ({x0},{y0}), R={R}')
    plt.axis('equal')
    plt.grid(True)

    return x_tri, y_tri, x_c, y_c


# -----------------------------
# 5. Порівняння гістограм та аналітичних кривих
# (фактично вже зроблено в завданнях 2 та 3)
# -----------------------------
# Гістограми з нанесенням аналітичних pdf вже будувалися в task2_inverse_methods
# і task3_tabular_methods, так що пункт 5 фактично закритий.


# -----------------------------
# Запуск усіх завдань разом
# -----------------------------

if __name__ == "__main__":
    # Параметри
    N = 20000       # кількість випадкових чисел
    nbins = 60      # кількість бінів у гістограмах
    Sigma = 1.0     # параметр експоненційного розподілу
    a = 1.0         # межа для лінійного та квадратичного розподілу

    # 1. Рівномірний розподіл
    task1_uniform_hist(N=N, nbins=nbins)

    # 2. Метод оберненої функції
    x_exp_inv, x_lin_inv, x_quad_inv = task2_inverse_methods(
        N=N, Sigma=Sigma, a=a, nbins=nbins
    )

    # 3. Табличний метод
    x_exp_tab, x_lin_tab, x_quad_tab = task3_tabular_methods(
        N=N, Sigma=Sigma, a=a, nbins=nbins
    )

    # 4. Метод виключення (трикутник і коло)
    x_tri, y_tri, x_circ, y_circ = task4_rejection_examples(
        N=5000, a=1.0, b=0.5, x0=0.0, y0=0.0, R=1.0
    )

    # Показати всі графіки
    plt.show()
