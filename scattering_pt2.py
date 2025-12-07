import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # просто імпорт для 3D

# ---- параметри пари йон–мішень C12–Ag41 ----
Z1, Z2 = 6.0, 47.0      # заряди
M1, M2 = 12.0, 107.0    # маси (а.о.м.)

# ---- параметри потенціалу Мольєра (табл.2, табл.3) ----
alpha = 0.042
beta  = 0.57
C1, C2, C3, C4, C5 = 0.67430, 0.00961, 0.00518, 10.0, 6.314

PI = np.pi


def reduced_energy(E_keV):
    """
    Безрозмірна зведена енергія eps(E) для заданої пари йон–мішень.
    Працює і з числами, і з масивами numpy.
    """
    num = 32.53 * M2 * E_keV
    denom = Z1 * Z2 * (M1 + M2) * (Z1**0.23 + Z2**0.23)
    return num / denom


def theta_semi(B, E_keV):
    """
    Напівемпірична формула (17):
    кут розсіяння θ як функція прицільного параметра B = p/a
    та енергії йона E (кеВ).

    B та E_keV можуть бути скалярами або масивами numpy.
    Повертає θ у радіанах (масив тієї ж форми, що й B,E).
    """
    eps = reduced_energy(E_keV)

    # (19) коригувальні коефіцієнти та радіуси Rc, Rm
    alpha_corr = 1.0 + C1 * eps / np.sqrt(eps + 1e-12)
    beta_corr  = (C2 + eps) / (C3 + np.sqrt(eps + 1e-12))
    gamma      = (C4 + eps) / (C5 + eps)

    Rc = B / alpha_corr
    Rm = Rc * (1.0 + beta_corr)

    # (18) A та G
    A = 2.0 * alpha * eps * B**beta
    G = gamma / (np.sqrt(1.0 + A*A) - A)

    # (17) параметр Δ
    Delta = A * (Rm - B) / (1.0 + G)

    # вираз для cos(θ/2)
    cos_half = (B + Rc + Delta) / (Rm + Rc)
    cos_half = np.clip(cos_half, -1.0, 1.0)

    theta = 2.0 * np.arccos(cos_half)   # 0..π
    # якщо раптом вийшло >π – віддзеркалюємо (фізично θ ∈ [0,π])
    theta = np.where(theta > PI, 2.0 * PI - theta, theta)

    return theta


def main():
    # діапазон B = p/a
    B_vals = np.linspace(0.01, 2.0, 80)

    # енергії від 1 кеВ до 10 МеВ = 10000 кеВ
    E_vals = np.linspace(1.0, 10000.0, 80)

    # сітка (B,E) для побудови поверхні
    B_grid, E_grid = np.meshgrid(B_vals, E_vals)

    # обчислюємо θ(B,E) на всій сітці, переводимо в градуси
    theta_grid = theta_semi(B_grid, E_grid) * 180.0 / PI

    # 3D-поверхня
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(B_grid, E_grid, theta_grid,
                           cmap='viridis', edgecolor='none')

    ax.set_xlabel(r"$B = p/a$")
    ax.set_ylabel(r"$E, \ \mathrm{keV}$")
    ax.set_zlabel(r"$\theta,^\circ$")
    ax.set_title(r"Кут розсіяння $\theta(B,E)$ за напівемпіричною формулою (17)")

    fig.colorbar(surf, shrink=0.5, aspect=12, label=r"$\theta,^\circ$")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
