import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 0. Константи
# -----------------------------
NA = 6.02214076e23  # 1/моль

Z_HE = 2.0   # заряд He
M_HE = 4.0   # маса He, а.о.м.

# -----------------------------
# 1. Коефіцієнти A1..A5 для He + Z2 (табл.2 додатку)
# -----------------------------
HE_COEFFS = {
    #   Z2   A1      A2       A3     A4      A5
    "C":  {"Z2": 6,  "A1": 4.232, "A2": 0.3877, "A3": 22.99, "A4": 35.0,   "A5": 7.993},
    "O":  {"Z2": 8,  "A1": 1.675, "A2": 0.563,  "A3": 33.50, "A4": 17.92,  "A5": 4.336},
    "Al": {"Z2": 13, "A1": 2.500, "A2": 0.625,  "A3": 45.70, "A4": 0.10,   "A5": 4.359},
    "Si": {"Z2": 14, "A1": 2.100, "A2": 0.650,  "A3": 49.34, "A4": 1.788,  "A5": 4.133},
    "U":  {"Z2": 92, "A1": 5.218, "A2": 0.5828, "A3": 245.0, "A4": 3.838,  "A5": 1.25},
}

# -----------------------------
# 2. Перерізи SI та SIII для He (формула (9))
# -----------------------------
def se_parts_he(E_keV, target):
    """
    SI, SIII для He + target.
    E_keV : енергія He в кеВ (масив або скаляр)
    """
    E = np.asarray(E_keV, dtype=float)
    E[E <= 0] = 1e-6

    pars = HE_COEFFS[target]
    A1, A2, A3, A4, A5 = pars["A1"], pars["A2"], pars["A3"], pars["A4"], pars["A5"]

    # Область I: SI = A1 * E^A2   (аналог формули (1))
    SI = A1 * E ** A2

    # Область III: параметризація Bethe–Bloch (формально формула (6))
    # SIII = 1000*A3/E * ln(1 + 1000*A4/E + A5*E/1000)
    SIII = 1000.0 * A3 / E * np.log(1.0 + 1000.0 * A4 / E + A5 * E / 1000.0)

    return SI, SIII


def se_he_total(E_keV, target):
    """
    Повний переріз S_e(E) для He на мішені target
    за "склейкою" (8): S = (1/SI + 1/SIII)^(-1)
    """
    SI, SIII = se_parts_he(E_keV, target)
    return 1.0 / (1.0 / SI + 1.0 / SIII)


# -----------------------------
# 3. Ефективний заряд Z1,eff за Циглером (24), (25)
# -----------------------------
def z_eff_ziegler(E_keV, Z1, M1_amu):
    E = np.asarray(E_keV, dtype=float)
    E[E <= 0] = 1e-6

    # β = 0.886 * Z1^(2/3) * sqrt(E / (25*M1))
    beta = 0.886 * (Z1 ** (2.0 / 3.0)) * np.sqrt(E / (25.0 * M1_amu))
    # α = β + 0.0378 * sin(β*pi/2)
    alpha = beta + 0.0378 * np.sin(np.pi * beta / 2.0)

    factor = 1.034 - 0.1777 * np.exp(-0.08114 * Z1)
    return Z1 * (1.0 - np.exp(-alpha) * factor)


# -----------------------------
# 4. Переріз для довільного іона (масштабування (10))
# -----------------------------
def se_ion(E_keV, Z1, M1_amu, target):
    """
    S_e(E) для іона (Z1, M1_amu) в мішені target.
    """
    E = np.asarray(E_keV, dtype=float)

    # Така ж швидкість: E_he = E * M_HE / M1
    E_he = E * M_HE / M1_amu

    # Переріз для He при такій швидкості
    Se_he = se_he_total(E_he, target)  # 10^-15 eV*cm^2

    # Ефективні заряди
    Z1_eff_ion = z_eff_ziegler(E, Z1, M1_amu)
    Z1_eff_he = z_eff_ziegler(E_he, Z_HE, M_HE)

    # Масштабування по (10)
    ratio_sq = (Z1_eff_ion / Z1_eff_he) ** 2
    return Se_he * ratio_sq


# -----------------------------
# 5. Гальмівна спроможність dE/dx
#    dE/dx = n0 * Se(E)
# -----------------------------
def stopping_power(E_keV, Z1, M1_amu, target, density_g_cm3, A_target):
    """
    Повертає dE/dx (кеВ/мкм) для іона (Z1,M1_amu) у мішені target.
    """
    # Se(E) – наш переріз енергетичних втрат
    Se = se_ion(E_keV, Z1, M1_amu, target)  # 10^-15 eV*cm^2

    # Концентрація атомів мішені n0
    n0 = density_g_cm3 * NA / A_target      # атомів/см^3

    # dE/dx = n0 * Se, у eV/см
    dEdx_eV_per_cm = Se * 1e-15 * n0
    # Переводимо в кеВ/мкм
    dEdx_keV_per_um = dEdx_eV_per_cm / 1e3 / 1e4
    return dEdx_keV_per_um


# -----------------------------
# 6. Основна частина: усі пари іон–мішень
# -----------------------------
if __name__ == "__main__":
    # Іони: (label, Z1, M1[amu], target)
    ion_pairs = [
        ("D-U",    1.0,  2.0,  "U"),
        ("α-C",    2.0,  4.0,  "C"),
        ("7Li-Si", 3.0,  7.0,  "Si"),
        ("p-O",    1.0,  1.0,  "O"),
        ("12C-Al", 6.0, 12.0,  "Al"),
        ("T-Si",   1.0,  3.0,  "Si"),
    ]

    # Енергетична сітка
    E_grid = np.logspace(1, 4, 300)  # 10..10000 кеВ

    # ===== ГРАФІК 1: перерізи S_e(E) (як у тебе на скріні) =====
    plt.figure(figsize=(12, 5))
    for label, Z1, M1, target in ion_pairs:
        Se = se_ion(E_grid, Z1, M1, target)
        plt.loglog(E_grid, Se, label=label)

    plt.xlabel("E, кеВ")
    plt.ylabel(r"$S_e(E)$, $10^{-15}\,\mathrm{eV\;cm^2}$")
    plt.title("Переріз енергетичних втрат для заданих пар іон-мішень")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    # ===== ГРАФІК 2: гальмівна спроможність dE/dx(E) для всіх =====

    # Густини (г/см^3) – можеш підкоригувати, якщо в методичці інші
    densities = {
        "C":  2.0,    # ~графіт
        "O":  1.0,    # умовно
        "Al": 2.7,
        "Si": 2.33,
        "U":  19.1,
    }

    # Атомні маси (г/моль)
    atomic_masses = {
        "C":  12.01,
        "O":  16.00,
        "Al": 26.98,
        "Si": 28.09,
        "U":  238.03,
    }

    plt.figure(figsize=(12, 5))
    for label, Z1, M1, target in ion_pairs:
        rho = densities[target]
        A_t = atomic_masses[target]
        dEdx = stopping_power(E_grid, Z1, M1, target, rho, A_t)
        plt.loglog(E_grid, dEdx, label=label)

    plt.xlabel("E, кеВ")
    plt.ylabel(r"$-\mathrm{d}E/\mathrm{d}x$, кеВ/мкм")
    plt.title("Залежність гальмівної спроможності від енергії для всіх пар")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    plt.show()
