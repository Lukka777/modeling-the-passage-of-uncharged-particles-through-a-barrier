import numpy as np
import matplotlib.pyplot as plt

PI = np.pi
A0_A = 0.52917721092          # радіус Бора, Å
KEV_TO_ERG = 1.602176634e-9   # 1 keV = 1.602e-9 erg
AMU_TO_G  = 1.66053906660e-24 # 1 a.m.u. = 1.6605e-24 g
V0_CMS = 2.187691e8           # v0 ~ швидкість електрона на K-оболонці H, см/с

# ---------- Допоміжні функції ----------

def angstrom_to_cm(xA):
    return xA * 1e-8

def ion_speed_from_E(E_keV, Mi_amu):
    """Класична швидкість іона зі енергії E (keV)."""
    E_erg = E_keV * KEV_TO_ERG
    M_g = Mi_amu * AMU_TO_G
    return np.sqrt(2.0 * E_erg / M_g)

def screened_coulomb_V_keV(Z1, Z2, rA, aA):
    """Екранований кулонівський потенціал V(r) у keV, r та a у Å."""
    coef_keV_A = 0.014399645  # 14.3996 eV·Å -> 0.0143996 keV·Å
    rA = np.maximum(rA, 1e-12)
    if aA <= 0:
        return coef_keV_A * Z1 * Z2 / rA
    return coef_keV_A * Z1 * Z2 * np.exp(-rA / aA) / rA

def screening_length_A(Z1, Z2):
    """Довжина екранування типу ZBL, Å (потрібна і для Кишинівського, і для Оуна–Робінсона)."""
    return 0.8853 * A0_A / (Z1**0.23 + Z2**0.23)

# ---------- Модель Фірсова ----------

def dE_firsov(rho_A, Z1, Z2, E_keV, Mi_amu):
    Zsum = Z1 + Z2
    alpha = 1.88e-3 * (Zsum**(5.0/3.0)) * np.sqrt(E_keV / max(Mi_amu, 1e-30))
    beta  = 0.3042 * (Zsum**(1.0/3.0))
    denom = (1.0 + beta * rho_A)**5
    return alpha / denom  # keV

# ---------- Модель Кишинівського ----------

def dE_kishinevsky(rm_A, Z1, Z2, E_keV, Mi_amu, a_screen_A=None):
    if a_screen_A is None:
        a_screen_A = screening_length_A(Z1, Z2)

    v_cms = ion_speed_from_E(E_keV, Mi_amu)
    Zmax = max(Z1, Z2)
    Zmin = min(Z1, Z2)

    Vrm = screened_coulomb_V_keV(Z1, Z2, rm_A, a_screen_A)

    num = (
        3.0 * Zmax
        * (np.sqrt(Zmax) + np.sqrt(Zmin))
        * (Zmax**(1.0/6.0) + Zmin**(1.0/6.0))
        * v_cms
    )

    denom = (
        1.0
        + 0.67 * np.sqrt(Zmax) * (rm_A / A0_A)
        * (Zmax**(1.0/6.0) + Zmin**(1.0/6.0))
    )**3

    # Поправка (1 - 0.68 V/E), обрізаємо < 0
    bracket = np.where(E_keV > 0.0, 1.0 - 0.68 * Vrm / E_keV, 1.0)
    bracket = np.maximum(bracket, 0.0)

    # Масштаб (підганяється з урахуванням системи одиниць)
    SCALE_KISH_KEV = 1e-22

    return (num / denom) * bracket * SCALE_KISH_KEV  # keV

# ---------- Модель Оуна–Робінсона ----------

def dE_oun_robinson(rm_A, E_keV, a_Angstrom, delta, Se0_keV_cm2):
    """
    Спрощена реалізація: Se(E) ~ Se0 * sqrt(E).
    Se0_keV_cm2 і delta можна/треба підігнати за методичкою або експериментом.
    """
    a_cm  = angstrom_to_cm(a_Angstrom)
    rm_cm = angstrom_to_cm(rm_A)

    if a_cm <= 0 or delta <= 0 or Se0_keV_cm2 <= 0:
        return np.zeros_like(rm_A)

    Se = Se0_keV_cm2 * np.sqrt(E_keV)           # енергетична залежність Se(E)
    exponent = np.exp(-delta * rm_cm / a_cm)
    return (delta * delta * Se * exponent) / (2.0 * PI * a_cm * a_cm)  # keV

# ----------- Дані для пар іон–мішень -----------

# Z2 — заряд ядра мішені, Mi — маса іона (а.е.м.)
pairs = {
    "D-T":       {"Z1": 1, "Z2": 1,  "Mi": 2.0},
    "He4-C12":   {"Z1": 2, "Z2": 6,  "Mi": 4.0},
    "C12-Si27":  {"Z1": 6, "Z2": 14, "Mi": 12.0},
    "O16-O16":   {"Z1": 8, "Z2": 8,  "Mi": 16.0},
    "C12-Ar41":  {"Z1": 6, "Z2": 18, "Mi": 12.0},
    "T-Li6":     {"Z1": 1, "Z2": 3,  "Mi": 3.0},
}

# Параметри для Оуна–Робінсона (можеш підправити згідно методички)
oun_params = {
    "D-T":      {"delta": 0.3, "Se0": 1e-16},
    "He4-C12":  {"delta": 1.0, "Se0": 1e-16},   # для He–C часто беруть δ ~ 1
    "C12-Si27": {"delta": 0.3, "Se0": 1e-16},
    "O16-O16":  {"delta": 0.3, "Se0": 1e-16},
    "C12-Ar41": {"delta": 0.3, "Se0": 1e-16},
    "T-Li6":    {"delta": 0.3, "Se0": 1e-16},
}

# ---------- Гранична енергія області малих енергій ----------

def E_max_low_energy(Z1, Mi_amu):
    """Гранична енергія з умови v < v0 Z1^{2/3} (в keV)."""
    Z_pow = Z1**(2.0 / 3.0)
    v_lim = V0_CMS * Z_pow
    M_g = Mi_amu * AMU_TO_G
    E_erg = 0.5 * M_g * v_lim**2
    return E_erg / KEV_TO_ERG

# ---------- Обчислення ΔE(ρ,E) для заданої пари та моделі ----------

def compute_grid(pair_name, model,
                 N_rho=50, N_E=50,
                 rho_max_A=1.0,
                 Emin_fraction=0.05):
    """
    Повертає:
      rho_vals : 1D масив ρ (Å)
      E_vals   : 1D масив E (keV)
      dE       : 2D масив ΔE(E,ρ) форми [N_E, N_rho]
    """
    p = pairs[pair_name]
    Z1, Z2, Mi = p["Z1"], p["Z2"], p["Mi"]

    Emax_keV = E_max_low_energy(Z1, Mi)
    E_vals   = np.linspace(Emax_keV * Emin_fraction, Emax_keV, N_E)
    rho_vals = np.linspace(0.01, rho_max_A, N_rho)

    RHO, EGRID = np.meshgrid(rho_vals, E_vals, indexing="xy")

    if model == "firsov":
        dE = dE_firsov(RHO, Z1, Z2, EGRID, Mi)
    elif model == "kishinevsky":
        a_scr = screening_length_A(Z1, Z2)
        dE = dE_kishinevsky(RHO, Z1, Z2, EGRID, Mi, a_scr)
    elif model == "oun_robinson":
        pars = oun_params[pair_name]
        a_scr = screening_length_A(Z1, Z2)
        dE = dE_oun_robinson(RHO, EGRID, a_scr,
                             pars["delta"], pars["Se0"])
    else:
        raise ValueError("Unknown model: " + model)

    return rho_vals, E_vals, dE

# ---------- Збереження в CSV ----------

def save_csv(pair_name, model, rho_vals, E_vals, dE):
    filename = f"DeltaE_{pair_name}_{model}.csv"
    with open(filename, "w") as f:
        f.write("rho_A,E_keV,DeltaE_keV\n")
        NE = len(E_vals)
        NR = len(rho_vals)
        for j in range(NE):
            for i in range(NR):
                f.write(f"{rho_vals[i]:.6g},{E_vals[j]:.6g},{dE[j, i]:.6g}\n")
    print("CSV saved:", filename)

# ---------- Побудова 3D-поверхні та збереження PNG ----------

def plot_surface(pair_name, model, rho_vals, E_vals, dE):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 – потрібно для 3D

    RHO, EGRID = np.meshgrid(rho_vals, E_vals, indexing="xy")

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(RHO, EGRID, dE, linewidth=0, antialiased=True)

    ax.set_xlabel("ρ, Å")
    ax.set_ylabel("E, keV")
    ax.set_zlabel("ΔE, keV")
    ax.set_title(f"{pair_name} – {model}")

    fig.tight_layout()
    fig.savefig(f"DeltaE_{pair_name}_{model}.png", dpi=150)
    plt.close(fig)

# ---------- Автоматичний прогін по всіх парах і моделях ----------

if __name__ == "__main__":
    models = ["firsov", "kishinevsky", "oun_robinson"]

    for pname in pairs.keys():
        for m in models:
            rho, E, dE = compute_grid(pname, m)
            save_csv(pname, m, rho, E, dE)
            plot_surface(pname, m, rho, E, dE)

    print("Готово: CSV і PNG файли створені в поточній папці.")
