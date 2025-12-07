import pandas as pd
import matplotlib.pyplot as plt
import glob
import os

# Якщо хочеш відсікти дуже малі кути (щоб не було довгих нулів на графіку),
# постав FILTER_SMALL = True
FILTER_SMALL = False
THETA_MIN_DEG = 1.0  # поріг у градусах

files = glob.glob("*.csv")

if not files:
    print("CSV-файлів не знайдено. Спочатку запустіть scattering.")
    raise SystemExit

for f in files:
    df = pd.read_csv(f)
    required_cols = {"E_keV", "B", "sin2_half", "thetaSemi_deg"}
    if not required_cols.issubset(df.columns):
        continue

    base = os.path.splitext(os.path.basename(f))[0]

    # --- графік sin²(θ/2) ---
    plt.figure(figsize=(8, 5))
    for E in sorted(df["E_keV"].unique()):
        dfE = df[df["E_keV"] == E]
        if FILTER_SMALL:
            dfE = dfE[dfE["thetaSemi_deg"] > THETA_MIN_DEG]
        plt.plot(dfE["B"], dfE["sin2_half"], label=f"E={E:.0f} keV")

    plt.title(base.replace("_", " ") + "  (sin²)")
    plt.xlabel("B = p/a")
    plt.ylabel("sin²(θ/2)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(base + "_sin2.png", dpi=200)
    plt.close()

    # --- графік θ(B) у градусах ---
    plt.figure(figsize=(8, 5))
    for E in sorted(df["E_keV"].unique()):
        dfE = df[df["E_keV"] == E]
        if FILTER_SMALL:
            dfE = dfE[dfE["thetaSemi_deg"] > THETA_MIN_DEG]
        plt.plot(dfE["B"], dfE["thetaSemi_deg"], label=f"E={E:.0f} keV")

    plt.title(base.replace("_", " ") + "  (theta)")
    plt.xlabel("B = p/a")
    plt.ylabel("θ, градуси")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(base + "_theta.png", dpi=200)
    plt.close()

    print(f"Графіки збережено: {base}_sin2.png, {base}_theta.png")

print("Готово.")
