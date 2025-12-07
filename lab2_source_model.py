import numpy as np
import plotly.graph_objects as go

# ----------------- генератори координат ----------------- #

def sample_disk(R, N):
    """Рівномірно в площинному диску радіуса R (z = 0)."""
    u = np.random.rand(N)
    r = R * np.sqrt(u)          # інверсія для площі
    phi = 2 * np.pi * np.random.rand(N)
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    z = np.zeros(N)
    return np.vstack((x, y, z)).T


def sample_sphere_volume(R, N):
    """Рівномірно в об'ємі кулі радіуса R."""
    u = np.random.rand(N)
    r = R * np.cbrt(u)          # r^3 ~ U(0, R^3)
    dirs = sample_isotropic_dirs(N)
    return dirs * r[:, None]


def sample_cylinder(R, H, N):
    """Рівномірно в об'ємі циліндра радіуса R та висоти H (вісь z)."""
    u = np.random.rand(N)
    r = R * np.sqrt(u)
    phi = 2 * np.pi * np.random.rand(N)
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    z = H * (np.random.rand(N) - 0.5)   # від -H/2 до H/2
    return np.vstack((x, y, z)).T


def sample_spherical_shell(R1, R2, N):
    """Рівномірно в об'ємі сферичного шару між R1 та R2."""
    u = np.random.rand(N)
    r1_3 = R1 ** 3
    r2_3 = R2 ** 3
    r = (r1_3 + (r2_3 - r1_3) * u) ** (1/3)
    dirs = sample_isotropic_dirs(N)
    return dirs * r[:, None]

# ----------------- генератори напрямків ----------------- #

def sample_isotropic_dirs(N):
    """Ізотропний розподіл напрямків на одиничній сфері."""
    u = np.random.rand(N)
    v = np.random.rand(N)
    cos_theta = 2 * u - 1
    theta = np.arccos(cos_theta)
    phi = 2 * np.pi * v
    sin_theta = np.sin(theta)
    x = sin_theta * np.cos(phi)
    y = sin_theta * np.sin(phi)
    z = cos_theta
    return np.vstack((x, y, z)).T


def sample_cone_dirs(N, theta_max_deg, omega0_theta_deg=0.0, omega0_phi_deg=0.0):
    """
    Рівномірний розподіл напрямків у конусі півкута theta_max_deg
    навколо напряму Ω0 (заданого полярними кутами omega0_theta, omega0_phi).
    """
    theta_max = np.deg2rad(theta_max_deg)

    # 1. генеруємо напрями в конусі навколо осі z
    u = np.random.rand(N)
    phi = 2 * np.pi * np.random.rand(N)
    cos_theta = 1 - u * (1 - np.cos(theta_max))   # рівномірно по тілесному куту
    theta = np.arccos(cos_theta)
    sin_theta = np.sin(theta)

    x = sin_theta * np.cos(phi)
    y = sin_theta * np.sin(phi)
    z = cos_theta
    dirs = np.vstack((x, y, z)).T   # це конус навколо (0,0,1)

    # 2. обертаємо так, щоб (0,0,1) перейшло в Ω0
    theta0 = np.deg2rad(omega0_theta_deg)
    phi0 = np.deg2rad(omega0_phi_deg)

    n0 = np.array([
        np.sin(theta0) * np.cos(phi0),
        np.sin(theta0) * np.sin(phi0),
        np.cos(theta0)
    ])

    z_axis = np.array([0.0, 0.0, 1.0])

    # якщо Ω0 ≈ z, обертати не треба
    if np.allclose(n0, z_axis):
        return dirs

    # вісь обертання
    axis = np.cross(z_axis, n0)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-12:
        return dirs
    axis = axis / axis_norm
    angle = np.arccos(np.clip(np.dot(z_axis, n0), -1.0, 1.0))

    # матриця повороту за формулою Родріґеса
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    I = np.eye(3)
    R = I * np.cos(angle) + np.sin(angle) * K + (1 - np.cos(angle)) * np.outer(axis, axis)

    return dirs @ R.T

# ----------------- візуалізація ----------------- #

def plot_points(points, title="Points", color="blue"):
    """3D scatter, який можна крутити мишкою (plotly)."""
    fig = go.Figure(data=[go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode='markers',
        marker=dict(size=3, color=color, opacity=0.7)
    )])
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
            aspectmode="data"
        )
    )
    fig.show()


def plot_dirs(dirs, scale=1.0, title="Directions"):
    """Напрямки як точки на одиничній (або масштабованій) сфері."""
    pts = dirs * scale
    plot_points(pts, title=title, color="red")

# ----------------- консольні інструкції ----------------- #

def print_instructions():
    print("=" * 70)
    print(" Лабораторна №2: МОДЕЛЮВАННЯ ФУНКЦІЇ ДЖЕРЕЛА")
    print("=" * 70)
    print("Ця програма генерує випадкові початкові координати та напрямки")
    print("частинок для різних типів джерел і показує результат у 3D.")
    print()
    print("Що робить програма:")
    print(" 1) Запитує кількість частинок N.")
    print(" 2) Дозволяє обрати геометрію джерела:")
    print("      - плоский диск, куля, циліндр або сферичний шар;")
    print(" 3) На основі методу оберненої функції генерує координати r0;")
    print(" 4) Далі обираєте тип напрямків:")
    print("      - ізотропний (усі напрямки однаково ймовірні);")
    print("      - обмежений конус навколо напряму Ω0 (тілесний кут ΔΩ);")
    print(" 5) Відкриваються інтерактивні 3D-графіки (Plotly):")
    print("      - їх можна крутити мишкою, масштабувати, зберігати як PNG.")
    print()
    print("Підказка:")
    print("  - якщо просто натиснути Enter, будуть використані значення за замовчуванням;")
    print("  - одиниці довжин тут умовні (можна вважати R=1 → диск радіуса 1 см тощо).")
    print("=" * 70)
    print()


# ----------------- CLI-меню ----------------- #

def choose_geometry():
    print("Оберіть геометрію джерела (форму області, де народжуються частинки):")
    print(" 1 - плоский диск радіуса R (в площині z=0)")
    print(" 2 - куля радіуса R")
    print(" 3 - циліндр радіуса R і висоти H (вісь уздовж z)")
    print(" 4 - сферичний шар з радіусами R1, R2 (R1 < R2)")
    choice = int(input("Ваш вибір [1-4]: "))
    return choice


def main():
    np.random.seed()  # можна зафіксувати, якщо треба відтворюваність

    print_instructions()

    # --- Крок 1: кількість частинок ---
    N = int(input("Кількість частинок N (наприклад 5000, Enter = 5000): ") or "5000")

    # --- Крок 2: геометрія джерела ---
    geom = choose_geometry()

    if geom == 1:
        print("\nОбрано: плоский диск.")
        R = float(input("  Введіть R (радіус диска), наприклад 1.0: ") or "1.0")
        positions = sample_disk(R, N)
        title_pos = f"Плоский диск, R={R}"
    elif geom == 2:
        print("\nОбрано: куля.")
        R = float(input("  Введіть R (радіус кулі), наприклад 1.0: ") or "1.0")
        positions = sample_sphere_volume(R, N)
        title_pos = f"Куля, R={R}"
    elif geom == 3:
        print("\nОбрано: циліндр.")
        R = float(input("  Введіть R (радіус циліндра), наприклад 1.0: ") or "1.0")
        H = float(input("  Введіть H (висота циліндра), наприклад 2.0: ") or "2.0")
        positions = sample_cylinder(R, H, N)
        title_pos = f"Циліндр, R={R}, H={H}"
    elif geom == 4:
        print("\nОбрано: сферичний шар.")
        R1 = float(input("  Внутрішній радіус R1, наприклад 1.0: ") or "1.0")
        R2 = float(input("  Зовнішній радіус R2, наприклад 2.0: ") or "2.0")
        positions = sample_spherical_shell(R1, R2, N)
        title_pos = f"Сферичний шар, R1={R1}, R2={R2}"
    else:
        print("Невірний вибір геометрії.")
        return

    # --- Крок 3: тип напрямків ---
    print("\nОберіть тип розподілу НАПРЯМКІВ вильоту частинок:")
    print(" 1 - ізотропне джерело (по всій сфері)")
    print(" 2 - джерело в конусі навколо Ω0 (обмежений тілесний кут)")
    dchoice = int(input("Ваш вибір [1-2]: "))

    if dchoice == 1:
        print("\nОбрано: ізотропний розподіл напрямків.")
        dirs = sample_isotropic_dirs(N)
        title_dirs = "Ізотропний розподіл напрямків"
    elif dchoice == 2:
        print("\nОбрано: конус навколо заданого напрямку Ω0.")
        theta_max_deg = float(input("  Півкут конуса (градуси), наприклад 30: ") or "30")
        print("  Напрямок Ω0 задаємо полярними кутами в градусах:")
        omega_theta = float(input("    θ0 (0° – вздовж +z), наприклад 45: ") or "45")
        omega_phi = float(input("    φ0 (0° вздовж +x), наприклад 0: ") or "0")
        dirs = sample_cone_dirs(N, theta_max_deg, omega_theta, omega_phi)
        title_dirs = f"Конус навколо Ω0 (θ0={omega_theta}°, φ0={omega_phi}°), " \
                     f"півкут={theta_max_deg}°"
    else:
        print("Невірний вибір напрямків.")
        return

    # --- Крок 4: візуалізація ---
    print("\nМалюю 3D-графіки (у вікні браузера / вьювері Plotly):")
    print("  • сині точки — положення джерел (r0);")
    print("  • червоні точки — напрямки (на поверхні одиничної сфери).")
    print("Порада: утримуйте ліву кнопку миші, щоб обертати фігуру; колесо — масштаб.")
    plot_points(positions, title=title_pos, color="blue")
    plot_dirs(dirs, scale=1.0, title=title_dirs)

    # додатково: показати «треки» (позиція + напрямок)
    show_tracks = input("\nПоказати ще й треки (початкова точка + напрямок)? [y/N]: ").lower()
    if show_tracks == "y":
        L = float(input("  Довжина трека (за замовчуванням 0.5): ") or "0.5")
        end_points = positions + dirs * L

        # будуємо масиви для ліній: (start, end, None), (start, end, None), ...
        x_lines = []
        y_lines = []
        z_lines = []
        for p, q in zip(positions, end_points):
            x_lines += [p[0], q[0], None]
            y_lines += [p[1], q[1], None]
            z_lines += [p[2], q[2], None]

        fig = go.Figure()

        # лінії-треки
        fig.add_trace(go.Scatter3d(
            x=x_lines,
            y=y_lines,
            z=z_lines,
            mode="lines",
            line=dict(width=2, color="red"),
            name="Треки"
        ))

        # опціонально: стартові точки (можеш забрати, якщо зайві)
        fig.add_trace(go.Scatter3d(
            x=positions[:, 0],
            y=positions[:, 1],
            z=positions[:, 2],
            mode="markers",
            marker=dict(size=2, color="blue", opacity=0.5),
            name="Початок"
        ))

        fig.update_layout(
            title="Траєкторії (початкова точка + напрямок)",
            scene=dict(aspectmode="data")
        )

        
        fig.show()


    print("\nРоботу програми завершено. Можна запускати ще раз з іншими параметрами ")


if __name__ == "__main__":
    main()
#python3 lab2_source_model.py