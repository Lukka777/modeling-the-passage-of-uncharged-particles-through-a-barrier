// lab3_direction_update_validated.cpp
#include <bits/stdc++.h>
using namespace std;

struct Vec3 {
    double x, y, z;
    Vec3() : x(0), y(0), z(0) {}
    Vec3(double X,double Y,double Z):x(X),y(Y),z(Z){}
    Vec3 operator+(const Vec3& o) const { return {x+o.x, y+o.y, z+o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x-o.x, y-o.y, z-o.z}; }
    Vec3 operator*(double k) const { return {k*x, k*y, k*z}; }
};

static inline double dot(const Vec3& a, const Vec3& b){ return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline double norm2(const Vec3& v){ return dot(v,v); }
static inline double norm(const Vec3& v){ return std::sqrt(max(0.0, norm2(v))); }
static inline Vec3 normalize(const Vec3& v){
    double s = norm(v);
    return (s==0)? Vec3(0,0,0) : v*(1.0/s);
}

Vec3 update_direction(const Vec3& omega_prev_unit, double theta_rad, optional<double> phi_rad) {
    const double mu = cos(theta_rad);
    const double s = sqrt(max(0.0, 1.0 - mu*mu)); // sin θ

    // Будуємо ортонормований базис: e3 = напрямок, e1 ⟂ e3, e2 = e3 × e1
    Vec3 e3 = omega_prev_unit;
    Vec3 arbitrary = (fabs(e3.z) < 0.9) ? Vec3(0,0,1) : Vec3(0,1,0);
    Vec3 e1 = normalize(Vec3(
        arbitrary.y*e3.z - arbitrary.z*e3.y,
        arbitrary.z*e3.x - arbitrary.x*e3.z,
        arbitrary.x*e3.y - arbitrary.y*e3.x
    ));
    Vec3 e2 = Vec3(
        e3.y*e1.z - e3.z*e1.y,
        e3.z*e1.x - e3.x*e1.z,
        e3.x*e1.y - e3.y*e1.x
    );

    // φ
    static thread_local mt19937_64 rng{random_device{}()};
    uniform_real_distribution<double> U(0.0, 2.0*M_PI);
    double phi = phi_rad.has_value() ? *phi_rad : U(rng);

    // Ω_i = sinθ cosφ * e1 + sinθ sinφ * e2 + cosθ * e3
    Vec3 w = e1*(s*std::cos(phi)) + e2*(s*std::sin(phi)) + e3*mu;
    return normalize(w);
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cout.setf(std::ios::fixed);
    cout << setprecision(6);

    // 1) Вивести допустимі діапазони
    cout << "Допустимі значення вводу:\n"
         << "  Ωx Ωy Ωz — довільні дійсні, але вектор не повинен бути нульовим;\n"
         << "              перед обчисленнями він буде нормалізований до довжини 1.\n"
         << "  θ (у градусах) — у [0, 180].\n"
         << "  φ (у градусах, необов'язковий) — у [0, 360). Якщо не введено — береться випадково.\n\n"
         << "Введіть: Ωx Ωy Ωz θ_deg [φ_deg]\n" 
         << std::flush; // <-- додано: змиваємо буфер перед читанням

    // 2) Зчитування 4 або 5 значень
    string line;
    if(!getline(cin, line)) {
        cerr << "Помилка: не вдалося зчитати рядок.\n";
        return 1;
    }
    stringstream ss(line);
    double ox, oy, oz, theta_deg;
    optional<double> phi_deg;
    if(!(ss >> ox >> oy >> oz >> theta_deg)) {
        cerr << "Помилка: очікується щонайменше 4 числа: Ωx Ωy Ωz θ_deg.\n";
        return 1;
    }
    double tmp;
    if (ss >> tmp) phi_deg = tmp; // є п'яте число — φ

    // 3) Перевірки
    bool ok = true;
    const double EPS = 1e-12;

    Vec3 omega_raw{ox, oy, oz};
    double len = norm(omega_raw);
    if (len <= EPS) {
        cerr << "Невалідно: напрямний вектор нульовий. Має бути ненульовий.\n";
        ok = false;
    }

    if (!(theta_deg >= 0.0 && theta_deg <= 180.0)) {
        cerr << "Невалідно: θ=" << theta_deg << "° не у діапазоні [0, 180].\n";
        ok = false;
    }

    if (phi_deg.has_value() && !(*phi_deg >= 0.0 && *phi_deg < 360.0)) {
        cerr << "Невалідно: φ=" << *phi_deg << "° не у діапазоні [0, 360).\n";
        ok = false;
    }

    if (!ok) return 2;

    // 4) Нормалізація та інформативний вивід
    Vec3 omega_prev = normalize(omega_raw);
    cout << "Вхідний напрямок після нормалізації: "
         << "(" << omega_prev.x << ", " << omega_prev.y << ", " << omega_prev.z << ")\n";
    cout << "Його довжина: " << norm(omega_prev) << "\n";

    // 5) Обчислення нового напрямку
    double theta = theta_deg * M_PI / 180.0;
    optional<double> phi_rad;
    if (phi_deg.has_value()) phi_rad = (*phi_deg) * M_PI / 180.0;

    Vec3 omega_new = update_direction(omega_prev, theta, phi_rad);

    // 6) Результат
    cout << "Нові напрямні косинуси (Ωx, Ωy, Ωz): "
         << omega_new.x << " " << omega_new.y << " " << omega_new.z << "\n";

    // Додатково: покажемо, у якому діапазоні можуть бути компоненти виходу
    cout << "\nДовідка: компоненти результату завжди в межах [-1, 1], "
            "а довжина вектора = 1.\n";

    return 0;
}
 //------------------------------------------------------------------------------------------------------
 // g++ -std=gnu++17 -O2 -Wall -Wextra lab3_direction_update_validated.cpp -o dir_update && ./dir_update
 //-----------------------------------------------------------------------------------------------------
