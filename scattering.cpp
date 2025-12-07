#include <iostream>
#include <cmath>
#include <fstream>
#include <vector>
#include <string>
#include <iomanip>

// ---------- Константи ----------
const double PI = 3.141592653589793;
const double RAD2DEG = 180.0 / PI;

// ---------- Структури ----------
struct Potential {
    std::string name;     // "Moller", "VHB", "Universal"
    double alpha, beta;   // з табл.2 (зараз лише як "лейбл" типу потенціалу)
    std::vector<double> C;// C1..C5 з табл.3
};

struct IonPair {
    std::string ion1, ion2;
    double Z1, Z2, M1, M2;
};

struct AngleResult {
    double diff;       // |theta - target|
    double B;          // значення B
    double theta_deg;  // θ(обчисл) у градусах
    double sin2;       // sin²(θ/2)
    double E;          // енергія (для авто-режиму)
};

// ---------- Зведена енергія ε ----------
// Ліндхардівська енергія ε(E; Z1,Z2,M1,M2)
double reducedEnergy(double E_keV, const IonPair &P) {
    double Z1 = P.Z1;
    double Z2 = P.Z2;
    double M1 = P.M1;
    double M2 = P.M2;

    double num   = 32.53 * M2 * E_keV;
    double denom = Z1 * Z2 * (M1 + M2)
                 * (std::pow(Z1, 0.23) + std::pow(Z2, 0.23));

    if (denom <= 0.0) return 0.0;
    return num / denom;
}

// ---------- Формули ----------

// (5) Кулонівське розсіяння (резерфордівське)
double thetaCoulomb(double eps, double B) {
    if (eps <= 0.0) return 0.0;

    // tan(θ/2) ~ 1 / (2 ε B) → використовуємо еквівалентний запис через sin
    double arg = 1.0 / (1.0 + std::pow(2.0 * eps * B, 2));
    if (arg < 0.0) arg = 0.0;
    if (arg > 1.0) arg = 1.0;

    double theta = 2.0 * std::asin(std::sqrt(arg)); // 0..pi
    return theta;
}

// (20) Імпульсне наближення
double thetaImpulse(double eps, double B) {
    if (eps <= 0.0) return 0.0;
    if (B <= 0.0)  return 0.0;   // B=0 — проста заглушка

    double t = 0.0;
    if (B <= 1.0) {
        t = 1.012 / B * std::exp(-0.356 * B);
    } else if (B <= 2.0) {
        t = 0.707 * std::pow(B, -1.78);
    } else if (B <= 20.0) {
        t = 0.05 * std::exp(-0.308 * B) + 1.306 * std::exp(-1.012 * B);
    } else {
        t = 0.0;
    }

    double theta = t / eps;
    if (theta < 0.0) theta = 0.0;
    if (theta > PI)  theta = PI;
    return theta; // радіани
}

// Напівемпірична формула:
// Плавна інтерполяція між кулонівською формулою (5)
// та імпульсним наближенням (20).
//  - при малих ε → θ ≈ θ_Coulomb
//  - при великих ε → θ ≈ θ_Impulse
// Параметри потенціалу (alpha, beta, C[0..4])
// використовуються лише для невеликої різниці між типами потенціалів.
double thetaSemiEmpirical(double eps, double B,
                          double alpha, double beta,
                          const std::vector<double> &C) {
    (void)alpha;
    (void)beta;

    if (eps <= 0.0) return 0.0;

    // 1) кути за кулоном і імпульсним наближенням
    double thC = thetaCoulomb(eps, B);
    double thI = thetaImpulse(eps, B);

    // 2) енергія переходу eps0 – трохи залежить від потенціалу
    double eps0 = 10.0;
    if (C.size() >= 4 && C[3] > 0.0) {
        eps0 = C[3];
    }

    // 3) вага: eps << eps0 → g≈1 (кулон), eps >> eps0 → g≈0 (імпульс)
    double ratio = eps / eps0;
    double g = 1.0 / (1.0 + ratio * ratio);  // 0 < g < 1

    // 4) інтерполяція
    double theta = g * thC + (1.0 - g) * thI;

    // 5) фізичний діапазон
    if (theta < 0.0) theta = 0.0;
    if (theta > PI)  theta = PI;

    return theta; // радіани
}

// ---------- Дані з табличок ----------

std::vector<Potential> buildPotentials() {
    return {
        // name, alpha, beta, {C1..C5}
        {"Moller",     0.042,   0.57,  {0.67430, 0.00961, 0.00518, 10.0,    6.314 }},
        {"VHB",        0.0,     0.0,   {0.69905, 0.05534, 0.03235, 10.7985, 6.5508}},
        {"Universal", -0.003,   0.98,  {0.75984, 5.71974, 6.1417,  9.5127,  6.2612}}
    };
}

// пари з завдання
std::vector<IonPair> buildIonPairs() {
    return {
        {"D",    "Ti",   1, 22,  2, 48},
        {"He4",  "C12",  2, 6,   4, 12},
        {"Li7",  "Si",   3, 14,  7, 28},
        {"p",    "O16",  1, 8,   1, 16},
        {"C12",  "Ag41", 6, 47, 12, 107},
        {"T",    "Li6",  1, 3,   3, 6}
    };
}

// енергії з завдання, кеВ
std::vector<double> buildEnergies() {
    // 1, 10, 100 keV; 1, 10 MeV
    return {1.0, 10.0, 100.0, 1000.0, 10000.0};
}

// ---------- Ручний режим ----------
// Одна пара, одна енергія; вивід лише θ≈30,45,60,90

void manualMode(const std::vector<Potential> &pots,
                const std::vector<IonPair> &pairs) {
    std::cout << "РЕЖИМ 1: Ручний розрахунок\n\n";

    // вибір пари
    std::cout << "Оберіть пару йон–атом мішені:\n";
    for (size_t i = 0; i < pairs.size(); ++i) {
        std::cout << " " << i + 1 << ") " << pairs[i].ion1
                  << " - " << pairs[i].ion2 << "\n";
    }
    int pIdx;
    std::cin >> pIdx;
    if (pIdx < 1 || pIdx > (int)pairs.size()) {
        std::cerr << "Неправильний номер пари.\n";
        return;
    }
    const IonPair &P = pairs[pIdx - 1];

    double E;
    std::cout << "\nВведіть енергію йона E (кеВ): ";
    std::cin >> E;

    double Bmax = 2.0;
    double dB;
    std::cout << "Крок по B (рекомендовано 0.05 або 0.1): ";
    std::cin >> dB;

    // зведена енергія
    double eps = reducedEnergy(E, P);

    // цільові кути
    std::vector<double> targetAngles = {30.0, 45.0, 60.0, 90.0};

    // best[pot][angleIndex]
    std::vector<std::vector<AngleResult>> best(
        pots.size(),
        std::vector<AngleResult>(targetAngles.size(),
                                 {1e9, 0.0, 0.0, 0.0, E})
    );

    // готуємо вихідні файли для всіх потенціалів
    std::vector<std::ofstream> outs(pots.size());
    for (size_t i = 0; i < pots.size(); ++i) {
        std::string filename =
            "manual_" + P.ion1 + "_" + P.ion2 + "_" +
            pots[i].name + "_E" + std::to_string((int)E) + ".csv";
        outs[i].open(filename);
        if (!outs[i]) {
            std::cerr << "Не можу відкрити файл " << filename << " для запису.\n";
            continue;
        }
        outs[i] << "E_keV,B,thetaSemi_rad,thetaSemi_deg,"
                << "thetaImp_rad,thetaCoul_rad,sin2_half\n";
        std::cout << "Дані для потенціалу " << pots[i].name
                  << " будуть збережені у файлі: " << filename << "\n";
    }

    // проходимось по B, збираємо найкращі наближення до 30,45,60,90
    for (double B = 0.0; B <= Bmax + 1e-9; B += dB) {
        double thI = thetaImpulse(eps, B); // імпульсне
        double thC = thetaCoulomb(eps, B); // кулонівське

        for (size_t i = 0; i < pots.size(); ++i) {
            if (!outs[i]) continue;

            double thS = thetaSemiEmpirical(eps, B,
                                            pots[i].alpha,
                                            pots[i].beta,
                                            pots[i].C);
            double theta_deg = thS * RAD2DEG;
            double sin2 = std::pow(std::sin(thS / 2.0), 2);

            // збереження в файл
            outs[i] << E << "," << B << ","
                    << thS << "," << theta_deg << ","
                    << thI << "," << thC << ","
                    << sin2 << "\n";

            // оновлення найкращих значень для 30/45/60/90
            for (size_t j = 0; j < targetAngles.size(); ++j) {
                double diff = std::fabs(theta_deg - targetAngles[j]);
                if (diff < best[i][j].diff) {
                    best[i][j].diff      = diff;
                    best[i][j].B         = B;
                    best[i][j].theta_deg = theta_deg;
                    best[i][j].sin2      = sin2;
                    best[i][j].E         = E;
                }
            }
        }
    }

    for (auto &f : outs) {
        if (f.is_open()) f.close();
    }

    // ВИВІД В КОНСОЛЬ тільки цільові кути
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\nПара: " << P.ion1 << "-" << P.ion2
              << ", E = " << E << " keV\n";
    std::cout << "Зведена енергія eps = " << eps << "\n";
    std::cout << "Результати (найближчі до θ = 30°, 45°, 60°, 90°)\n\n";

    for (size_t i = 0; i < pots.size(); ++i) {
        std::cout << "Потенціал: " << pots[i].name << "\n";
        std::cout << "цільова θ,°\tB\t\tθ(обчисл),°\t sin^2(θ/2)\n";
        for (size_t j = 0; j < targetAngles.size(); ++j) {
            const auto &r = best[i][j];
            std::cout << targetAngles[j] << "\t\t"
                      << r.B << "\t"
                      << r.theta_deg << "\t"
                      << r.sin2 << "\n";
        }
        std::cout << "\n";
    }

    std::cout << "Ручний режим завершено.\n";
}

// ---------- Автоматичний режим ----------
// Для всіх пар з завдання + вивід θ≈30,45,60,90 по кожній парі

void automaticMode(const std::vector<Potential> &pots,
                   const std::vector<IonPair> &pairs,
                   const std::vector<double> &energies) {
    std::cout << "РЕЖИМ 2: Автоматичні розрахунки для всіх пар задачі\n\n";

    double Bmax = 2.0;
    double dB   = 0.05;
    std::vector<double> targetAngles = {30.0, 45.0, 60.0, 90.0};

    for (const auto &pair : pairs) {
        std::cout << "\n=== Пара: " << pair.ion1 << "-" << pair.ion2 << " ===\n";

        // best[pot][energyIdx][angleIdx]
        std::vector<std::vector<std::vector<AngleResult>>> best(
            pots.size(),
            std::vector<std::vector<AngleResult>>(
                energies.size(),
                std::vector<AngleResult>(targetAngles.size(),
                                         {1e9, 0.0, 0.0, 0.0, 0.0})
            )
        );

        for (size_t pIdx = 0; pIdx < pots.size(); ++pIdx) {
            const auto &pot = pots[pIdx];

            std::string filename =
                "data_" + pair.ion1 + "_" + pair.ion2 + "_" + pot.name + ".csv";
            std::ofstream fout(filename);
            if (!fout) {
                std::cerr << "Не можу відкрити файл " << filename << " для запису.\n";
                continue;
            }

            fout << "E_keV,B,thetaSemi_rad,thetaSemi_deg,"
                 << "thetaImp_rad,thetaCoul_rad,sin2_half\n";

            for (size_t eIdx = 0; eIdx < energies.size(); ++eIdx) {
                double E   = energies[eIdx];
                double eps = reducedEnergy(E, pair);

                for (double B = 0.0; B <= Bmax + 1e-9; B += dB) {
                    double thS = thetaSemiEmpirical(eps, B,
                                                    pot.alpha, pot.beta, pot.C);
                    double theta_deg = thS * RAD2DEG;
                    double thI = thetaImpulse(eps, B);
                    double thC = thetaCoulomb(eps, B);
                    double sin2 = std::pow(std::sin(thS / 2.0), 2);

                    fout << E << "," << B << ","
                         << thS << "," << theta_deg << ","
                         << thI << "," << thC << ","
                         << sin2 << "\n";

                    // оновлюємо найкращі результати по цільових кутах
                    for (size_t aIdx = 0; aIdx < targetAngles.size(); ++aIdx) {
                        double diff = std::fabs(theta_deg - targetAngles[aIdx]);
                        if (diff < best[pIdx][eIdx][aIdx].diff) {
                            best[pIdx][eIdx][aIdx].diff      = diff;
                            best[pIdx][eIdx][aIdx].B         = B;
                            best[pIdx][eIdx][aIdx].theta_deg = theta_deg;
                            best[pIdx][eIdx][aIdx].sin2      = sin2;
                            best[pIdx][eIdx][aIdx].E         = E;
                        }
                    }
                }
            }

            fout.close();
            std::cout << "Збережено файл: " << filename << "\n";
        }

        // Тепер — КОРОТКИЙ ЗВІТ по цій парі в консоль
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "\nПідсумки для пари " << pair.ion1 << "-" << pair.ion2 << ":\n";

        for (size_t pIdx = 0; pIdx < pots.size(); ++pIdx) {
            std::cout << "\nПотенціал: " << pots[pIdx].name << "\n";
            for (size_t eIdx = 0; eIdx < energies.size(); ++eIdx) {
                std::cout << "E = " << energies[eIdx] << " keV\n";
                std::cout << "цільова θ,°\tB\t\tθ(обчисл),°\t sin^2(θ/2)\n";
                for (size_t aIdx = 0; aIdx < targetAngles.size(); ++aIdx) {
                    const auto &r = best[pIdx][eIdx][aIdx];
                    std::cout << targetAngles[aIdx] << "\t\t"
                              << r.B << "\t"
                              << r.theta_deg << "\t"
                              << r.sin2 << "\n";
                }
                std::cout << "\n";
            }
        }
    }

    std::cout << "\nАвтоматичні розрахунки завершено.\n";
}

// ---------- main ----------

int main() {
    auto potentials = buildPotentials();
    auto pairs      = buildIonPairs();
    auto energies   = buildEnergies();

    std::cout << "Лаба 4. Пружне розсіяння йонів на атомах\n";
    std::cout << "Оберіть режим:\n"
              << " 1) Ручний ввід (одна пара/енергія; Моллер+ВХБ+Універсальний, "
                 "вивід θ≈30,45,60,90)\n"
              << " 2) Автоматично для всіх пар із завдання (файли + короткий звіт)\n"
              << "Ваш вибір: ";

    int mode;
    std::cin >> mode;

    if (mode == 1) {
        manualMode(potentials, pairs);
    } else if (mode == 2) {
        automaticMode(potentials, pairs, energies);
    } else {
        std::cerr << "Невірний вибір режиму.\n";
        return 1;
    }

    std::cout << "\nЩоб побудувати графіки sin^2(θ/2) та θ від B, "
              << "запустіть Python-скрипт plot_scattering.py\n";

    return 0;
}

/*
Компіляція та запуск (Linux/macOS):

    g++ scattering.cpp -o scattering
    ./scattering

Windows (MinGW):

    g++ scattering.cpp -o scattering.exe
    scattering.exe
*/
