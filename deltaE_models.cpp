#include <bits/stdc++.h>
using namespace std;

constexpr double PI = 3.14159265358979323846;

// Конвертори
inline double AngstromToCm(double xA){ return xA*1e-8; }

// Фізичні константи
constexpr double A0_A = 0.52917721092;          // радіус Бора, Å
constexpr double KEV_TO_ERG = 1.602176634e-9;   // 1 keV = 1.602e-9 erg
constexpr double AMU_TO_G  = 1.66053906660e-24; // 1 a.m.u. = 1.6605e-24 g
constexpr double V0_CMS    = 2.187691e8;        // швидкість електрона на орбіті Бора, см/с

// Екранований кулонівський потенціал V(r) у keV, r та a у Å
double screenedCoulombV_keV(double Z1, double Z2, double rA, double aA){
    const double coef_keV_A = 0.014399645; // 14.3996 eV·Å -> 0.0143996 keV·Å
    if(rA<=0) return 0.0;
    if(aA<=0) return coef_keV_A*Z1*Z2/rA; // fallback без екранування
    return coef_keV_A*Z1*Z2*exp(-rA/aA)/rA;
}

// швидкість іона з енергії (класична оцінка), см/с
double ion_speed_from_E(double E_keV, double Mi_amu){
    double E_erg = E_keV * KEV_TO_ERG;
    double M_g   = Mi_amu * AMU_TO_G;
    if(M_g<=0) return 0.0;
    return sqrt(2.0*E_erg/M_g); // cm/s
}

// ---------- Модель Фірсова ----------
double dE_Firsov_keV(double rho_A, int Z1, int Z2, double Ei_keV, double Mi_amu){
    double Zsum = Z1 + Z2;
    double alpha = 1.88e-3 * pow(Zsum, 5.0/3.0) * sqrt( Ei_keV / max(1e-30,Mi_amu) ); // keV
    double beta  = 0.3042 * pow(Zsum, 1.0/3.0); // Å^-1
    double denom = pow(1.0 + beta * rho_A, 5.0);
    return alpha / denom; // keV
}

// ---------- Модель Кишинівського ----------
double dE_Kishinevsky_keV(double rm_A, int Z1, int Z2,
                          double v_cms, double E_keV,
                          double a_screen_A, double Vrm_keV = NAN)
{
    double Zmax = max(Z1,Z2);
    double Zmin = min(Z1,Z2);
    double a0_A = A0_A;

    // Якщо V(rm) не задано — рахуємо за екранованим Кулоном
    double Vrm = isnan(Vrm_keV)
        ? screenedCoulombV_keV(Z1,Z2, rm_A, a_screen_A>0 ? a_screen_A : a0_A)
        : Vrm_keV;

    double num = 3.0*Zmax * (sqrt(Zmax)+sqrt(Zmin))
               * (pow(Zmax,1.0/6.0)+pow(Zmin,1.0/6.0)) * v_cms;

    double denom = pow(
        1.0 + 0.67*sqrt(Zmax) * (rm_A/a0_A)
            * (pow(Zmax,1.0/6.0)+pow(Zmin,1.0/6.0)),
        3.0
    );

    // Поправка (1 - 0.68 V/E), обрізаємо знизу нулем, щоб ΔE не ставала від’ємною
    double bracket = 1.0;
    if(E_keV > 0.0){
        bracket = 1.0 - 0.68*Vrm/E_keV;
        if(bracket < 0.0) bracket = 0.0;
    }

    // Масштабуючий коефіцієнт
    const double SCALE_KISH_KEV = 1e-22;

    return (num/denom) * bracket * SCALE_KISH_KEV; // keV
}

// ---------- Модель Оуна–Робінсона ----------
double dE_OunRobinson_keV(double rm_A, double a_A_angstrom,
                          double delta, double Se_keV_cm2)
{
    // У формулі a в СМ! Переведемо Å -> см
    double a_cm  = AngstromToCm(a_A_angstrom);
    double rm_cm = AngstromToCm(rm_A);
    if(a_cm<=0 || Se_keV_cm2<=0 || delta<=0) return 0.0;

    double exponent = exp( -delta * rm_cm / a_cm );
    double res_keV  = (delta*delta * Se_keV_cm2 * exponent)
                      / ( 2.0 * PI * a_cm * a_cm );
    return res_keV; // keV
}

// ---------- Верхня границя області малих енергій ----------
double E_max_low_energy_keV(int Z1, double Mi_amu){
    // v_max = v0 * Z1^{2/3}
    double Z_pow = pow((double)Z1, 2.0/3.0);
    double v_lim = V0_CMS * Z_pow;          // см/с
    double M_g   = Mi_amu * AMU_TO_G;       // г
    double E_erg = 0.5 * M_g * v_lim*v_lim; // ерг
    return E_erg / KEV_TO_ERG;              // keV
}

// -------------------- Утиліти вводу/виводу --------------------
void print_help(){
    cout <<
R"(Використання:
  1) Обчислити одиночне ΔE:
     ./deltaE single <model> [параметри]

     Моделі та параметри:
       firsov      Z1 Z2 Ei_keV Mi_amu  rho_A
       kishinevsky Z1 Z2 Ei_keV Mi_amu  rm_A  [v_cm_s] [a_screen_A]
       oun_robinson rm_A a_Angstrom delta Se_keV_cm2

  2) Згенерувати CSV для ΔE(ρ,E):
     ./deltaE grid <model> Z1 Z2 Mi_amu  rho_min_A rho_max_A N_rho  E_min_keV E_max_keV N_E  out.csv

  3) Область малих енергій (v < v0 Z1^{2/3}):
     a) Для довільного іона:
        ./deltaE lowE Z1 Mi_amu

     b) Для всіх потрібних пар (D–T, He–C, C–Si, O–O, C–Ar, T–Li):
        ./deltaE lowE
)";
}

// ---------- grid ----------
int cmd_grid(int argc, char** argv){
    if(argc < 13){
        print_help();
        return 1;
    }
    string model = argv[2];
    int Z1 = stoi(argv[3]);
    int Z2 = stoi(argv[4]);
    double Mi = stod(argv[5]);
    double rho_min = stod(argv[6]);
    double rho_max = stod(argv[7]);
    int N_rho = stoi(argv[8]);
    double E_min = stod(argv[9]);
    double E_max = stod(argv[10]);
    int N_E = stoi(argv[11]);
    string out = argv[12];

    double a_extra = 0.0, delta=0.0, Se=0.0;
    int argi = 13;
    if(model=="oun_robinson"){
        if(argc < 16){
            cerr << "Для oun_robinson потрібно a_Angstrom delta Se_keV_cm2\n";
            return 1;
        }
        a_extra = stod(argv[argi++]); // a_Angstrom
        delta   = stod(argv[argi++]);
        Se      = stod(argv[argi++]);
    } else if(model=="kishinevsky"){
        // a_screen_A (Å), опційно
        if(argc >= 14) a_extra = stod(argv[argi++]);
        else a_extra = A0_A;
    }

    ofstream f(out);
    if(!f){
        cerr<<"Не можу відкрити файл для запису: "<<out<<"\n";
        return 1;
    }

    f << "rho_A,E_keV,DeltaE_keV\n";
    for(int i=0;i<N_rho;i++){
        double rho = (N_rho==1)?rho_min : rho_min + (rho_max-rho_min)*i/(N_rho-1);
        for(int j=0;j<N_E;j++){
            double E = (N_E==1)?E_min : E_min + (E_max-E_min)*j/(N_E-1);
            double dE = 0.0;
            if(model=="firsov"){
                dE = dE_Firsov_keV(rho, Z1, Z2, E, Mi);
            }else if(model=="kishinevsky"){
                double v = ion_speed_from_E(E, Mi);
                dE = dE_Kishinevsky_keV(rho, Z1, Z2, v, E, a_extra);
            }else if(model=="oun_robinson"){
                dE = dE_OunRobinson_keV(rho, a_extra, delta, Se);
            }else{
                cerr << "Невідома модель: " << model << "\n";
                return 1;
            }
            f << fixed << setprecision(6) << rho << "," << E << "," << dE << "\n";
        }
    }
    f.close();
    cerr << "CSV збережено у " << out << "\n";
    return 0;
}

// ---------- single ----------
int cmd_single(int argc, char** argv){
    if(argc < 4){
        print_help();
        return 1;
    }
    string model = argv[2];
    cout.setf(std::ios::fixed);
    cout<<setprecision(6);

    if(model=="firsov"){
        if(argc < 8){ print_help(); return 1; }
        int Z1 = stoi(argv[3]);
        int Z2 = stoi(argv[4]);
        double Ei = stod(argv[5]);
        double Mi = stod(argv[6]);
        double rho = stod(argv[7]);
        double dE = dE_Firsov_keV(rho, Z1, Z2, Ei, Mi);
        cout << "ΔE_Firsov = " << dE << " keV\n";
        return 0;
    }
    else if(model=="kishinevsky"){
        if(argc < 8){ print_help(); return 1; }
        int Z1 = stoi(argv[3]);
        int Z2 = stoi(argv[4]);
        double Ei = stod(argv[5]);
        double Mi = stod(argv[6]);
        double rmA = stod(argv[7]);

        double v        = (argc >= 9)  ? stod(argv[8]) : ion_speed_from_E(Ei, Mi);
        double a_screen = (argc >= 10) ? stod(argv[9]) : A0_A;

        double dE = dE_Kishinevsky_keV(rmA, Z1, Z2, v, Ei, a_screen);
        cout << "ΔE_Kishinevsky = " << dE << " keV\n";
        return 0;
    }
    else if(model=="oun_robinson"){
        if(argc < 7){ print_help(); return 1; }
        double rmA   = stod(argv[3]);
        double aA    = stod(argv[4]);
        double delta = stod(argv[5]);
        double Se    = stod(argv[6]);
        double dE = dE_OunRobinson_keV(rmA, aA, delta, Se);
        cout << "ΔE_OunRobinson = " << dE << " keV\n";
        return 0;
    }else{
        print_help();
        return 1;
    }
}

// ---------- lowE ----------
int cmd_lowE(int argc, char** argv){
    cout.setf(std::ios::fixed);
    cout<<setprecision(3);

    // Варіант: довільний іон
    if(argc == 4){
        int Z1 = stoi(argv[2]);
        double Mi = stod(argv[3]);
        double Emax = E_max_low_energy_keV(Z1, Mi);
        double Z_pow = pow((double)Z1, 2.0/3.0);
        double v_lim = V0_CMS * Z_pow;
        cout << "Іон: Z1=" << Z1 << ", M1=" << Mi << " a.е.м.\n";
        cout << "v_max = v0 * Z1^{2/3} = " << v_lim << " см/с\n";
        cout << "E_max (межа малих енергій) = " << Emax << " keV\n";
        return 0;
    }

    // Без аргументів — друкуємо табличку для всіх потрібних пар
    cout << "Пари іон–мішень та верхня межа області малих енергій (v < v0 Z1^{2/3}):\n\n";
    cout << "Пара\tІон(Z1,M1)\t\tv_max [см/с]\tE_max [keV]\n";

    struct PairInfo{ const char* name; int Z1; double M1; };
    vector<PairInfo> pairs = {
        {"D-T",      1, 2.0},
        {"He4-C12",  2, 4.0},
        {"C12-Si27", 6, 12.0},
        {"O16-O16",  8, 16.0},
        {"C12-Ar41", 6, 12.0},
        {"T-Li6",    1, 3.0}
    };

    for(const auto &p : pairs){
        double Emax = E_max_low_energy_keV(p.Z1, p.M1);
        double Z_pow = pow((double)p.Z1, 2.0/3.0);
        double v_lim = V0_CMS * Z_pow;
        cout << p.name << "\tZ1=" << p.Z1 << ", M1=" << p.M1
             << "\t" << v_lim << "\t" << Emax << "\n";
    }

    return 0;
}

// ---------- main ----------
int main(int argc, char** argv){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    if(argc<2){
        print_help();
        return 0;
    }
    string mode = argv[1];
    if(mode=="single") return cmd_single(argc, argv);
    if(mode=="grid")   return cmd_grid(argc, argv);
    if(mode=="lowE")   return cmd_lowE(argc, argv);
    print_help();
    return 0;
}
