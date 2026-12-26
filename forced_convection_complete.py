import numpy as np
import matplotlib.pyplot as plt

"""
FORCED CONVECTION - AIR FLOW IN A SMOOTH CIRCULAR TUBE
Educational engineering model.

Model assumptions:
- Ideal-gas air.
- Constant properties evaluated at bulk temperature.
- Fully developed internal flow approximations.
- Laminar: Nu = 3.66 (constant wall temperature approximation).
- Turbulent: Dittus-Boelter, valid approximately for Re >= 10,000,
  0.7 <= Pr <= 160, L/D sufficiently large.
- Transitional region: Gnielinski correlation for 3,000 <= Re <= 10,000
  (approximate; friction factor is Petukhov smooth-tube expression).
- Darcy-Weisbach pressure loss.
- Heat transfer rate uses Newton's cooling law for a specified wall/bulk
  temperature difference. This is not a full conjugate heat-transfer CFD model.
"""

# ---------------- USER INPUTS ----------------
D = 0.020                 # Tube inner diameter [m]
L = 1.0                   # Tube length [m]
T_wall_C = 100.0          # Wall temperature [degC]
T_bulk_C = 50.0           # Bulk air temperature [degC]
P_abs = 101325.0          # Absolute pressure [Pa]
V_in = 5.0                # Mean inlet velocity [m/s]
roughness = 0.0           # Absolute roughness [m]; 0 for smooth tube

# Air constants
R_AIR = 287.05            # [J/(kg K)]
CP_AIR = 1006.0           # [J/(kg K)]
G = 9.81                  # [m/s^2]

def air_properties(T_K, P_Pa):
    """Approximate dry-air properties at temperature T [K] and pressure P [Pa]."""
    if T_K <= 0 or P_Pa <= 0:
        raise ValueError("Absolute temperature and pressure must be positive.")

    rho = P_Pa / (R_AIR * T_K)  # ideal gas density [kg/m^3]

    # Sutherland equation for dynamic viscosity [Pa.s]
    mu = 1.458e-6 * T_K**1.5 / (T_K + 110.4)

    # Approximate thermal conductivity [W/(m K)]
    k = 0.0241 * (T_K / 273.15)**0.9

    # Approximate specific heat and Prandtl number
    cp = CP_AIR
    Pr = mu * cp / k

    return rho, mu, k, cp, Pr

def friction_factor_darcy(Re, relative_roughness=0.0):
    """Darcy friction factor."""
    if Re <= 0:
        return np.nan
    if Re < 2300:
        return 64.0 / Re
    # Haaland approximation for turbulent flow
    return (-1.8 * np.log10((relative_roughness / 3.7)**1.11
                            + 6.9 / Re))**-2

def nusselt_number(Re, Pr, D, L):
    """Return Nu and flow-regime label using standard approximate correlations."""
    if Re <= 0:
        return np.nan, "Invalid"
    if Re < 2300:
        # Fully developed laminar flow, constant wall temperature
        return 3.66, "Laminar"
    if Re < 3000:
        return np.nan, "Transition (correlation uncertain)"
    if Re <= 10000:
        # Gnielinski correlation
        f = (0.79 * np.log(Re) - 1.64)**-2
        numerator = (f / 8.0) * (Re - 1000.0) * Pr
        denominator = 1.0 + 12.7 * np.sqrt(f / 8.0) * (Pr**(2.0/3.0) - 1.0)
        return numerator / denominator, "Transition / Gnielinski"
    # Dittus-Boelter: fluid being heated
    Nu = 0.023 * Re**0.8 * Pr**0.4
    return Nu, "Turbulent / Dittus-Boelter"

def calculate(T_bulk_C, P_Pa, V, D, L, T_wall_C, roughness=0.0):
    T = T_bulk_C + 273.15
    rho, mu, k, cp, Pr = air_properties(T, P_Pa)
    area = np.pi * D**2 / 4.0
    Re = rho * V * D / mu
    Nu, regime = nusselt_number(Re, Pr, D, L)
    h = Nu * k / D if np.isfinite(Nu) else np.nan

    mdot = rho * V * area
    f = friction_factor_darcy(Re, roughness / D)
    delta_p = f * (L / D) * (rho * V**2 / 2.0)
    delta_p_minor_ignored = True

    q_dot = h * (np.pi * D * L) * (T_wall_C - T_bulk_C) if np.isfinite(h) else np.nan

    return {
        "rho": rho, "mu": mu, "k": k, "cp": cp, "Pr": Pr,
        "Re": Re, "Nu": Nu, "h": h, "regime": regime,
        "mdot": mdot, "friction_factor": f,
        "delta_p": delta_p, "q_dot": q_dot,
        "area": area
    }

def print_results(title, result):
    print("\n" + title)
    print("-" * 58)
    for key, label, unit in [
        ("rho", "Density", "kg/m^3"),
        ("mu", "Dynamic viscosity", "Pa.s"),
        ("k", "Thermal conductivity", "W/(m K)"),
        ("Pr", "Prandtl number", "-"),
        ("Re", "Reynolds number", "-"),
        ("Nu", "Nusselt number", "-"),
        ("h", "Convection coefficient", "W/(m^2 K)"),
        ("mdot", "Mass flow rate", "kg/s"),
        ("friction_factor", "Darcy friction factor", "-"),
        ("delta_p", "Pressure drop", "Pa"),
        ("q_dot", "Heat transfer rate (Newton law)", "W")
    ]:
        value = result[key]
        if np.isfinite(value):
            print(f"{label:32s}: {value:12.5g} {unit}")
        else:
            print(f"{label:32s}: Not estimated")
    print(f"{'Flow regime':32s}: {result['regime']}")

def make_plots():
    # 1) Temperature effect: fixed pressure and fixed mean velocity
    temperatures = np.linspace(20, 150, 100)
    h_T = []
    rho_T = []
    Re_T = []
    for temp in temperatures:
        r = calculate(temp, P_abs, V_in, D, L, T_wall_C)
        h_T.append(r["h"])
        rho_T.append(r["rho"])
        Re_T.append(r["Re"])

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].plot(temperatures, rho_T)
    ax[0].set(xlabel="Bulk air temperature [°C]", ylabel="Density [kg/m³]",
              title="Temperature effect on density")
    ax[1].plot(temperatures, Re_T)
    ax[1].set(xlabel="Bulk air temperature [°C]", ylabel="Reynolds number",
              title="Temperature effect on Reynolds")
    ax[2].plot(temperatures, h_T)
    ax[2].set(xlabel="Bulk air temperature [°C]", ylabel="h [W/m².K]",
              title="Temperature effect on h")
    for a in ax:
        a.grid(True)
    fig.tight_layout()

    # 2) Velocity effect
    velocities = np.linspace(0.5, 20, 120)
    h_V, dp_V, Re_V = [], [], []
    for vel in velocities:
        r = calculate(T_bulk_C, P_abs, vel, D, L, T_wall_C)
        h_V.append(r["h"])
        dp_V.append(r["delta_p"])
        Re_V.append(r["Re"])

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].plot(velocities, Re_V)
    ax[0].set(xlabel="Mean velocity [m/s]", ylabel="Reynolds number",
              title="Velocity effect on Reynolds")
    ax[1].plot(velocities, h_V)
    ax[1].set(xlabel="Mean velocity [m/s]", ylabel="h [W/m².K]",
              title="Velocity effect on h")
    ax[2].plot(velocities, dp_V)
    ax[2].set(xlabel="Mean velocity [m/s]", ylabel="Pressure drop [Pa]",
              title="Velocity effect on pressure loss")
    for a in ax:
        a.grid(True)
    fig.tight_layout()

    # 3) Pressure effect at fixed temperature and fixed velocity
    pressures_bar = np.linspace(1.0, 5.0, 100)
    h_P, rho_P, Re_P = [], [], []
    for pbar in pressures_bar:
        r = calculate(T_bulk_C, pbar * 1e5, V_in, D, L, T_wall_C)
        h_P.append(r["h"])
        rho_P.append(r["rho"])
        Re_P.append(r["Re"])

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].plot(pressures_bar, rho_P)
    ax[0].set(xlabel="Absolute pressure [bar]", ylabel="Density [kg/m³]",
              title="Pressure effect on density")
    ax[1].plot(pressures_bar, Re_P)
    ax[1].set(xlabel="Absolute pressure [bar]", ylabel="Reynolds number",
              title="Pressure effect on Reynolds")
    ax[2].plot(pressures_bar, h_P)
    ax[2].set(xlabel="Absolute pressure [bar]", ylabel="h [W/m².K]",
              title="Pressure effect on h")
    for a in ax:
        a.grid(True)
    fig.tight_layout()

    plt.show()

def main():
    if D <= 0 or L <= 0 or V_in <= 0:
        raise ValueError("Diameter, length and velocity must be positive.")

    result = calculate(T_bulk_C, P_abs, V_in, D, L, T_wall_C, roughness)
    print_results("BASE CASE: FORCED CONVECTION IN A TUBE", result)

    print("\nMODEL NOTES")
    print("-" * 58)
    print("Pressure is absolute pressure.")
    print("Temperature entered in °C; calculations use K.")
    print("Pressure-drop estimate includes wall friction only.")
    print("Minor losses, compressibility effects and property variation")
    print("along the tube are not fully modelled.")
    print("At Re < 2300, Nu=3.66 is a simplified fully-developed laminar model.")
    print("For 2300-3000, the heat-transfer correlation is left undefined.")
    print("Use a more detailed model for design or high-accuracy predictions.")

    make_plots()

if __name__ == "__main__":
    main()
