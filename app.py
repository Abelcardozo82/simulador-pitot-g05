"""Simulador térmico unidimensional de un tubo Pitot (Revisión 2).

Trabajo Práctico Final - Programación y Análisis Numérico.
Universidad Tecnológica Nacional - Facultad Regional Haedo.
Grupo 05: Madrid López, Samir | Croci, Gonzalo Esteban | Cardozo, Abel Alejandro.
"""

from dataclasses import dataclass

from matplotlib.pyplot import subplots
from numpy import abs as np_abs
from numpy import cosh, empty, full, linspace, max as np_max, pi, sqrt
from streamlit import (
    columns,
    header,
    markdown,
    number_input,
    pyplot,
    set_page_config,
    sidebar,
    slider,
    title,
    warning,
)


# Constantes físicas y geométricas de referencia
# Material: Acero Inoxidable AISI 304 a 300 K (Incropera & DeWitt, Tabla A.1)
LONGITUD = 0.15         # m
DIAMETRO_EXT = 0.015    # m
DIAMETRO_INT = 0.011    # m (espesor de pared adoptado: 2,0 mm)
RHO = 7900.0            # kg/m^3
CP = 477.0              # J/(kg K)
K_TERMICA = 14.9        # W/(m K)
H_CONV = 250.0          # W/(m^2 K)
T_BASE = 15.0           # °C


@dataclass(frozen=True)
class ParametrosPitot:
    """Encapsula las propiedades geométricas y termofísicas del tubo Pitot."""

    longitud: float = LONGITUD
    diametro_ext: float = DIAMETRO_EXT
    diametro_int: float = DIAMETRO_INT
    rho: float = RHO
    cp: float = CP
    k_termica: float = K_TERMICA
    h_conv: float = H_CONV
    t_base: float = T_BASE

    @property
    def area_conductiva(self) -> float:
        """Sección transversal metálica anular [m^2]."""
        return pi * (self.diametro_ext ** 2 - self.diametro_int ** 2) / 4.0

    @property
    def perimetro_mojado(self) -> float:
        """Perímetro exterior expuesto al flujo de aire [m]."""
        return pi * self.diametro_ext

    @property
    def espesor_pared(self) -> float:
        """Longitud característica radial de pared delgada [m]."""
        return (self.diametro_ext - self.diametro_int) / 2.0

    @property
    def difusividad(self) -> float:
        """Difusividad térmica alpha = k / (rho * cp) [m^2/s]."""
        return self.k_termica / (self.rho * self.cp)

    @property
    def numero_biot(self) -> float:
        """Número de Biot transversal Bi = h * e / k [-]."""
        return (self.h_conv * self.espesor_pared) / self.k_termica


def resolver_tridiagonal_thomas(sub, diag, sup, rhs):
    """Resuelve un sistema lineal tridiagonal A*x = rhs en O(N) (Algoritmo de Thomas).

    Estable sin pivoteo por ser la matriz estrictamente diagonalmente dominante.
    """
    n = len(diag)
    c_mod = empty(n - 1, dtype=float)
    d_mod = empty(n, dtype=float)

    c_mod[0] = sup[0] / diag[0]
    d_mod[0] = rhs[0] / diag[0]

    for i in range(1, n - 1):
        denom = diag[i] - sub[i - 1] * c_mod[i - 1]
        c_mod[i] = sup[i] / denom
        d_mod[i] = (rhs[i] - sub[i - 1] * d_mod[i - 1]) / denom

    denom = diag[n - 1] - sub[n - 2] * c_mod[n - 2]
    d_mod[n - 1] = (rhs[n - 1] - sub[n - 2] * d_mod[n - 2]) / denom

    solucion = empty(n, dtype=float)
    solucion[n - 1] = d_mod[n - 1]
    for i in range(n - 2, -1, -1):
        solucion[i] = d_mod[i] - c_mod[i] * solucion[i + 1]

    return solucion


def solucion_analitica_estacionaria(x, t_inf, q_gen, params):
    """Calcula la solución analítica exacta en régimen estacionario (aleta adiabática)."""
    area = params.area_conductiva
    perim = params.perimetro_mojado
    m_aleta = sqrt((params.h_conv * perim) / (params.k_termica * area))
    t_eq = t_inf + q_gen / (params.h_conv * perim)
    return t_eq + (params.t_base - t_eq) * (
        cosh(m_aleta * (params.longitud - x)) / cosh(m_aleta * params.longitud)
    )


def simular_tubo_pitot(
    t_inf,
    q_gen,
    dt,
    tolerancia_tasa,
    nodos=40,
    max_pasos=200000,
    params=None,
):
    """Resuelve la EDP 1D mediante esquema implícito BTCS y Algoritmo de Thomas.

    Aplica Dirichlet en x=0 y Neumann homogénea de 2.do orden (nodo fantasma) en x=L.
    El criterio de parada acota la tasa temporal max|dT/dt| <= tolerancia_tasa [°C/s].
    """
    if params is None:
        params = ParametrosPitot()

    dx = params.longitud / (nodos - 1)
    area = params.area_conductiva
    perim = params.perimetro_mojado
    alpha = params.difusividad

    h_prime = (params.h_conv * perim) / (params.rho * params.cp * area)
    q_prime = q_gen / (params.rho * params.cp * area)

    fourier = (alpha * dt) / (dx ** 2)
    fourier_critico = 0.5 - (dt * h_prime) / 4.0

    x = linspace(0.0, params.longitud, nodos)
    t_actual = full(nodos, t_inf, dtype=float)
    t_actual[0] = params.t_base

    # Diagonales de la matriz tridiagonal constante (BTCS + Neumann 2.do orden)
    beta = 1.0 + 2.0 * fourier + dt * h_prime
    diag_ppal = full(nodos, beta, dtype=float)
    diag_ppal[0] = 1.0

    sub_diag = full(nodos - 1, -fourier, dtype=float)
    sub_diag[-1] = -2.0 * fourier  # Nodo fantasma: T_N = T_{N-2}

    sup_diag = full(nodos - 1, -fourier, dtype=float)
    sup_diag[0] = 0.0

    termino_fuente = dt * (h_prime * t_inf + q_prime)

    paso = 0
    tasa_cambio = tolerancia_tasa + 1.0

    while tasa_cambio > tolerancia_tasa and paso < max_pasos:
        vector_b = t_actual.copy()
        vector_b[1:] += termino_fuente
        vector_b[0] = params.t_base

        t_nuevo = resolver_tridiagonal_thomas(sub_diag, diag_ppal, sup_diag, vector_b)
        tasa_cambio = np_max(np_abs(t_nuevo - t_actual)) / dt
        t_actual = t_nuevo
        paso += 1

    convergio = paso < max_pasos
    tiempo_total = paso * dt

    return {
        "x": x,
        "t_final": t_actual,
        "fourier": fourier,
        "fourier_critico": fourier_critico,
        "tiempo_total": tiempo_total,
        "pasos": paso,
        "convergio": convergio,
    }


def renderizar_aplicacion():
    """Construye la interfaz interactiva en Streamlit."""
    params = ParametrosPitot()

    set_page_config(page_title="Simulación Pitot 1D (Rev. 2)", layout="wide")
    title("Sistema Anti-hielo de Tubo Pitot 1D — Revisión 2")
    markdown(
        "**Desarrollo Numérico (UTN FRH):** Madrid López, Samir | "
        "Croci, Gonzalo Esteban | Cardozo, Abel Alejandro  \n"
        f"**Modelo:** Tubo hueco Acero Inoxidable AISI 304 "
        f"($D_{{\\text{{ext}}}}={params.diametro_ext*1000:.0f}$ mm, "
        f"$D_{{\\text{{int}}}}={params.diametro_int*1000:.0f}$ mm, "
        f"$\\mathrm{{Bi}}={params.numero_biot:.4f} < 0.1$) | "
        "**Esquema:** BTCS + Neumann 2.º orden + Algoritmo de Thomas $O(N)$"
    )

    with sidebar:
        header("Condiciones de Operación")
        t_exterior = slider("Temp. Exterior T∞ (°C)", -60.0, 0.0, -30.0, step=1.0)
        potencia = slider("Generación lineal q_gen (W/m)", 100.0, 1000.0, 400.0, step=10.0)

        header("Discretización y Convergencia")
        n_nodos = slider("Nodos espaciales (N)", 10, 100, 40, step=5)
        dt_in = number_input(
            "Paso temporal Δt (s)",
            min_value=0.005,
            max_value=10.0,
            value=0.20,
            step=0.05,
            format="%.3f",
        )
        tol_in = number_input(
            "Tolerancia tasa |∂T/∂t| (°C/s)",
            min_value=1e-6,
            max_value=1.0,
            value=0.001,
            format="%.6f",
        )

    res = simular_tubo_pitot(
        t_inf=t_exterior,
        q_gen=potencia,
        dt=dt_in,
        tolerancia_tasa=tol_in,
        nodos=n_nodos,
        params=params,
    )

    t_exacta = solucion_analitica_estacionaria(res["x"], t_exterior, potencia, params)
    err_analitico = np_max(np_abs(res["t_final"] - t_exacta))

    c1, c2, c3, c4 = columns(4)
    c1.metric("Tiempo de Estabilización", f"{res['tiempo_total']:.1f} s ({res['pasos']} pasos)")
    c2.metric("Temp. Punta (BTCS)", f"{res['t_final'][-1]:.2f} °C")
    c3.metric("Error Máx. vs. Analítica", f"{err_analitico:.4f} °C")
    c4.metric("Número de Fourier (Fo)", f"{res['fourier']:.3f}")

    if not res["convergio"]:
        warning(
            "**Aviso de Convergencia:** Se alcanzó el máximo de iteraciones "
            "sin satisfacer la tolerancia fijada. Aumente Δt o relaje la tolerancia."
        )

    if res["fourier"] > res["fourier_critico"]:
        warning(
            f"**Alerta de Estabilidad FTCS:** Fo = {res['fourier']:.3f} supera el "
            f"límite de Von Neumann (Fo_crit = {res['fourier_critico']:.3f}). "
            "Un esquema explícito divergiría; BTCS mantiene estabilidad incondicional."
        )

    fig, ax = subplots(figsize=(9, 4.2))
    ax.plot(
        res["x"] * 100.0,
        t_exacta,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="Solución Analítica Estacionaria",
    )
    ax.plot(
        res["x"] * 100.0,
        res["t_final"],
        marker="o",
        markersize=4.0,
        linestyle="-",
        linewidth=1.2,
        color="#18365c",
        label=f"Perfil Numérico BTCS (N={n_nodos})",
    )
    ax.axhline(
        0.0,
        color="#a52424",
        linestyle=":",
        linewidth=1.2,
        label="Umbral Térmico de Congelación (0 °C)",
    )
    ax.set_xlabel("Distancia axial x (cm)")
    ax.set_ylabel("Temperatura (°C)")
    ax.set_title("Distribución Térmica Estacionaria en el Tubo Pitot (AISI 304)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

    pyplot(fig)


if __name__ == "__main__":
    renderizar_aplicacion()