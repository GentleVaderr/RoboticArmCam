"""
Aşama 5 — Küçük Ölçekli Matematiksel Doğrulama Script'i (2-DOF Düzlemsel Kol).

Raporun "Aşama 5 - Matematiksel Örnek Çözümü" bölümünde elle yapılan hesapları
sayısal olarak adım adım doğrular:
  - 2-DOF düzlemsel kol: L1 = 0.40 m, L2 = 0.40 m
  - Başlangıç: theta^(0) = [30°, 45°]^T, önceki açı: theta_prev = theta^(0)
  - Hedef: p* = [0.50, 0.40]^T m
  - Yumuşatma katsayısı: lambda = 0.05
  - Kısıtlar:
      0° <= theta_1 <= 150°  (shoulder_pitch ile uyumlu)
      0° <= theta_2 <= 135°  (elbow_pitch ile uyumlu)
      g(theta) = y(theta) - 0.10 >= 0  (zemin kısıtı)
  - İlk 3 iterasyon boyunca:
      p(theta), hata vektörü e, f(theta), Jacobian J, gradyan grad_f,
      sonlu fark doğrulaması, Hessian H, özdeğerler (konvekslik testi),
      Gauss-Newton Hessian J^T J, arama yönü d, Armijo adım boyu alpha,
      kısıt kontrolü ve SciPy SLSQP / KKT nihai doğrulaması.

Çıktılar:
  - results/math_verification_2dof.txt
  - results/math_verification_2dof.csv
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HOMEWORK_DIR = Path(__file__).resolve().parent
RESULTS_DIR = HOMEWORK_DIR / "results"
if str(HOMEWORK_DIR) not in sys.path:
    sys.path.insert(0, str(HOMEWORK_DIR))

# Sabitler (elle hesaplamaya uygun yuvarlak değerler)
L1 = 0.40  # m
L2 = 0.40  # m
LAM = 0.05
Z_MIN = 0.10  # m (2-DOF düzlemde y_min)
TARGET = np.array([0.50, 0.40], dtype=np.float64)
THETA_0_DEG = np.array([30.0, 45.0], dtype=np.float64)
THETA_0 = np.deg2rad(THETA_0_DEG)
THETA_PREV = THETA_0.copy()
BOUNDS_DEG = np.array([[0.0, 150.0], [0.0, 135.0]], dtype=np.float64)
BOUNDS_RAD = np.deg2rad(BOUNDS_DEG)


def fk_2dof(theta: np.ndarray) -> np.ndarray:
    t1, t2 = float(theta[0]), float(theta[1])
    x = L1 * math.cos(t1) + L2 * math.cos(t1 + t2)
    y = L1 * math.sin(t1) + L2 * math.sin(t1 + t2)
    return np.array([x, y], dtype=np.float64)


def jacobian_2dof(theta: np.ndarray) -> np.ndarray:
    t1, t2 = float(theta[0]), float(theta[1])
    s1, c1 = math.sin(t1), math.cos(t1)
    s12, c12 = math.sin(t1 + t2), math.cos(t1 + t2)
    return np.array(
        [
            [-L1 * s1 - L2 * s12, -L2 * s12],
            [L1 * c1 + L2 * c12, L2 * c12],
        ],
        dtype=np.float64,
    )


def objective_2dof(theta: np.ndarray) -> float:
    e = fk_2dof(theta) - TARGET
    d = theta - THETA_PREV
    return float(np.dot(e, e) + LAM * np.dot(d, d))


def gradient_2dof(theta: np.ndarray) -> np.ndarray:
    e = fk_2dof(theta) - TARGET
    j = jacobian_2dof(theta)
    return 2.0 * (j.T @ e) + 2.0 * LAM * (theta - THETA_PREV)


def hessian_2dof(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tam analitik Hessian ve Gauss-Newton yaklaşımını döndürür."""
    t1, t2 = float(theta[0]), float(theta[1])
    p = fk_2dof(theta)
    e = p - TARGET
    j = jacobian_2dof(theta)
    c12, s12 = math.cos(t1 + t2), math.sin(t1 + t2)

    h_x = np.array([[-p[0], -L2 * c12], [-L2 * c12, -L2 * c12]], dtype=np.float64)
    h_y = np.array([[-p[1], -L2 * s12], [-L2 * s12, -L2 * s12]], dtype=np.float64)

    h_gn = 2.0 * (j.T @ j) + 2.0 * LAM * np.eye(2)
    h_exact = h_gn + 2.0 * (e[0] * h_x + e[1] * h_y)
    return h_exact, h_gn


def finite_diff_grad(theta: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    g = np.zeros(2, dtype=np.float64)
    for i in range(2):
        dp = np.zeros(2)
        dp[i] = eps
        g[i] = (objective_2dof(theta + dp) - objective_2dof(theta - dp)) / (2.0 * eps)
    return g


def finite_diff_hess(theta: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    h = np.zeros((2, 2))
    for i in range(2):
        dp = np.zeros(2)
        dp[i] = eps
        h[:, i] = (gradient_2dof(theta + dp) - gradient_2dof(theta - dp)) / (2.0 * eps)
    return 0.5 * (h + h.T)


def project_feasible(theta: np.ndarray) -> np.ndarray:
    return np.clip(theta, BOUNDS_RAD[:, 0], BOUNDS_RAD[:, 1])


def is_feasible(theta: np.ndarray) -> bool:
    if np.any(theta < BOUNDS_RAD[:, 0] - 1e-12) or np.any(theta > BOUNDS_RAD[:, 1] + 1e-12):
        return False
    return bool(fk_2dof(theta)[1] >= Z_MIN - 1e-12)


def run_verification(n_iters: int = 3) -> tuple[str, pd.DataFrame]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    rows: list[dict[str, float | int | str]] = []

    def log(msg: str = "") -> None:
        lines.append(msg)
        print(msg)

    log("========================================================================")
    log("  AŞAMA 5: 2-DOF DÜZLEMSEL KOL — SAYISAL MATEMATİKSEL DOĞRULAMA")
    log("========================================================================")
    log(f"Kol uzunlukları : L1 = {L1:.2f} m, L2 = {L2:.2f} m")
    log(f"Hedef konum     : p* = [{TARGET[0]:.4f}, {TARGET[1]:.4f}]^T m")
    log(f"Başlangıç açısı : theta^(0) = [{THETA_0_DEG[0]:.1f}°, {THETA_0_DEG[1]:.1f}°]^T "
        f"= [{THETA_0[0]:.6f}, {THETA_0[1]:.6f}]^T rad")
    log(f"Yumuşatma       : lambda = {LAM:.4f}")
    log(f"Zemin kısıtı    : y(theta) >= {Z_MIN:.2f} m")
    log(f"Açı sınırları   : theta_1 in [0°, 150°], theta_2 in [0°, 135°]")
    log("")

    # Gradyan ve Hessian sonlu fark doğrulaması (başlangıç noktasında)
    g_err = float(np.max(np.abs(gradient_2dof(THETA_0) - finite_diff_grad(THETA_0))))
    h_err = float(np.max(np.abs(hessian_2dof(THETA_0)[0] - finite_diff_hess(THETA_0))))
    log(f"[Doğrulama] Analitik vs Sonlu Fark Gradyan maks fark : {g_err:.3e}")
    log(f"[Doğrulama] Analitik vs Sonlu Fark Hessian maks fark : {h_err:.3e}")
    log("")

    theta = THETA_0.copy()
    for k in range(n_iters + 1):
        p = fk_2dof(theta)
        e = p - TARGET
        f_val = objective_2dof(theta)
        j = jacobian_2dof(theta)
        g = gradient_2dof(theta)
        h_exact, h_gn = hessian_2dof(theta)
        eigvals = np.linalg.eigvalsh(h_exact)
        g_zemin = float(p[1] - Z_MIN)
        th_deg = np.rad2deg(theta)

        log(f"--- İterasyon k = {k} ---")
        log(f"  theta^({k}) [rad] = [{theta[0]: .6f}, {theta[1]: .6f}]^T  "
            f"| [deg] = [{th_deg[0]: .4f}°, {th_deg[1]: .4f}°]^T")
        log(f"  p^({k})     [m]   = [{p[0]: .6f}, {p[1]: .6f}]^T")
        log(f"  e^({k}) = p - p*  = [{e[0]: .6f}, {e[1]: .6f}]^T  (||e|| = {np.linalg.norm(e)*1000:.4f} mm)")
        log(f"  f(theta^({k}))    = {f_val:.8f}")
        log(f"  g_zemin = y-0.10  = {g_zemin: .6f} m  ({'UYGUN' if g_zemin >= 0 else 'İHLAL'})")
        log(f"  Jacobian J^({k})  = [[{j[0,0]: .6f}, {j[0,1]: .6f}],")
        log(f"                       [{j[1,0]: .6f}, {j[1,1]: .6f}]]")
        log(f"  Gradyan grad_f    = [{g[0]: .6f}, {g[1]: .6f}]^T  (||grad|| = {np.linalg.norm(g):.6f})")
        log(f"  Hessian H^({k})   = [[{h_exact[0,0]: .6f}, {h_exact[0,1]: .6f}],")
        log(f"                       [{h_exact[1,0]: .6f}, {h_exact[1,1]: .6f}]]")
        log(f"  Gauss-Newton H_GN = [[{h_gn[0,0]: .6f}, {h_gn[0,1]: .6f}],")
        log(f"                       [{h_gn[1,0]: .6f}, {h_gn[1,1]: .6f}]]")
        log(f"  H özdeğerleri     = [{eigvals[0]: .6f}, {eigvals[1]: .6f}]  "
            f"({'Pozitif Tanımlı (yerel konveks)' if eigvals[0] > 0 else 'Belirsiz / Sönümleme gerekir'})")

        alpha_used = 0.0
        d = np.zeros(2)
        damping_used = 0.0
        if k < n_iters:
            # Sönümlü Newton yönü (pozitif tanımlılık garantisi)
            min_eig = float(eigvals[0])
            if min_eig <= 1e-4:
                damping_used = abs(min_eig) + 0.05
            h_mod = h_exact + damping_used * np.eye(2)
            d = -np.linalg.solve(h_mod, g)

            # Armijo geriye izleme (backtracking line search) + kısıt kontrolü
            alpha = 1.0
            c1 = 1e-4
            slope = float(np.dot(g, d))
            while alpha > 1e-6:
                cand = project_feasible(theta + alpha * d)
                if is_feasible(cand) and objective_2dof(cand) <= f_val + c1 * alpha * slope:
                    break
                alpha *= 0.5
            alpha_used = alpha
            log(f"  Newton sönümleme  = {damping_used:.4f}")
            log(f"  Arama yönü d^({k}) = [{d[0]: .6f}, {d[1]: .6f}]^T rad")
            log(f"  Armijo adım alpha = {alpha_used:.4f}")

        rows.append(
            {
                "iter": k,
                "theta1_rad": theta[0],
                "theta2_rad": theta[1],
                "theta1_deg": th_deg[0],
                "theta2_deg": th_deg[1],
                "x_m": p[0],
                "y_m": p[1],
                "err_norm_mm": float(np.linalg.norm(e) * 1000.0),
                "objective": f_val,
                "grad_norm": float(np.linalg.norm(g)),
                "g_zemin_m": g_zemin,
                "eig_min": float(eigvals[0]),
                "eig_max": float(eigvals[1]),
                "alpha": alpha_used,
            }
        )
        log("")

        if k < n_iters:
            theta = project_feasible(theta + alpha_used * d)

    # SciPy SLSQP nihai doğrulaması
    res = minimize(
        fun=objective_2dof,
        x0=THETA_0,
        method="SLSQP",
        jac=gradient_2dof,
        bounds=[tuple(row) for row in BOUNDS_RAD],
        constraints=({"type": "ineq", "fun": lambda th: fk_2dof(th)[1] - Z_MIN, "jac": lambda th: jacobian_2dof(th)[1, :]},),
        options={"ftol": 1e-12, "maxiter": 200},
    )
    p_opt = fk_2dof(res.x)
    g_opt = gradient_2dof(res.x)
    opt_deg = np.rad2deg(res.x)

    log("========================================================================")
    log("  SCIPY SLSQP NİHAİ DOĞRULAMA & KKT KONTROLÜ")
    log("========================================================================")
    log(f"  Başarılı mı?    : {res.success} ({res.message})")
    log(f"  İterasyon       : {res.nit}")
    log(f"  theta* [rad]    : [{res.x[0]: .6f}, {res.x[1]: .6f}]^T")
    log(f"  theta* [deg]    : [{opt_deg[0]: .4f}°, {opt_deg[1]: .4f}°]^T")
    log(f"  p(theta*) [m]   : [{p_opt[0]: .6f}, {p_opt[1]: .6f}]^T  "
        f"(||e*|| = {np.linalg.norm(p_opt - TARGET)*1000:.4f} mm)")
    log(f"  f(theta*)       : {res.fun:.8f}")
    log(f"  g_zemin(theta*) : {p_opt[1] - Z_MIN:.6f} m (>0 => aktif değil, mu* = 0)")
    log(f"  ||grad_f(th*)|| : {np.linalg.norm(g_opt):.3e}  (İç nokta KKT: grad_f = 0)")
    log(f"  3. Newton adımı ile SLSQP farkı: ||theta^(3) - theta*|| = "
        f"{np.linalg.norm(theta - res.x):.3e} rad")

    txt_content = "\n".join(lines) + "\n"
    (RESULTS_DIR / "math_verification_2dof.txt").write_text(txt_content, encoding="utf-8")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "math_verification_2dof.csv", index=False)
    print(f"\nKaydedildi: {RESULTS_DIR / 'math_verification_2dof.txt'}")
    print(f"Kaydedildi: {RESULTS_DIR / 'math_verification_2dof.csv'}")
    return txt_content, df


if __name__ == "__main__":
    run_verification(n_iters=3)
