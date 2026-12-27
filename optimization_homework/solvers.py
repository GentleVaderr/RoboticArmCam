"""
Karşılaştırmalı NLP ve referans ters kinematik çözücüleri.

Aynı hedef yörünge ve kısıtlar altında 4 yöntem desteklenir:
  1. `SLSQP_Eszamanli` : SciPy SLSQP (3N değişkenli eşzamanlı yörünge NLP)
  2. `SLSQP_Ardisik`   : SciPy SLSQP (nokta bazlı ardışık 3-D NLP)
  3. `Standart_IK`     : Referans ters kinematik (PyBullet varsa
                         `calculateInverseKinematics`, yoksa Sönümlü En Küçük
                         Kareler / DLS-IK)
  4. `DE_Stokastik`    : SciPy Differential Evolution (dış ceza yöntemiyle
                         nokta bazlı 3-D; 30 bağımsız çalıştırma destekli)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import differential_evolution, minimize

from nlp_model import RobotTrajectoryNLP, TrajectoryScenario


@dataclass
class SolverResult:
    """Tek bir çözücü çalıştırmasının çıktısı ve performans metrikleri."""

    method: str
    scenario_name: str
    thetas_rad: np.ndarray           # (N, 3) bulunan eklem açıları (rad)
    runtime_ms: float
    iterations: int
    nfev: int
    success: bool
    metrics: dict[str, float]
    convergence: list[float] = field(default_factory=list)
    note: str = ""


def _initial_guess_trajectory(
    nlp: RobotTrajectoryNLP, scenario: TrajectoryScenario
) -> np.ndarray:
    """
    Tüm çözücüler için adil, hedefe bağımlı olmayan deterministik başlangıç:
    her nokta için `theta_init` (güvenli bekleme pozisyonu).
    """
    n = scenario.targets.shape[0]
    x0 = np.tile(scenario.theta_init_rad, (n, 1))
    return np.clip(x0, nlp.model.bounds_rad[:, 0], nlp.model.bounds_rad[:, 1]).ravel()


def solve_slsqp_simultaneous(
    nlp: RobotTrajectoryNLP,
    scenario: TrajectoryScenario,
    maxiter: int = 300,
    ftol: float = 1e-9,
) -> SolverResult:
    """
    Tüm yörüngeyi (3N değişken) kısıtlar ve yumuşatma terimiyle birlikte
    eşzamanlı olarak çözen deterministik `SLSQP` NLP çözücüsü.
    """
    targets = scenario.targets
    theta_init = scenario.theta_init_rad
    n = targets.shape[0]

    x0 = _initial_guess_trajectory(nlp, scenario)
    bounds = [tuple(row) for row in nlp.model.bounds_rad] * n

    history: list[float] = []
    init_val, _ = nlp.trajectory_objective_and_grad(x0, targets, theta_init)
    history.append(float(init_val))

    def callback(xk: np.ndarray) -> None:
        val, _ = nlp.trajectory_objective_and_grad(xk, targets, theta_init)
        history.append(float(val))

    constraints = (
        {
            "type": "ineq",
            "fun": lambda x: nlp.trajectory_constraints(x, n),
            "jac": lambda x: nlp.trajectory_constraints_jac(x, n),
        },
    )

    t0 = time.perf_counter()
    res = minimize(
        fun=lambda x: nlp.trajectory_objective_and_grad(x, targets, theta_init),
        x0=x0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraints,
        callback=callback,
        options={"maxiter": maxiter, "ftol": ftol, "disp": False},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    thetas = res.x.reshape(n, 3)
    thetas = np.clip(thetas, nlp.model.bounds_rad[:, 0], nlp.model.bounds_rad[:, 1])
    metrics = nlp.evaluate_solution(thetas, targets, theta_init)

    return SolverResult(
        method="SLSQP_Eszamanli",
        scenario_name=scenario.name,
        thetas_rad=thetas,
        runtime_ms=elapsed_ms,
        iterations=int(res.nit),
        nfev=int(res.nfev),
        success=bool(res.success),
        metrics=metrics,
        convergence=history,
        note=str(res.message),
    )


def solve_slsqp_sequential(
    nlp: RobotTrajectoryNLP,
    scenario: TrajectoryScenario,
    maxiter: int = 150,
    ftol: float = 1e-9,
) -> SolverResult:
    """
    Her yörünge noktasını bir önceki eklem açısına (theta_{k-1}) bağlı olarak
    ardışık (3-D) çözen deterministik `SLSQP` varyantı.
    Gerçek zamanlı kamera döngüsüne (`main.py`) doğrudan uyarlanabilir.
    """
    targets = scenario.targets
    n = targets.shape[0]
    bounds = [tuple(row) for row in nlp.model.bounds_rad]

    thetas = np.zeros((n, 3), dtype=np.float64)
    theta_prev = scenario.theta_init_rad.copy()
    total_nit = 0
    total_nfev = 0
    all_ok = True
    step_histories: list[list[float]] = []

    constraints = (
        {
            "type": "ineq",
            "fun": nlp.single_constraints,
            "jac": nlp.single_constraints_jac,
        },
    )

    t0 = time.perf_counter()
    for k in range(n):
        target_k = targets[k]
        hist_k: list[float] = []
        v0, _ = nlp.single_objective_and_grad(theta_prev, target_k, theta_prev)
        hist_k.append(float(v0))

        def cb(xk: np.ndarray, _tk: np.ndarray = target_k, _tp: np.ndarray = theta_prev, _h: list[float] = hist_k) -> None:
            vk, _ = nlp.single_objective_and_grad(xk, _tk, _tp)
            _h.append(float(vk))

        res = minimize(
            fun=lambda th, _tk=target_k, _tp=theta_prev: nlp.single_objective_and_grad(th, _tk, _tp),
            x0=theta_prev.copy(),
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=constraints,
            callback=cb,
            options={"maxiter": maxiter, "ftol": ftol, "disp": False},
        )
        sol_k = np.clip(res.x, nlp.model.bounds_rad[:, 0], nlp.model.bounds_rad[:, 1])
        thetas[k] = sol_k
        theta_prev = sol_k
        total_nit += int(res.nit)
        total_nfev += int(res.nfev)
        all_ok = all_ok and bool(res.success)
        step_histories.append(hist_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Tüm noktaların iterasyon eğrilerini aynı uzunluğa pad edip topla (yakınsama grafiği için)
    max_len = max(len(h) for h in step_histories)
    agg_conv = [
        float(sum(h[min(i, len(h) - 1)] for h in step_histories))
        for i in range(max_len)
    ]

    metrics = nlp.evaluate_solution(thetas, targets, scenario.theta_init_rad)
    return SolverResult(
        method="SLSQP_Ardisik",
        scenario_name=scenario.name,
        thetas_rad=thetas,
        runtime_ms=elapsed_ms,
        iterations=total_nit,
        nfev=total_nfev,
        success=all_ok,
        metrics=metrics,
        convergence=agg_conv,
        note="Ardışık 3-D sıcak başlangıçlı SLSQP",
    )


def solve_standard_ik_dls(
    nlp: RobotTrajectoryNLP,
    scenario: TrajectoryScenario,
    maxiter: int = 80,
    damping: float = 0.05,
    tol_m: float = 1e-4,
) -> SolverResult:
    """
    Klasik Sönümlü En Küçük Kareler (Damped Least Squares / Levenberg-Marquardt)
    ters kinematik referansı. Yumuşatma ve zemin kısıtını doğrudan optimize etmez;
    yalnızca eklem sınırlarına (clamping) hapseder.
    """
    targets = scenario.targets
    n = targets.shape[0]
    thetas = np.zeros((n, 3), dtype=np.float64)
    theta = scenario.theta_init_rad.copy()
    total_nit = 0
    total_nfev = 0
    eye3 = np.eye(3, dtype=np.float64)

    t0 = time.perf_counter()
    for k in range(n):
        target_k = targets[k]
        for _ in range(maxiter):
            p_ee, jac = nlp.model.forward_kinematics_and_jacobian(theta)
            total_nfev += 1
            total_nit += 1
            err = target_k - p_ee
            if float(np.linalg.norm(err)) < tol_m:
                break
            dq = jac.T @ np.linalg.solve(jac @ jac.T + (damping ** 2) * eye3, err)
            theta = np.clip(theta + dq, nlp.model.bounds_rad[:, 0], nlp.model.bounds_rad[:, 1])
        thetas[k] = theta.copy()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    metrics = nlp.evaluate_solution(thetas, targets, scenario.theta_init_rad)
    return SolverResult(
        method="Standart_IK",
        scenario_name=scenario.name,
        thetas_rad=thetas,
        runtime_ms=elapsed_ms,
        iterations=total_nit,
        nfev=total_nfev,
        success=True,
        metrics=metrics,
        note="Sönümlü En Küçük Kareler (DLS-IK), kısıtsız/clamped",
    )


def solve_standard_ik_pybullet(
    nlp: RobotTrajectoryNLP,
    scenario: TrajectoryScenario,
    maxiter: int = 100,
) -> SolverResult | None:
    """
    Mevcut PyBullet simülatörünün yerleşik `calculateInverseKinematics`
    çözücüsünü `p.DIRECT` modunda çalıştırır. PyBullet yoksa None döner.
    """
    try:
        import pybullet as p
        import pybullet_data
    except ImportError:
        return None

    cid = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        cfg = nlp.model.pb_cfg
        robot_id = p.loadURDF(
            cfg.urdf_path,
            basePosition=list(cfg.base_position),
            useFixedBase=cfg.use_fixed_base,
            physicsClientId=cid,
        )
        # Sabit eklemler için çok dar sınır vererek 3 aktif ekleme indirge
        lower: list[float] = []
        upper: list[float] = []
        ranges: list[float] = []
        rest: list[float] = list(nlp.model.human_to_robot_q(scenario.theta_init_rad))
        active_map = {nlp.model.urdf_indices[i]: i for i in range(3)}
        for j in range(7):
            if j in active_map:
                idx = active_map[j]
                q_a = nlp.model.offsets_rad[idx] + nlp.model.gains[idx] * nlp.model.bounds_rad[idx, 0]
                q_b = nlp.model.offsets_rad[idx] + nlp.model.gains[idx] * nlp.model.bounds_rad[idx, 1]
                lo, hi = (min(q_a, q_b), max(q_a, q_b))
            else:
                fq = float(nlp.model.fixed_q[j])
                lo, hi = (fq - 1e-4, fq + 1e-4)
            lower.append(float(lo))
            upper.append(float(hi))
            ranges.append(float(max(1e-4, hi - lo)))

        n = scenario.targets.shape[0]
        thetas = np.zeros((n, 3), dtype=np.float64)
        cur_q = np.asarray(rest, dtype=np.float64)
        ee_idx = int(cfg.end_effector_link_index)

        t0 = time.perf_counter()
        for k in range(n):
            for j in range(7):
                p.resetJointState(robot_id, j, float(cur_q[j]), physicsClientId=cid)
            sol_q = p.calculateInverseKinematics(
                robot_id,
                ee_idx,
                targetPosition=scenario.targets[k].tolist(),
                lowerLimits=lower,
                upperLimits=upper,
                jointRanges=ranges,
                restPoses=cur_q.tolist(),
                maxNumIterations=maxiter,
                residualThreshold=1e-4,
                physicsClientId=cid,
            )
            th_k = nlp.model.robot_q_to_human(np.asarray(sol_q[:7], dtype=np.float64))
            thetas[k] = th_k
            cur_q = nlp.model.human_to_robot_q(th_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        metrics = nlp.evaluate_solution(thetas, scenario.targets, scenario.theta_init_rad)
        return SolverResult(
            method="Standart_IK",
            scenario_name=scenario.name,
            thetas_rad=thetas,
            runtime_ms=elapsed_ms,
            iterations=n * maxiter,
            nfev=n * maxiter,
            success=True,
            metrics=metrics,
            note="PyBullet calculateInverseKinematics (DIRECT mod, 3 aktif eklem)",
        )
    finally:
        if p.isConnected(cid):
            p.disconnect(cid)


def solve_standard_ik(
    nlp: RobotTrajectoryNLP, scenario: TrajectoryScenario, prefer_pybullet: bool = False
) -> SolverResult:
    """
    Referans ters kinematik çözücüsü.

    Varsayılan olarak PyBullet ile doğrulanan aynı 3 aktif eklem zinciri
    üzerinde klasik Sönümlü En Küçük Kareler (DLS-IK) kullanılır; çünkü
    PyBullet'ın 7-DOF `calculateInverseKinematics` fonksiyonu sabit 4 ekleme
    çok dar aralık (±1e-4) verildiğinde null-space kısıtı nedeniyle limitlere
    kilitlenebilmektedir. İstenirse `prefer_pybullet=True` ile doğrudan
    PyBullet IK çağrılabilir.
    """
    if prefer_pybullet:
        pb_res = solve_standard_ik_pybullet(nlp, scenario)
        if pb_res is not None:
            return pb_res
    return solve_standard_ik_dls(nlp, scenario)


def solve_de_single_run(
    nlp: RobotTrajectoryNLP,
    scenario: TrajectoryScenario,
    seed: int = 0,
    maxiter: int = 100,
    popsize: int = 12,
    record_convergence: bool = True,
) -> SolverResult:
    """
    Stokastik `scipy.optimize.differential_evolution` (tek bağımsız çalıştırma).
    Her yörünge noktası için vektörleştirilmiş dış ceza amaç fonksiyonu ile
    3-D küresel arama yapar.
    """
    targets = scenario.targets
    n = targets.shape[0]
    bounds = [tuple(row) for row in nlp.model.bounds_rad]

    thetas = np.zeros((n, 3), dtype=np.float64)
    theta_prev = scenario.theta_init_rad.copy()
    total_nit = 0
    total_nfev = 0
    all_ok = True
    step_histories: list[list[float]] = []

    t0 = time.perf_counter()
    for k in range(n):
        target_k = targets[k]
        hist_k: list[float] = []

        def obj_vec(x: np.ndarray, _tk: np.ndarray = target_k, _tp: np.ndarray = theta_prev) -> np.ndarray:
            # SciPy vectorized=True şekli (3, M) verir -> (M, 3) çevir
            arr = np.asarray(x, dtype=np.float64)
            if arr.ndim == 1:
                return nlp.single_penalized_batch(arr[None, :], _tk, _tp)
            return nlp.single_penalized_batch(arr.T, _tk, _tp)

        cb_fn: Any = None
        if record_convergence:
            def _cb(xk: np.ndarray, convergence: float = 0.0, _tk: np.ndarray = target_k, _tp: np.ndarray = theta_prev, _h: list[float] = hist_k) -> bool:
                val = float(nlp.single_penalized_batch(np.asarray(xk, dtype=np.float64)[None, :], _tk, _tp)[0])
                _h.append(val)
                return False
            cb_fn = _cb

        res = differential_evolution(
            func=obj_vec,
            bounds=bounds,
            strategy="best1bin",
            maxiter=maxiter,
            popsize=popsize,
            tol=1e-4,
            mutation=(0.5, 1.0),
            recombination=0.7,
            seed=seed * 1000 + k,
            polish=False,
            updating="deferred",
            vectorized=True,
            callback=cb_fn,
        )
        sol_k = np.clip(res.x, nlp.model.bounds_rad[:, 0], nlp.model.bounds_rad[:, 1])
        thetas[k] = sol_k
        theta_prev = sol_k
        total_nit += int(res.nit)
        total_nfev += int(res.nfev)
        all_ok = all_ok and bool(res.success)
        if record_convergence:
            if not hist_k:
                hist_k.append(float(res.fun))
            step_histories.append(hist_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    agg_conv: list[float] = []
    if record_convergence and step_histories:
        max_len = max(len(h) for h in step_histories)
        agg_conv = [
            float(sum(h[min(i, len(h) - 1)] for h in step_histories))
            for i in range(max_len)
        ]

    metrics = nlp.evaluate_solution(thetas, targets, scenario.theta_init_rad)
    return SolverResult(
        method="DE_Stokastik",
        scenario_name=scenario.name,
        thetas_rad=thetas,
        runtime_ms=elapsed_ms,
        iterations=total_nit,
        nfev=total_nfev,
        success=all_ok,
        metrics=metrics,
        convergence=agg_conv,
        note=f"seed={seed}, maxiter={maxiter}, popsize={popsize}, polish=False",
    )


def solve_de_multirun(
    nlp: RobotTrajectoryNLP,
    scenario: TrajectoryScenario,
    n_runs: int = 30,
    maxiter: int = 100,
    popsize: int = 12,
) -> list[SolverResult]:
    """Differential Evolution için `n_runs` (varsayılan 30) bağımsız çalıştırma."""
    runs: list[SolverResult] = []
    for seed in range(n_runs):
        runs.append(
            solve_de_single_run(
                nlp=nlp,
                scenario=scenario,
                seed=seed,
                maxiter=maxiter,
                popsize=popsize,
                record_convergence=True,
            )
        )
    return runs
