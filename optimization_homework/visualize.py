"""
Yüksek çözünürlüklü (300 DPI), tüm başlık/eksen/birimleri Türkçe olan
görselleştirme modülü.

Üretilen grafikler (`optimization_homework/figures/`):
  1. `01_yakinsama_egrileri.png`
  2. `02_yontem_karsilastirma_hata_sure.png`
  3. `03_de_30_calistirma_dagilim.png`
  4. `04_3b_yorunge_ve_eklemler.png`
  5. `05_duyarlilik_lambda.png`
  6. `06_duyarlilik_limit_daraltma.png`
  7. `07_duyarlilik_nokta_sayisi.png`
  8. `08_2dof_dogrulama_adimlari.png`
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Ekransız (headless) ortamlarda sorunsuz PNG üretimi
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HOMEWORK_DIR = Path(__file__).resolve().parent
RESULTS_DIR = HOMEWORK_DIR / "results"
FIGURES_DIR = HOMEWORK_DIR / "figures"
if str(HOMEWORK_DIR) not in sys.path:
    sys.path.insert(0, str(HOMEWORK_DIR))

from nlp_model import NLPConfig, SCALE_LABELS_TR  # noqa: E402

# Genel yayın kalitesi stil ayarları (Türkçe karakter destekli DejaVu Sans)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

METHOD_COLORS: dict[str, str] = {
    "SLSQP_Eszamanli": "#1f77b4",
    "SLSQP_Ardisik": "#2ca02c",
    "Standart_IK": "#d62728",
    "DE_Stokastik": "#ff7f0e",
    "DE_Stokastik_EnIyi": "#ff7f0e",
}

METHOD_LABELS_TR: dict[str, str] = {
    "SLSQP_Eszamanli": "SLSQP (Eşzamanlı)",
    "SLSQP_Ardisik": "SLSQP (Ardışık)",
    "Standart_IK": "Standart IK",
    "DE_Stokastik": "DE (Stokastik, 30 çal.)",
    "DE_Stokastik_EnIyi": "DE (En İyi)",
}


def plot_01_convergence() -> None:
    df = pd.read_csv(RESULTS_DIR / "convergence_history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), constrained_layout=True)

    for ax, scale in zip(axes, ("kucuk", "orta", "buyuk")):
        sub = df[df["scale"] == scale]
        for method in ("SLSQP_Eszamanli", "SLSQP_Ardisik", "DE_Stokastik"):
            m_df = sub[sub["method"] == method].sort_values("iteration")
            if m_df.empty:
                continue
            x = m_df["iteration"].to_numpy()
            y = np.maximum(m_df["obj_mean"].to_numpy(), 1e-8)
            color = METHOD_COLORS[method]
            ax.plot(x, y, label=METHOD_LABELS_TR[method], color=color, linewidth=2.0)
            if method == "DE_Stokastik":
                std = m_df["obj_std"].to_numpy()
                lo = np.maximum(y - std, 1e-8)
                hi = y + std
                ax.fill_between(x, lo, hi, color=color, alpha=0.20, label="DE (±1 Std)")
                ax.plot(
                    x,
                    np.maximum(m_df["obj_best"].to_numpy(), 1e-8),
                    color=color,
                    linestyle=":",
                    linewidth=1.4,
                    label="DE (En İyi)",
                )
        ax.set_yscale("log")
        ax.set_title(SCALE_LABELS_TR[scale])
        ax.set_xlabel("İterasyon Sayısı")
        if scale == "kucuk":
            ax.set_ylabel("Amaç Fonksiyonu Değeri J (log ölçek)")
        ax.legend(loc="best")

    fig.suptitle("Ölçeklere Göre Yakınsama Eğrileri (SLSQP ve Differential Evolution)", fontsize=13, fontweight="bold")
    fig.savefig(FIGURES_DIR / "01_yakinsama_egrileri.png", bbox_inches="tight")
    plt.close(fig)


def plot_02_method_comparison() -> None:
    df = pd.read_csv(RESULTS_DIR / "benchmark_summary.csv")
    scales = ["kucuk", "orta", "buyuk"]
    scale_names = ["Küçük\n(N=5)", "Orta\n(N=15)", "Büyük\n(N=30)"]
    methods = ["SLSQP_Eszamanli", "SLSQP_Ardisik", "DE_Stokastik", "Standart_IK"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), constrained_layout=True)
    x = np.arange(len(scales))
    width = 0.19

    specs = [
        ("rmse_error_mm_mean", "RMSE Konum Hatası (mm)", "Konum Doğruluğu (RMSE)", False),
        ("total_joint_move_deg", "Toplam Eklem Hareketi (derece)", "Hareket Yumuşaklığı (Toplam Açı Değişimi)", False),
        ("runtime_ms_mean", "Çözüm Süresi (ms, log)", "Hesaplama Maliyeti (Süre)", True),
    ]

    for ax, (col, ylabel, title, use_log) in zip(axes, specs):
        for i, method in enumerate(methods):
            vals = []
            for sc in scales:
                row = df[(df["scale"] == sc) & (df["method"] == method)]
                vals.append(float(row[col].iloc[0]) if not row.empty else 0.0)
            offset = (i - 1.5) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                label=METHOD_LABELS_TR[method],
                color=METHOD_COLORS[method],
                edgecolor="black",
                linewidth=0.4,
            )
            for b in bars:
                h = b.get_height()
                if h > 0:
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        h * (1.12 if use_log else 1.02),
                        f"{h:.1f}" if h < 100 else f"{h:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        rotation=90 if use_log and h > 50 else 0,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(scale_names)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if use_log:
            ax.set_yscale("log")
        if col == "rmse_error_mm_mean":
            ax.legend(loc="upper left")

    fig.suptitle("Yöntemlerin 3 Ölçekte Karşılaştırmalı Performansı", fontsize=13, fontweight="bold")
    fig.savefig(FIGURES_DIR / "02_yontem_karsilastirma_hata_sure.png", bbox_inches="tight")
    plt.close(fig)


def plot_03_de_distribution() -> None:
    df_de = pd.read_csv(RESULTS_DIR / "de_runs_raw.csv")
    df_sum = pd.read_csv(RESULTS_DIR / "benchmark_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    for ax, scale in zip(axes, ("kucuk", "orta", "buyuk")):
        vals = df_de[df_de["scale"] == scale]["objective"].to_numpy()
        ax.boxplot(
            vals,
            widths=0.45,
            patch_artist=True,
            boxprops={"facecolor": "#ffbb78", "edgecolor": "#ff7f0e", "linewidth": 1.4},
            medianprops={"color": "#b22222", "linewidth": 2.0},
        )
        jitter = np.random.default_rng(0).normal(1.0, 0.04, size=len(vals))
        ax.scatter(jitter, vals, color="#d95f02", alpha=0.65, s=18, zorder=3, label="DE çalıştırmaları (n=30)")

        ref_sim = float(df_sum[(df_sum["scale"] == scale) & (df_sum["method"] == "SLSQP_Eszamanli")]["objective_mean"].iloc[0])
        ref_seq = float(df_sum[(df_sum["scale"] == scale) & (df_sum["method"] == "SLSQP_Ardisik")]["objective_mean"].iloc[0])
        ax.axhline(ref_sim, color=METHOD_COLORS["SLSQP_Eszamanli"], linestyle="--", linewidth=1.8, label=f"SLSQP Eşzamanlı ({ref_sim:.4f})")
        ax.axhline(ref_seq, color=METHOD_COLORS["SLSQP_Ardisik"], linestyle="-.", linewidth=1.6, label=f"SLSQP Ardışık ({ref_seq:.4f})")

        ax.set_xticks([1])
        ax.set_xticklabels(["DE (30 Çalıştırma)"])
        ax.set_title(SCALE_LABELS_TR[scale])
        if scale == "kucuk":
            ax.set_ylabel("Amaç Fonksiyonu Değeri J")
        ax.legend(loc="best", fontsize=7.8)

    fig.suptitle("Differential Evolution 30 Bağımsız Çalıştırma Dağılımı ve SLSQP Referansı", fontsize=13, fontweight="bold")
    fig.savefig(FIGURES_DIR / "03_de_30_calistirma_dagilim.png", bbox_inches="tight")
    plt.close(fig)


def plot_04_3d_trajectory_and_joints() -> None:
    df = pd.read_csv(RESULTS_DIR / "trajectories_orta.csv")
    cfg = NLPConfig()

    fig = plt.figure(figsize=(14.5, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1.0])

    # Sol: 3B yörünge
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    tgt = df[df["method"] == "SLSQP_Eszamanli"].sort_values("waypoint")
    ax3d.plot(
        tgt["target_x_m"], tgt["target_y_m"], tgt["target_z_m"],
        color="black", linestyle="--", marker="o", markersize=4.5, linewidth=1.5, label="Hedef Yörünge"
    )
    for method in ("SLSQP_Eszamanli", "Standart_IK", "DE_Stokastik_EnIyi"):
        sub = df[df["method"] == method].sort_values("waypoint")
        ax3d.plot(
            sub["ee_x_m"], sub["ee_y_m"], sub["ee_z_m"],
            color=METHOD_COLORS[method], linewidth=2.0, marker=".", markersize=5,
            label=METHOD_LABELS_TR[method],
        )

    # Zemin güvenlik düzlemi z = z_min
    xx, yy = np.meshgrid(np.linspace(-0.2, 0.85, 6), np.linspace(-0.75, 0.75, 6))
    zz = np.full_like(xx, cfg.z_min)
    ax3d.plot_surface(xx, yy, zz, alpha=0.14, color="crimson", edgecolor="none")
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.set_title(f"Orta Ölçek (N=15) 3B Uç İşlevci Yörüngesi (Zemin: z = {cfg.z_min:.2f} m)")
    ax3d.legend(loc="upper left", fontsize=8)
    ax3d.view_init(elev=22, azim=-48)

    # Sağ: 3 eklem açı profili
    joint_specs = [
        ("shoulder_yaw_deg", "Omuz Yaw (derece)", (-90, 90)),
        ("shoulder_pitch_deg", "Omuz Pitch (derece)", (0, 150)),
        ("elbow_pitch_deg", "Dirsek Pitch (derece)", (0, 135)),
    ]
    for idx, (col, ylabel, (lo, hi)) in enumerate(joint_specs):
        ax = fig.add_subplot(gs[idx, 1])
        for method in ("SLSQP_Eszamanli", "Standart_IK", "DE_Stokastik_EnIyi"):
            sub = df[df["method"] == method].sort_values("waypoint")
            ax.plot(
                sub["waypoint"], sub[col],
                color=METHOD_COLORS[method], linewidth=1.8, marker="o", markersize=3.2,
                label=METHOD_LABELS_TR[method],
            )
        ax.axhline(lo, color="gray", linestyle=":", linewidth=1.0)
        ax.axhline(hi, color="gray", linestyle=":", linewidth=1.0)
        ax.set_ylabel(ylabel)
        if idx == 0:
            ax.set_title("Eklem Açı Profilleri ve Mekanik Sınırlar")
            ax.legend(loc="best", fontsize=7.8)
        if idx == 2:
            ax.set_xlabel("Yörünge Nokta İndeksi (k)")

    fig.savefig(FIGURES_DIR / "04_3b_yorunge_ve_eklemler.png", bbox_inches="tight")
    plt.close(fig)


def plot_05_sensitivity_lambda() -> None:
    df = pd.read_csv(RESULTS_DIR / "sensitivity_lambda.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    labels = [f"{v:g}" for v in df["lambda"]]
    idx = np.arange(len(labels))

    l1 = ax1.plot(idx, df["rmse_error_mm"], color="#1f77b4", marker="o", linewidth=2.0, label="RMSE Konum Hatası (mm)")
    ax1.set_xticks(idx)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Yumuşatma Katsayısı (λ)")
    ax1.set_ylabel("RMSE Konum Hatası (mm)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    ax1b = ax1.twinx()
    ax1b.grid(False)
    l2 = ax1b.plot(idx, df["total_joint_move_deg"], color="#2ca02c", marker="s", linestyle="--", linewidth=2.0, label="Toplam Eklem Hareketi (°)")
    ax1b.set_ylabel("Toplam Eklem Hareketi (derece)", color="#2ca02c")
    ax1b.tick_params(axis="y", labelcolor="#2ca02c")
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper center")
    ax1.set_title("λ Değerinin Hata ve Yumuşaklık Üzerindeki Etkisi")

    ax2.bar(idx, df["runtime_ms"], color="#9467bd", alpha=0.85, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(idx)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Yumuşatma Katsayısı (λ)")
    ax2.set_ylabel("Çözüm Süresi (ms)")
    ax2.set_title("λ Değerinin Çözüm Süresine Etkisi")

    fig.suptitle("Duyarlılık Analizi 1: Yumuşatma Katsayısı (λ) Değişimi", fontsize=13, fontweight="bold")
    fig.savefig(FIGURES_DIR / "05_duyarlilik_lambda.png", bbox_inches="tight")
    plt.close(fig)


def plot_06_sensitivity_limits() -> None:
    df = pd.read_csv(RESULTS_DIR / "sensitivity_limits.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    pct = df["limit_scale"] * 100.0
    l1 = ax1.plot(pct, df["rmse_error_mm"], color="#d62728", marker="o", linewidth=2.0, label="RMSE Hatası (mm)")
    ax1.invert_xaxis()
    ax1.set_xlabel("Kullanılan Eklem Açı Aralığı (%)  [Daralma →]")
    ax1.set_ylabel("RMSE Konum Hatası (mm)", color="#d62728")
    ax1.tick_params(axis="y", labelcolor="#d62728")

    ax1b = ax1.twinx()
    ax1b.grid(False)
    l2 = ax1b.plot(pct, df["active_bound_pct"], color="#1f77b4", marker="^", linestyle="--", linewidth=1.8, label="Aktif Sınır Oranı (%)")
    ax1b.set_ylabel("Sınıra Dayanan Eklem Oranı (%)", color="#1f77b4")
    ax1b.tick_params(axis="y", labelcolor="#1f77b4")
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left")
    ax1.set_title("Limit Daraltmanın Hata ve Aktif Sınır Oranına Etkisi")

    ax2.plot(pct, df["runtime_ms"], color="#8c564b", marker="s", linewidth=2.0)
    ax2.invert_xaxis()
    ax2.set_xlabel("Kullanılan Eklem Açı Aralığı (%)  [Daralma →]")
    ax2.set_ylabel("Çözüm Süresi (ms)")
    ax2.set_title("Limit Daraltmanın Çözüm Süresine Etkisi")

    fig.suptitle("Duyarlılık Analizi 2: Eklem Açı Limitlerinin Daraltılması", fontsize=13, fontweight="bold")
    fig.savefig(FIGURES_DIR / "06_duyarlilik_limit_daraltma.png", bbox_inches="tight")
    plt.close(fig)


def plot_07_sensitivity_num_points() -> None:
    df = pd.read_csv(RESULTS_DIR / "sensitivity_num_points.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    ax1.plot(df["n_points"], df["runtime_ms"], color="#1f77b4", marker="o", linewidth=2.2)
    for _, r in df.iterrows():
        ax1.annotate(
            f"{int(r['n_vars'])} değ.",
            (r["n_points"], r["runtime_ms"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7.8,
        )
    ax1.set_xlabel("Hedef Yörünge Nokta Sayısı (N)")
    ax1.set_ylabel("Çözüm Süresi (ms)")
    ax1.set_title("Ölçeklenebilirlik: Çözüm Süresi vs N")

    ax2.plot(df["n_points"], df["rmse_error_mm"], color="#2ca02c", marker="s", linewidth=2.0, label="RMSE Hatası (mm)")
    ax2.set_xlabel("Hedef Yörünge Nokta Sayısı (N)")
    ax2.set_ylabel("RMSE Konum Hatası (mm)")
    ax2.set_title("Konum Hatası (RMSE) vs N")
    ax2.legend(loc="best")

    fig.suptitle("Duyarlılık Analizi 3: Hedef Nokta Sayısı (N) Artışı", fontsize=13, fontweight="bold")
    fig.savefig(FIGURES_DIR / "07_duyarlilik_nokta_sayisi.png", bbox_inches="tight")
    plt.close(fig)


def plot_08_2dof_verification() -> None:
    df = pd.read_csv(RESULTS_DIR / "math_verification_2dof.csv")
    from math_verification_2dof import L1, L2, TARGET, Z_MIN, objective_2dof

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)

    # Sol: (theta1, theta2) kontur grafiği ve ilk 3 iterasyon adımı
    t1_deg = np.linspace(0.0, 90.0, 90)
    t2_deg = np.linspace(0.0, 120.0, 90)
    T1, T2 = np.meshgrid(t1_deg, t2_deg)
    Z = np.zeros_like(T1)
    for i in range(T1.shape[0]):
        for j in range(T1.shape[1]):
            Z[i, j] = objective_2dof(np.deg2rad([T1[i, j], T2[i, j]]))

    cs = ax1.contourf(T1, T2, Z, levels=24, cmap="viridis_r", alpha=0.88)
    fig.colorbar(cs, ax=ax1, label="Amaç Fonksiyonu f(θ₁, θ₂)")
    ax1.plot(df["theta1_deg"], df["theta2_deg"], color="white", marker="o", linewidth=2.2, markersize=6, label="Newton İterasyonları")
    for _, r in df.iterrows():
        ax1.annotate(
            f"k={int(r['iter'])}",
            (r["theta1_deg"], r["theta2_deg"]),
            textcoords="offset points",
            xytext=(6, 5),
            color="white",
            fontweight="bold",
            fontsize=8.5,
        )
    ax1.set_xlabel("θ₁ (derece)")
    ax1.set_ylabel("θ₂ (derece)")
    ax1.set_title("Açı Uzayında Amaç Fonksiyonu Konturları")
    ax1.legend(loc="upper right")

    # Sağ: 2B kol duruşlarının evrimi
    colors = ["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728"]
    for idx, r in df.iterrows():
        t1, t2 = float(r["theta1_rad"]), float(r["theta2_rad"])
        x1, y1 = L1 * math.cos(t1), L1 * math.sin(t1)
        x2, y2 = x1 + L2 * math.cos(t1 + t2), y1 + L2 * math.sin(t1 + t2)
        c = colors[min(int(idx), len(colors) - 1)]
        ax2.plot([0.0, x1, x2], [0.0, y1, y2], color=c, marker="o", linewidth=2.4, label=f"k={int(r['iter'])} (f={r['objective']:.5f})")

    ax2.scatter([TARGET[0]], [TARGET[1]], color="gold", edgecolor="black", marker="*", s=220, zorder=5, label=f"Hedef p* ({TARGET[0]}, {TARGET[1]})")
    ax2.axhline(Z_MIN, color="crimson", linestyle="--", linewidth=1.4, label=f"Zemin kısıtı y = {Z_MIN:.2f} m")
    ax2.set_xlim(-0.08, 0.85)
    ax2.set_ylim(-0.05, 0.80)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_title("2-DOF Düzlemsel Kol İterasyon Duruşları")
    ax2.legend(loc="upper left", fontsize=8)

    fig.suptitle("Aşama 5: 2-DOF Matematiksel Doğrulama (İlk 3 İterasyon)", fontsize=13, fontweight="bold")
    fig.savefig(FIGURES_DIR / "08_2dof_dogrulama_adimlari.png", bbox_inches="tight")
    plt.close(fig)


def generate_all_plots() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("========================================================================")
    print("  GÖRSELLEŞTİRME (300 DPI TÜRKÇE PNG)")
    print("========================================================================")
    plot_fns = [
        ("01_yakinsama_egrileri.png", plot_01_convergence),
        ("02_yontem_karsilastirma_hata_sure.png", plot_02_method_comparison),
        ("03_de_30_calistirma_dagilim.png", plot_03_de_distribution),
        ("04_3b_yorunge_ve_eklemler.png", plot_04_3d_trajectory_and_joints),
        ("05_duyarlilik_lambda.png", plot_05_sensitivity_lambda),
        ("06_duyarlilik_limit_daraltma.png", plot_06_sensitivity_limits),
        ("07_duyarlilik_nokta_sayisi.png", plot_07_sensitivity_num_points),
        ("08_2dof_dogrulama_adimlari.png", plot_08_2dof_verification),
    ]
    for fname, fn in plot_fns:
        fn()
        print(f"  Üretildi: {FIGURES_DIR / fname}")


if __name__ == "__main__":
    generate_all_plots()
