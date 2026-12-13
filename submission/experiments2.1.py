import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from solution import midpoint_2d, trapezoid_2d, midpoint_3d

os.makedirs("figures", exist_ok=True)


# ==================== РАЗДЕЛ 1: Двойные интегралы ====================

def section1():
    a, b = 2.0, 1.0
    ns = [4, 8, 16, 32, 64]

    f1 = lambda x, y: x**2 + x * y + y**2
    g2 = lambda xi, eta: (a * xi + b * (1 - xi) * eta) * a * b * (1 - xi)

    def save_domain(xs, ys, title, fname):
        plt.figure(figsize=(4.5, 2.5))
        plt.fill(xs, ys, alpha=0.3)
        plt.plot(xs + [xs[0]], ys + [ys[0]])
        plt.gca().set_aspect("equal")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title(title)
        plt.grid(True)
        plt.savefig(f"figures/{fname}", bbox_inches="tight")
        plt.close()

    def run_2d(name, f, Lx, Ly, exact, fname):
        hs = np.array([max(Lx / n, Ly / n) for n in ns])
        em, et = [], []
        print(f"\n--- {name} (точное = {exact:.6f}) ---")
        for n, h in zip(ns, hs):
            m = midpoint_2d(f, Lx, Ly, n)
            t = trapezoid_2d(f, Lx, Ly, n)
            em.append(abs(m - exact))
            et.append(abs(t - exact))
            print(f"n={n:2d} | h={h:.5f} | mid={m:.6f} (err={em[-1]:.2e}) | trap={t:.6f} (err={et[-1]:.2e})")

        em, et = np.array(em), np.array(et)
        plt.figure(figsize=(5.5, 3.2))
        plt.loglog(hs[em > 0], em[em > 0], "o-", label="Средние прямоугольники")
        plt.loglog(hs[et > 0], et[et > 0], "s--", label="Трапеции")
        plt.xlabel("Шаг h")
        plt.ylabel("Абсолютная ошибка")
        plt.title(name)
        plt.grid(True, which="both", alpha=0.4)
        plt.legend()
        plt.savefig(f"figures/{fname}", bbox_inches="tight")
        plt.close()

    save_domain([0, a, a, 0], [0, 0, b, b], "Область D1", "sec1_domain_rect.pdf")
    save_domain([0, a, 0], [0, 0, b], "Область D2", "sec1_domain_tri.pdf")
    run_2d("Интеграл I1", f1, a, b, 13 / 3, "sec1_err_I1.pdf")
    run_2d("Интеграл I2", g2, 1.0, 1.0, 1.0, "sec1_err_I2.pdf")


# ==================== РАЗДЕЛ 2: Тройные интегралы ====================

def section2():
    a, b, c, alpha = 2.0, 1.0, 2.0, np.pi / 4
    R, H = 2.0, 1.0
    ns = [8, 16, 32, 64]
    hs = np.array([1.0 / n for n in ns])

    def run_3d(name, g, g_vol, bounds, exact, exact_vol, fname):
        errs = []
        print(f"\n--- {name} (точное I = {exact:.6f}, V = {exact_vol:.6f}) ---")
        for n in ns:
            val = midpoint_3d(g, bounds, n)
            vol = midpoint_3d(g_vol, bounds, n)
            ae = abs(val - exact)
            errs.append(ae)
            print(f"n={n:2d} | h={1/n:.5f} | I={val:.6f} (err={ae:.2e}, rel={ae/exact:.2e}) | V={vol:.4f}")

        errs = np.array(errs)
        plt.figure(figsize=(5.5, 3.2))
        plt.loglog(hs[errs > 0], errs[errs > 0], "o-", label=r"$\Delta_n = |I_n - I|$")
        plt.xlabel("Нормированный шаг h = 1/n")
        plt.ylabel("Абсолютная ошибка")
        plt.title(name)
        plt.grid(True, which="both", alpha=0.4)
        plt.legend()
        plt.savefig(f"figures/{fname}", bbox_inches="tight")
        plt.close()

    # --- 2.1. Поворот осей ---
    def draw_box(ax, v, color, title, labels):
        faces = [
            [v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]],
            [v[0], v[1], v[5], v[4]], [v[2], v[3], v[7], v[6]],
            [v[1], v[2], v[6], v[5]], [v[0], v[3], v[7], v[4]],
        ]
        ax.add_collection3d(Poly3DCollection(faces, alpha=0.25, facecolor=color, edgecolor="k"))
        ax.set(xlabel=labels[0], ylabel=labels[1], zlabel=labels[2], title=title)
        ax.set_box_aspect([1, 1, 1])

    uvw = np.array([[0,0,0], [a,0,0], [a,b,0], [0,b,0], [0,0,c], [a,0,c], [a,b,c], [0,b,c]], float)
    xyz = np.column_stack([
        uvw[:, 0] * np.cos(alpha) - uvw[:, 1] * np.sin(alpha),
        uvw[:, 0] * np.sin(alpha) + uvw[:, 1] * np.cos(alpha),
        uvw[:, 2],
    ])
    fig = plt.figure(figsize=(8.5, 3.8))
    ax1 = fig.add_subplot(121, projection="3d")
    draw_box(ax1, xyz, "tab:blue", "Исходная (x, y, z)", ("x", "y", "z"))
    ax1.set(xlim=(-1, 2), ylim=(0, 3), zlim=(0, 2.5))
    ax2 = fig.add_subplot(122, projection="3d")
    draw_box(ax2, uvw, "tab:green", "Новая (u, v, w)", ("u", "v", "w"))
    ax2.set(xlim=(0, 2.5), ylim=(0, 2.5), zlim=(0, 2.5))
    plt.savefig("figures/sec2_1_domains.pdf", bbox_inches="tight")
    plt.close()

    run_3d(
        "2.1 Поворот осей",
        lambda u, v, w: u**2 + v**2 + w**2,
        lambda u, v, w: np.ones_like(u),
        ((0, a), (0, b), (0, c)),
        12.0, a * b * c,
        "sec2_1_err.pdf",
    )

    # --- 2.2. Цилиндрические координаты ---
    fig = plt.figure(figsize=(5, 3.8))
    ax = fig.add_subplot(111, projection="3d")
    th, zz = np.meshgrid(np.linspace(0, np.pi, 35), np.linspace(0, H, 10))
    ax.plot_surface(R * np.cos(th), R * np.sin(th), zz, alpha=0.3, color="tab:blue")
    xx, zz2 = np.meshgrid(np.linspace(-R, R, 15), np.linspace(0, H, 10))
    ax.plot_surface(xx, np.zeros_like(xx), zz2, alpha=0.3, color="tab:cyan")
    rr, th2 = np.meshgrid(np.linspace(0, R, 15), np.linspace(0, np.pi, 35))
    for z0 in (0, H):
        ax.plot_surface(rr * np.cos(th2), rr * np.sin(th2), np.full_like(rr, z0), alpha=0.3, color="tab:blue")
    ax.set(xlabel="x", ylabel="y", zlabel="z", title="Половина цилиндра (y >= 0)")
    ax.set_box_aspect([2 * R, R, H])
    plt.savefig("figures/sec2_2_domain.pdf", bbox_inches="tight")
    plt.close()

    run_3d(
        "2.2 Цилиндрические координаты",
        lambda r, th, z: (1 + r**2 + z) * r,
        lambda r, th, z: r,
        ((0, R), (0, np.pi), (0, H)),
        7 * np.pi, 0.5 * np.pi * R**2 * H,
        "sec2_2_err.pdf",
    )

    # --- 2.3. Сферические координаты ---
    fig = plt.figure(figsize=(5, 3.8))
    ax = fig.add_subplot(111, projection="3d")
    th, ph = np.meshgrid(np.linspace(0, 2 * np.pi, 35), np.linspace(0, np.pi / 2, 18))
    ax.plot_surface(R * np.sin(ph) * np.cos(th), R * np.sin(ph) * np.sin(th), R * np.cos(ph), alpha=0.3, color="tab:blue")
    rr, th2 = np.meshgrid(np.linspace(0, R, 15), np.linspace(0, 2 * np.pi, 35))
    ax.plot_surface(rr * np.cos(th2), rr * np.sin(th2), np.zeros_like(rr), alpha=0.3, color="tab:cyan")
    ax.set(xlabel="x", ylabel="y", zlabel="z", title="Верхний полушар (z >= 0)")
    ax.set_box_aspect([2 * R, 2 * R, R])
    plt.savefig("figures/sec2_3_domain.pdf", bbox_inches="tight")
    plt.close()

    run_3d(
        "2.3 Сферические координаты",
        lambda r, th, ph: (r**4) * (np.cos(ph) ** 2) * np.sin(ph),
        lambda r, th, ph: (r**2) * np.sin(ph),
        ((0, R), (0, 2 * np.pi), (0, np.pi / 2)),
        64 * np.pi / 15, 2 * np.pi * R**3 / 3,
        "sec2_3_err.pdf",
    )


if __name__ == "__main__":
    section1()
    section2()