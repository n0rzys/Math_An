import os
import numpy as np
import matplotlib.pyplot as plt
from solution import midpoint_2d, trapezoid_2d

os.makedirs("figures", exist_ok=True)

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


def run(name, f, Lx, Ly, exact, fname):
    hs = [max(Lx / n, Ly / n) for n in ns]
    em, et = [], []
    print(f"\n{name} (точное = {exact:.6f})")
    for n, h in zip(ns, hs):
        m = midpoint_2d(f, Lx, Ly, n)
        t = trapezoid_2d(f, Lx, Ly, n)
        em.append(abs(m - exact))
        et.append(abs(t - exact))
        print(f"n={n:2d} | h={h:.5f} | mid={m:.6f} (err={em[-1]:.2e}) | trap={t:.6f} (err={et[-1]:.2e})")

    hs, em, et = np.array(hs), np.array(em), np.array(et)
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

run("Интеграл I1", f1, a, b, 13 / 3, "sec1_err_I1.pdf")
run("Интеграл I2", g2, 1.0, 1.0, 1.0, "sec1_err_I2.pdf")