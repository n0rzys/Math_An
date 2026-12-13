import numpy as np


def midpoint_2d(f, a, b, n):
    hx = a / n
    hy = b / n
    x = (np.arange(n) + 0.5) * hx
    y = (np.arange(n) + 0.5) * hy
    X, Y = np.meshgrid(x, y, indexing="ij")
    return hx * hy * np.sum(f(X, Y))


def trapezoid_2d(f, a, b, n):
    hx = a / n
    hy = b / n
    x = np.linspace(0, a, n + 1)
    y = np.linspace(0, b, n + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")

    w = np.ones(n + 1)
    w[0] = 0.5
    w[-1] = 0.5
    W = np.outer(w, w)

    return hx * hy * np.sum(W * f(X, Y))

def midpoint_3d(g, bounds, n):
    (u_min, u_max), (v_min, v_max), (w_min, w_max) = bounds
    h1 = (u_max - u_min) / n
    h2 = (v_max - v_min) / n
    h3 = (w_max - w_min) / n

    u = u_min + (np.arange(n) + 0.5) * h1
    v = v_min + (np.arange(n) + 0.5) * h2
    w = w_min + (np.arange(n) + 0.5) * h3
    U, V, W = np.meshgrid(u, v, w, indexing="ij")

    return h1 * h2 * h3 * np.sum(g(U, V, W))

