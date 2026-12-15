"""Generate crisp, numeric EE Circuits 1 example schematics for CircuitVision."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arc

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
LW = 3.2


def _setup_ax(xlim, ylim):
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=120)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def _wire(ax, p1, p2):
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="black", lw=LW, solid_capstyle="round", zorder=2)


def _dot(ax, p):
    ax.plot(p[0], p[1], "o", color="black", markersize=7, zorder=4)


def _resistor(ax, p1, p2, body_len=1.5, amp=0.26, peaks=3):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux

    lead = (L - body_len) / 2.0
    xs = [x1, x1 + ux * lead]
    ys = [y1, y1 + uy * lead]

    segs = peaks * 2
    step = body_len / segs
    for k in range(segs):
        pos = lead + (k + 0.5) * step
        side = amp if k % 2 == 0 else -amp
        xs.append(x1 + ux * pos + nx * side)
        ys.append(y1 + uy * pos + ny * side)

    xs.extend([x1 + ux * (lead + body_len), x2])
    ys.extend([y1 + uy * (lead + body_len), y2])
    ax.plot(xs, ys, color="black", lw=LW, solid_joinstyle="round", solid_capstyle="round", zorder=3)


def _capacitor(ax, p1, p2, gap=0.24, plate=0.9):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux

    mid = L / 2.0
    c1 = (x1 + ux * (mid - gap / 2), y1 + uy * (mid - gap / 2))
    c2 = (x1 + ux * (mid + gap / 2), y1 + uy * (mid + gap / 2))
    _wire(ax, p1, c1)
    _wire(ax, c2, p2)
    for c in (c1, c2):
        ax.plot(
            [c[0] - nx * plate / 2, c[0] + nx * plate / 2],
            [c[1] - ny * plate / 2, c[1] + ny * plate / 2],
            color="black",
            lw=LW + 0.4,
            solid_capstyle="butt",
            zorder=3,
        )


def _inductor(ax, p1, p2, coils=4, r=0.22):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    angle = np.degrees(np.arctan2(dy, dx))

    body_len = coils * 2 * r
    lead = (L - body_len) / 2.0
    _wire(ax, p1, (x1 + ux * lead, y1 + uy * lead))
    _wire(ax, (x1 + ux * (lead + body_len), y1 + uy * (lead + body_len)), p2)

    for k in range(coils):
        cx = x1 + ux * (lead + (2 * k + 1) * r)
        cy = y1 + uy * (lead + (2 * k + 1) * r)
        arc = Arc((cx, cy), 2 * r, 2 * r * 1.15, angle=angle, theta1=0, theta2=180, color="black", lw=LW, zorder=3)
        ax.add_patch(arc)


def _dc_source(ax, p_bot, p_top, r=0.58):
    cx = (p_bot[0] + p_top[0]) / 2
    cy = (p_bot[1] + p_top[1]) / 2
    _wire(ax, p_bot, (cx, cy - r))
    _wire(ax, (cx, cy + r), p_top)
    ax.add_patch(Circle((cx, cy), r, fill=False, edgecolor="black", lw=LW, zorder=3))
    # '+' near top, '-' near bottom
    s = 0.14
    py = cy + 0.24
    ax.plot([cx - s, cx + s], [py, py], color="black", lw=2.6, zorder=4)
    ax.plot([cx, cx], [py - s, py + s], color="black", lw=2.6, zorder=4)
    my = cy - 0.25
    ax.plot([cx - s, cx + s], [my, my], color="black", lw=2.6, zorder=4)


def _ac_source(ax, p_bot, p_top, r=0.58):
    cx = (p_bot[0] + p_top[0]) / 2
    cy = (p_bot[1] + p_top[1]) / 2
    _wire(ax, p_bot, (cx, cy - r))
    _wire(ax, (cx, cy + r), p_top)
    ax.add_patch(Circle((cx, cy), r, fill=False, edgecolor="black", lw=LW, zorder=3))
    t = np.linspace(-np.pi, np.pi, 100)
    wx = cx + (t / np.pi) * (r * 0.58)
    wy = cy + np.sin(t) * (r * 0.28)
    ax.plot(wx, wy, color="black", lw=2.8, zorder=4)


def _label(ax, x, y, text, ha="center", va="center"):
    ax.text(x, y, text, fontsize=19, fontweight="bold", color="#111111", ha=ha, va=va, family="DejaVu Sans")


def build_dc_series_parallel():
    fig, ax = _setup_ax((-0.6, 10.6), (-0.4, 6.2))
    # Nodes: Left (1, 1..5), Mid (5.5, 1..5), Right (9.0, 1..5)
    _dc_source(ax, (1.2, 1.0), (1.2, 5.0))
    _label(ax, 0.25, 3.0, "12 V", ha="right")

    _resistor(ax, (1.2, 5.0), (5.5, 5.0))
    _label(ax, 3.35, 5.6, "4 Ω", va="bottom")

    _wire(ax, (5.5, 5.0), (9.0, 5.0))
    _dot(ax, (5.5, 5.0))

    _resistor(ax, (5.5, 5.0), (5.5, 1.0))
    _label(ax, 4.75, 3.0, "6 Ω", ha="right")

    _resistor(ax, (9.0, 5.0), (9.0, 1.0))
    _label(ax, 9.65, 3.0, "12 Ω", ha="left")

    _wire(ax, (1.2, 1.0), (5.5, 1.0))
    _wire(ax, (5.5, 1.0), (9.0, 1.0))
    _dot(ax, (5.5, 1.0))

    path = os.path.join(OUT_DIR, "dc-series-parallel.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    return path


def build_dc_superposition():
    fig, ax = _setup_ax((-0.6, 11.2), (-0.4, 6.2))
    _dc_source(ax, (1.2, 1.0), (1.2, 5.0))
    _label(ax, 0.25, 3.0, "12 V", ha="right")

    _resistor(ax, (1.2, 5.0), (5.3, 5.0))
    _label(ax, 3.25, 5.6, "4 Ω", va="bottom")

    _resistor(ax, (5.3, 5.0), (5.3, 1.0))
    _label(ax, 4.55, 3.0, "6 Ω", ha="right")

    _resistor(ax, (5.3, 5.0), (9.4, 5.0))
    _label(ax, 7.35, 5.6, "2 Ω", va="bottom")

    _dc_source(ax, (9.4, 1.0), (9.4, 5.0))
    _label(ax, 10.35, 3.0, "6 V", ha="left")

    _dot(ax, (5.3, 5.0))
    _wire(ax, (1.2, 1.0), (5.3, 1.0))
    _wire(ax, (5.3, 1.0), (9.4, 1.0))
    _dot(ax, (5.3, 1.0))

    path = os.path.join(OUT_DIR, "dc-superposition.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    return path


def build_ac_rlc_phasor():
    fig, ax = _setup_ax((-0.9, 10.8), (-0.4, 6.2))
    _ac_source(ax, (1.4, 1.0), (1.4, 5.0))
    _label(ax, 0.45, 3.0, "10∠0° V", ha="right")

    _resistor(ax, (1.4, 5.0), (5.4, 5.0))
    _label(ax, 3.4, 5.6, "100 Ω", va="bottom")

    _inductor(ax, (5.4, 5.0), (9.2, 5.0))
    _label(ax, 7.3, 5.65, "j50 Ω", va="bottom")

    _capacitor(ax, (9.2, 5.0), (9.2, 1.0))
    _label(ax, 9.9, 3.0, "-j40 Ω", ha="left")

    _wire(ax, (1.4, 1.0), (9.2, 1.0))

    path = os.path.join(OUT_DIR, "ac-rlc-phasor.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    return path


def build_dc_crossing():
    """Two loops whose wires cross without a dot: they share only the ground wire."""
    fig, ax = _setup_ax((-0.6, 11.0), (0.0, 6.0))
    _dc_source(ax, (1.0, 0.6), (1.0, 5.0))
    _label(ax, 0.1, 2.8, "12 V", ha="right")
    _resistor(ax, (1.0, 5.0), (5.0, 5.0))
    _label(ax, 3.0, 5.55, "4 Ω", va="bottom")
    _resistor(ax, (5.0, 5.0), (5.0, 3.5), body_len=1.1)
    _label(ax, 5.45, 4.25, "6 Ω", ha="left")
    _wire(ax, (5.0, 3.5), (5.0, 0.6))  # crossed by the wire below, not joined
    _dc_source(ax, (9.6, 0.6), (9.6, 5.0))
    _label(ax, 10.45, 2.8, "6 V", ha="left")
    _resistor(ax, (9.6, 5.0), (7.4, 5.0), body_len=1.2)
    _label(ax, 8.5, 5.55, "2 Ω", va="bottom")
    _wire(ax, (7.4, 5.0), (7.4, 2.4))
    _wire(ax, (7.4, 2.4), (3.0, 2.4))
    _resistor(ax, (3.0, 2.4), (3.0, 0.6), body_len=1.2)
    _label(ax, 2.45, 1.5, "3 Ω", ha="right")
    _wire(ax, (1.0, 0.6), (9.6, 0.6))
    _dot(ax, (3.0, 0.6))
    _dot(ax, (5.0, 0.6))

    path = os.path.join(OUT_DIR, "dc-crossing.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    for fn in (build_dc_series_parallel, build_dc_superposition, build_ac_rlc_phasor):
        print("Generated:", fn())
