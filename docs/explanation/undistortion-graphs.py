#!/usr/bin/env python3
"""Generate explanatory graphs for fisheye undistortion algorithm."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT_DIR = Path(__file__).parent / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Camera params (Depan) ──────────────────────────────────────────
PIXEL_SIZE_MM = 0.00107
f_mm = 1.68838418
f_px = f_mm / PIXEL_SIZE_MM
cx_mm = -0.631575
cy_mm = 0.137446
cx = 5984 / 2 + cx_mm / PIXEL_SIZE_MM
cy = 5984 / 2 + cy_mm / PIXEL_SIZE_MM
k1, k2, k3, k4 = 0.109074, -0.067255, 0.0265029, -0.00479335

DPI = 120

# ═══════════════════════════════════════════════════════════════════
# FIGURE 1: Distortion polynomial — θ_d vs θ
# ═══════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 5), dpi=DPI)

theta = np.linspace(0, np.pi / 2, 2000)
theta_d = theta * (1 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)

ax.plot(theta, theta, "k--", linewidth=1.5, label="Pinhole (tanpa distorsi)")
ax.plot(theta, theta_d, "#2563eb", linewidth=2.5, label=f"Fisheye Depan (k1-k4)")

# shading the gap
ax.fill_between(theta, theta, theta_d, alpha=0.15, color="#2563eb", label="_nolegend_")

ax.set_xlabel("θ (rad) — sudut datang sinar dari optical axis", fontsize=11)
ax.set_ylabel("θ_d (rad) — sudut setelah distorsi", fontsize=11)
ax.set_title("Kurva Distorsi Radial Fisheye", fontsize=14, fontweight="bold")
ax.legend(fontsize=10, loc="upper left")
ax.set_xlim(0, np.pi / 2)
ax.set_ylim(0, np.pi / 2)
ax.grid(True, alpha=0.3)

# annotation
ax.annotate("Semakin besar gap →\nsemakin kuat distorsi",
            xy=(0.8, 0.55), fontsize=9, fontstyle="italic",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.8))
ax.annotate("",
            xy=(0.65, 0.43), xytext=(0.8, 0.55),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5))

plt.tight_layout()
fig.savefig(OUT_DIR / "distortion-curve.png", dpi=DPI)
plt.close(fig)
print(f"Saved: {OUT_DIR / 'distortion-curve.png'}")

# ═══════════════════════════════════════════════════════════════════
# FIGURE 2: Scale factor vs normalized radius
# ═══════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 5), dpi=DPI)

r_norm = np.linspace(0, 3.0, 2000)  # normalized radius
theta_vals = np.arctan(r_norm)
theta_d_vals = theta_vals * (
    1 + k1 * theta_vals**2 + k2 * theta_vals**4 + k3 * theta_vals**6 + k4 * theta_vals**8
)

# scale = θ_d / r
scale = np.where(r_norm > 1e-10, theta_d_vals / r_norm, 1.0)

ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=1, alpha=0.6)
ax.plot(r_norm, scale, "#dc2626", linewidth=2.5)
ax.set_xlabel("Normalized radius r (px dari pusat ÷ focal length)", fontsize=11)
ax.set_ylabel("Scale factor = θ_d / r", fontsize=11)
ax.set_title("Scale Factor vs Jarak dari Pusat Gambar", fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3)

# annotate key regions
ax.annotate("Pusat: scale ≈ 1\n(tidak ada perubahan)",
            xy=(0.1, 1.005), fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc"))
ax.annotate("Tepi: scale > 1\n(piksel digeser ke luar)",
            xy=(2.0, 1.15), fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc"))

# mark image corners
# max radius in pixels = sqrt((2992)² + (2992)²) ≈ 4230
# normalized = 4230 / fx ≈ 4230 / 1578 ≈ 2.68
corner_r = np.sqrt(2992**2 + 2992**2) / f_px
ax.axvline(x=corner_r, color="#2563eb", linestyle=":", linewidth=1.5, alpha=0.6)
ax.annotate(f"Tepi gambar\n(r={corner_r:.2f})",
            xy=(corner_r, ax.get_ylim()[1] * 0.9), fontsize=9, color="#2563eb",
            ha="center")

plt.tight_layout()
fig.savefig(OUT_DIR / "scale-factor.png", dpi=DPI)
plt.close(fig)
print(f"Saved: {OUT_DIR / 'scale-factor.png'}")

# ═══════════════════════════════════════════════════════════════════
# FIGURE 3: Grid distortion visualization (before/after)
# ═══════════════════════════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), dpi=DPI)

# Create a grid in undistorted (pinhole) space
# Use normalized coordinates
span = 2.2
n_lines = 11
offsets = np.linspace(-span, span, n_lines)

undistorted_lines_x = []  # vertical lines in undistorted space
undistorted_lines_y = []  # horizontal lines in undistorted space

for off in offsets:
    # vertical line: x = off, y from -span to span
    ys = np.linspace(-span, span, 500)
    xs = np.full_like(ys, off)
    undistorted_lines_x.append((xs, ys))

    # horizontal line: y = off, x from -span to span
    xs = np.linspace(-span, span, 500)
    ys = np.full_like(xs, off)
    undistorted_lines_y.append((xs, ys))


def forward_fisheye(x_norm, y_norm, fx, k1, k2, k3, k4):
    """Map normalized pinhole coords → distorted fisheye normalized coords."""
    r = np.sqrt(x_norm**2 + y_norm**2)
    theta = np.arctan(r)
    theta_d = theta * (1 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
    scale = np.where(r > 1e-10, theta_d / r, 1.0)
    return x_norm * scale, y_norm * scale


# Plot undistorted grid (left)
for xs, ys in undistorted_lines_x:
    ax1.plot(xs, ys, color="#2563eb", linewidth=1.2, alpha=0.7)
for xs, ys in undistorted_lines_y:
    ax1.plot(xs, ys, color="#2563eb", linewidth=1.2, alpha=0.7)

ax1.set_xlim(-span, span)
ax1.set_ylim(-span, span)
ax1.set_aspect("equal")
ax1.set_title("Pinhole (Undistorted)\n— Grid seragam", fontsize=13, fontweight="bold")
ax1.set_xlabel("x (normalized)")
ax1.set_ylabel("y (normalized)")
ax1.grid(True, alpha=0.2)

# Plot distorted grid (right) — map each point through fisheye model
for xs, ys in undistorted_lines_x:
    xd, yd = forward_fisheye(xs, ys, f_px, k1, k2, k3, k4)
    ax2.plot(xd, yd, color="#dc2626", linewidth=1.2, alpha=0.7)
for xs, ys in undistorted_lines_y:
    xd, yd = forward_fisheye(xs, ys, f_px, k1, k2, k3, k4)
    ax2.plot(xd, yd, color="#dc2626", linewidth=1.2, alpha=0.7)

ax2.set_xlim(-span, span)
ax2.set_ylim(-span, span)
ax2.set_aspect("equal")
ax2.set_title("Fisheye (Distorted)\n— Grid melengkung di tepi", fontsize=13, fontweight="bold")
ax2.set_xlabel("x (normalized)")
ax2.set_ylabel("y (normalized)")
ax2.grid(True, alpha=0.2)

# Overlay a circle marking the image boundary
circle = plt.Circle((0, 0), span, fill=False, color="gray", linestyle="--", linewidth=1, alpha=0.4)
ax2.add_patch(circle)

plt.tight_layout()
fig.savefig(OUT_DIR / "grid-distortion.png", dpi=DPI)
plt.close(fig)
print(f"Saved: {OUT_DIR / 'grid-distortion.png'}")

# ═══════════════════════════════════════════════════════════════════
# FIGURE 4: Pixel displacement map (radial profile)
# ═══════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 5), dpi=DPI)

# displacement = (scale - 1) * r_norm * fx
# This is how many pixels each point gets pushed outward
pixels_from_center = r_norm * f_px
displacement = (scale - 1) * pixels_from_center

ax.plot(pixels_from_center, displacement, "#059669", linewidth=2.5)
ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
ax.set_xlabel("Jarak dari pusat gambar (piksel)", fontsize=11)
ax.set_ylabel("Perpindahan piksel (pixel)", fontsize=11)
ax.set_title("Seberapa Jauh Piksel \"Bergeser\" Saat Undistortion", fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3)

# mark image center and corner
ax.annotate("Pusat gambar\ntidak bergerak",
            xy=(100, 20), fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc"))
ax.annotate(f"Tepi: ~{displacement[-1]:.0f} px\ndigeser ke luar",
            xy=(pixels_from_center[-1], displacement[-1]), fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc"))

plt.tight_layout()
fig.savefig(OUT_DIR / "pixel-displacement.png", dpi=DPI)
plt.close(fig)
print(f"Saved: {OUT_DIR / 'pixel-displacement.png'}")

# ═══════════════════════════════════════════════════════════════════
# FIGURE 5: Comparison — Depan vs Belakang distortion curves
# ═══════════════════════════════════════════════════════════════════
# Belakang params
bk1, bk2, bk3, bk4 = 0.108703, -0.0671048, 0.0257648, -0.00455304

fig, ax = plt.subplots(figsize=(7, 5), dpi=DPI)

theta_d_depan = theta * (1 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
theta_d_belakang = theta * (1 + bk1 * theta**2 + bk2 * theta**4 + bk3 * theta**6 + bk4 * theta**8)

ax.plot(theta, theta, "k--", linewidth=1, label="Pinhole (tanpa distorsi)")
ax.plot(theta, theta_d_depan, "#2563eb", linewidth=2, label="Depan (screen side)")
ax.plot(theta, theta_d_belakang, "#dc2626", linewidth=2, label="Belakang (opposite side)")

ax.set_xlabel("θ (rad)", fontsize=11)
ax.set_ylabel("θ_d (rad)", fontsize=11)
ax.set_title("Perbandingan Distorsi: Depan vs Belakang", fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.set_xlim(0, np.pi / 2)
ax.set_ylim(0, np.pi / 2)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(OUT_DIR / "comparison-depan-belakang.png", dpi=DPI)
plt.close(fig)
print(f"Saved: {OUT_DIR / 'comparison-depan-belakang.png'}")

print("\nAll graphs generated successfully.")
