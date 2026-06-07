import sys
SPKG = ('C:/Users/rober/AppData/Local/Packages/'
        'PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0/'
        'LocalCache/local-packages/Python313/site-packages')
sys.path.insert(0, SPKG)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from SpiralMap import models_ as sp

# ── constants ──────────────────────────────────────────────
Rsun    = 8.277          # kpc  (Reid+2019)
# SpiralMap GC convention: Sun at (-Rsun, 0); GC at (0, 0)
# After 90° CW rotation (new_x = old_y, new_y = -old_x):
#   Sun → (0, +Rsun)  = top  ✓
OUTFILE = r'C:\Users\rober\AppData\Local\Temp\mw_spiral_arms.png'
BGCOL   = '#07070f'

def rot(x, y):
    """90° clockwise: (x, y) → (y, -x)"""
    return np.asarray(y), -np.asarray(x)

# ── arm styles (Reid 2019) ─────────────────────────────────
# (color, label, linewidth_confirmed, frac-along-confirmed-range for label)
REID_STYLE = {
    '3-kpc':   ('#e74c3c', '3-kpc',      2.2, 0.50),
    'Norma':   ('#9b59b6', 'Norma',       2.8, 0.45),
    'Sct-Cen': ('#e67e22', 'Sct-Cen',     3.2, 0.45),
    'Sgr-Car': ('#2ecc71', 'Sgr-Car',     3.2, 0.52),
    'Local':   ('#f1c40f', 'Local Arm',   2.4, 0.55),
    'Perseus': ('#3498db', 'Perseus',      3.2, 0.55),
    'Outer':   ('#1abc9c', 'Outer Arm',   2.0, 0.55),
}
CEPH_COL = {'Scutum': '#ff6b6b', 'Sag-Car': '#55efc4',
            'Orion':  '#ffeaa7', 'Perseus': '#74b9ff'}

# Extra degrees beyond observed range shown as faint extrapolation
EXT_MARGIN = 80   # degrees on each side

# ── figure ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 9), dpi=160)
ax.set_facecolor(BGCOL)
fig.patch.set_facecolor(BGCOL)

# ── concentric rings ───────────────────────────────────────
theta = np.linspace(0, 2 * np.pi, 500)
for r in range(2, 18, 2):
    ax.plot(r * np.sin(theta), r * np.cos(theta),
            color='white', lw=0.28, alpha=0.14, ls=':', zorder=3)
for r in [4, 8, 12, 16]:
    ax.text(r * 0.72, r * 0.72, f'{r} kpc',
            color='white', fontsize=6, alpha=0.38, zorder=3, ha='left')

# ── Reid 2019 arms: faint extrapolation + thick confirmed ──
spirals = sp.main_(Rsun=Rsun)
r_model = spirals.models_class['Reid_2019']

for arm, (col, lbl, lw, frac) in REID_STYLE.items():
    params = r_model.getparams(arm)
    b0_min = params['beta_min']
    b0_max = params['beta_max']

    # --- faint extrapolation beyond observed range ---
    params_ext = dict(params)
    params_ext['beta_min'] = b0_min - EXT_MARGIN
    params_ext['beta_max'] = b0_max + EXT_MARGIN
    xk_e, yk_e = r_model.model_(params_ext)[:2]
    rx_e, ry_e = rot(xk_e, yk_e)
    ax.plot(rx_e, ry_e, color=col, lw=lw * 0.55, alpha=0.28, zorder=5)

    # --- confirmed (georreferenced) range — thick & bright ---
    xk, yk = r_model.model_(params)[:2]
    rx, ry = rot(xk, yk)
    if len(rx) < 3:
        continue
    stroke = [pe.Stroke(linewidth=lw + 2.2, foreground='white', alpha=0.12),
              pe.Normal()]
    ax.plot(rx, ry, color=col, lw=lw, zorder=6, path_effects=stroke)

    # label at frac of confirmed range
    fi = int(len(rx) * frac)
    fi = max(0, min(len(rx) - 1, fi))
    ax.text(rx[fi], ry[fi], lbl, color=col, fontsize=7, fontweight='bold',
            ha='center', va='bottom',
            path_effects=[pe.withStroke(linewidth=2.5, foreground=BGCOL)],
            zorder=9)

# ── Drimmel Ceph 2024 (dashed, observed range) ─────────────
spirals_c = sp.main_(Rsun=Rsun)
for arm, col in CEPH_COL.items():
    spirals_c.readout({'plot': False, 'coordsys': 'GC', 'polarproj': False,
                       'armcolour': col, 'markersize': 2,
                       'markSunGC': False, 'polargrid': False},
                      model='Drimmel_Ceph_2024', arm=arm)
    rx, ry = rot(spirals_c.dout['xgc'], spirals_c.dout['ygc'])
    if len(rx) < 3:
        continue
    ax.plot(rx, ry, color=col, lw=1.4, ls='--', alpha=0.60, zorder=5)

# ── GC marker ──────────────────────────────────────────────
ax.scatter(0, 0, s=220, c='white', marker='*', zorder=10, edgecolors='none')
ax.text(0.5, 0.6, 'GC', color='white', fontsize=8, zorder=10,
        path_effects=[pe.withStroke(linewidth=2, foreground=BGCOL)])

# ── Sun marker  (-Rsun, 0) → (0, +Rsun) after rotation ────
sx, sy = rot(-Rsun, 0)
ax.scatter(sx, sy, s=200, c='#FFD700', marker='o',
           edgecolors='white', linewidths=0.8, zorder=10)
ax.text(float(sx) + 0.5, float(sy), '☉  Sol', color='#FFD700', fontsize=9,
        va='center', zorder=10,
        path_effects=[pe.withStroke(linewidth=2.5, foreground=BGCOL)])

# ── line Sol–GC ────────────────────────────────────────────
ax.plot([0, float(sx)], [0, float(sy)],
        color='white', lw=0.5, ls='--', alpha=0.25, zorder=4)
ax.text(0.4, float(sy) / 2, f'{Rsun:.2f} kpc', color='white', fontsize=6.5,
        ha='left', alpha=0.4, zorder=4)

# ── legend ─────────────────────────────────────────────────
from matplotlib.lines import Line2D
handles = (
    [Line2D([0], [0], color=c, lw=lw, label=lbl)
     for arm, (c, lbl, lw, _) in REID_STYLE.items()]
  + [Line2D([0], [0], color='white', lw=1.4, ls='--', alpha=0.60,
             label='Drimmel+2024 (Cefèides)')]
)
ax.legend(handles=handles, loc='lower right', fontsize=6.5,
          framealpha=0.4, facecolor=BGCOL, edgecolor='#555',
          labelcolor='white', handlelength=1.8)

# ── axes & title ───────────────────────────────────────────
lim = 16
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel(r'$Y_\mathrm{GC}$ (kpc)', color='white', fontsize=12)
ax.set_ylabel(r'$-X_\mathrm{GC}$ (kpc)', color='white', fontsize=12)
ax.tick_params(colors='white', labelsize=9)
for sp_ in ax.spines.values():
    sp_.set_edgecolor('#444')

ax.set_title(
    'Braços espirals de la Via Làctia  —  coordenades galactocèntriques\n'
    'Reid+2019 (masers VLBI, línies)  ·  Drimmel+2024 (Cefèides, --)',
    color='white', fontsize=9, pad=9)

plt.tight_layout()
plt.savefig(OUTFILE, dpi=160, bbox_inches='tight',
            facecolor=fig.get_facecolor())
print(f'Guardat: {OUTFILE}')
