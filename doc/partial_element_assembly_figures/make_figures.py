#!/usr/bin/env python3
"""Figures of doc/partial_element_assembly.md. Run from this directory: python3 make_figures.py"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

INK, MUTED, SURF, GRID = '#0b0b0b', '#52514e', '#fcfcfb', '#d9d8d3'
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
plt.rcParams.update({'font.size': 12, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'text.color': INK})


def box(ax, x, y, w, h, text, color, fs=10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                facecolor=color, edgecolor='none', alpha=0.18))
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                facecolor='none', edgecolor=color, linewidth=1.5))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, color=INK)


def arrow(ax, x0, y0, x1, y1, text=None, color=MUTED, dy=0.17, style='-|>', ls='-'):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=1.5, linestyle=ls,
                                shrinkA=2, shrinkB=2))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha='center', va='bottom', fontsize=9,
                color=color)


def figure_dataflow():
    """T -> L -> E -> points -> E -> L -> T, and what each path skips."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xlim(0, 10.6); ax.set_ylim(-0.05, 4.35); ax.axis('off')
    xs = [0.6, 2.35, 4.1, 5.3, 6.5, 8.25, 10.0]
    labels = ['T-vector\n$\\mathbf{u}_\\mathrm{T}$', 'L-vector\n$\\mathbf{u}_\\mathrm{L}$',
              'E-vector\n$\\mathbf{u}_\\mathrm{E}$', 'points\n$q$', 'E-vector\n$\\mathbf{y}_\\mathrm{E}$',
              'L-vector\n$\\mathbf{y}_\\mathrm{L}$', 'T-vector\n$\\mathbf{y}_\\mathrm{T}$']
    cols = [MUTED, BLUE, ORANGE, AQUA, ORANGE, BLUE, MUTED]
    y = 2.9
    for x, l, c in zip(xs, labels, cols):
        box(ax, x, y, 1.15 if x not in (5.3,) else 0.85, 0.95, l, c, fs=11)
    ops = ['$\\mathbf{P}$\ncopy', '$\\mathbf{R}$\ngather', 'steps\n1–2', 'steps\n4–5',
           '$\\mathbf{R}^{\\mathsf{T}}$\nscatter-add', '$\\mathbf{P}^{\\mathsf{T}}$\nsum copies']
    for i in range(6):
        x0 = xs[i] + (0.5 if i != 3 else 0.4); x1 = xs[i + 1] - (0.5 if i + 1 != 3 else 0.4)
        arrow(ax, x0, y, x1, y)
        ax.text((x0 + x1) / 2, y - 0.62, ops[i], ha='center', va='top', fontsize=10, color=MUTED)
    ax.text(5.3, y + 0.62, 'step 3: $\\mathbf{C}_q$', ha='center', fontsize=10, color=AQUA)
    # PA restricted / fused host path
    yy = 1.25
    ax.plot([xs[1], xs[1]], [y - 0.45, yy + 0.05], color=BLUE, lw=1.2, ls=':')
    ax.plot([xs[5], xs[5]], [y - 0.45, yy + 0.05], color=BLUE, lw=1.2, ls=':')
    arrow(ax, xs[1], yy, xs[5], yy, color=ORANGE)
    ax.text((xs[1] + xs[5]) / 2, yy + 0.08,
            'host, no OpenMP: PA restricted path and fused EA\ngather and scatter inside the kernel',
            ha='center', va='bottom', fontsize=10, color=INK, bbox=dict(facecolor=SURF, edgecolor='none', pad=1))
    yy = 0.15
    ax.plot([xs[1], xs[1]], [1.25, yy + 0.05], color=BLUE, lw=1.2, ls=':')
    ax.plot([xs[5], xs[5]], [1.25, yy + 0.05], color=BLUE, lw=1.2, ls=':')
    arrow(ax, xs[1], yy, xs[5], yy, color=BLUE)
    ax.text((xs[1] + xs[5]) / 2, yy + 0.08,
            'node-block matrix $\\mathbf{A}$: one sparse product, L-vector to L-vector',
            ha='center', va='bottom', fontsize=10, color=INK, bbox=dict(facecolor=SURF, edgecolor='none', pad=1))
    ax.text(0.0, 4.3, 'Applying $\\mathbf{K} = \\mathbf{P}^{\\mathsf{T}}\\mathbf{R}^{\\mathsf{T}}\\,'
            '\\mathrm{blockdiag}_e(\\mathbf{K}^e)\\,\\mathbf{R}\\,\\mathbf{P}$ to a Krylov vector',
            fontsize=12, color=INK, va='top')
    fig.tight_layout(); fig.savefig('fig1_data_flow.png', dpi=160); plt.close(fig)


def grid(ax, ox, oy, rows, cols, title, mark=None, color=BLUE, step=0.32):
    for r in range(rows):
        for c in range(cols):
            hit = mark is not None and mark(r, c)
            ax.add_patch(Rectangle((ox + c * step, oy + r * step), step * 0.86, step * 0.86,
                                   facecolor=color if hit else SURF, edgecolor=color if hit else GRID,
                                   linewidth=1.0, alpha=0.85 if hit else 1.0))
    ax.text(ox + cols * step / 2, oy + rows * step + 0.12, title, ha='center', va='bottom', fontsize=8.5)


def figure_sumfact():
    """Three 1D contractions for one element of order 2 (n1 = 3); each stage is n1 x n1 x n1."""
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.set_xlim(0, 10.4); ax.set_ylim(-1.25, 2.15); ax.axis('off')
    stages = [('nodal values', '$(a_0, a_1, a_2)$', MUTED, ('$a_0$', '$a_1$')),
              ('direction 0: $\\sum_{a_0}\\phi$ or $\\phi\'$', '$(q_0, a_1, a_2)$', BLUE, ('$q_0$', '$a_1$')),
              ('direction 1: $\\sum_{a_1}\\phi$ or $\\phi\'$', '$(q_0, q_1, a_2)$', ORANGE, ('$q_0$', '$q_1$')),
              ('direction 2, then steps 2–4', '$(q_0, q_1, q_2)$', AQUA, ('$q_0$', '$q_1$'))]
    ox = [0.5, 3.1, 5.7, 8.3]; st = 0.42
    for i, ((t, idx, c, (xl, yl)), x) in enumerate(zip(stages, ox)):
        for r in range(3):
            for cc in range(3):
                ax.add_patch(Rectangle((x + cc * st, 0.2 + r * st), st * 0.88, st * 0.88,
                                       facecolor=c, edgecolor=c, alpha=0.75))
        ax.text(x + 1.5 * st, 0.2 + 3 * st + 0.12, t, ha='center', va='bottom', fontsize=11)
        ax.text(x + 1.5 * st, 0.02, xl + ' →', ha='center', va='top', fontsize=10, color=MUTED)
        ax.text(x - 0.08, 0.2 + 1.5 * st, yl + '\n↑', ha='right', va='center', fontsize=10, color=MUTED)
        ax.text(x + 1.5 * st, -0.32, idx, ha='center', va='top', fontsize=11)
        if i < 3:
            arrow(ax, x + 3 * st + 0.15, 0.2 + 1.5 * st, ox[i + 1] - 0.35, 0.2 + 1.5 * st)
    ax.text(5.2, -0.72, 'each stage: $n_1^4$ multiply-adds per component and table combination; '
            '$48\\,n_1^4$ with the transposed pass.\n'
            'GPU: one thread per column $(q_0, q_1)$, walking $q_2$.',
            ha='center', va='top', fontsize=10, color=MUTED)
    fig.tight_layout(); fig.savefig('fig2_sum_factorization.png', dpi=160); plt.close(fig)


def figure_sell():
    """Sliced ELLPACK with slice width n_s = 4 (32 on GPUs)."""
    lens = [3, 5, 4, 2, 6, 6, 3, 5]
    ns = 4
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw={'width_ratios': [1, 1.7]})
    for ax in (a1, a2):
        ax.axis('off'); ax.set_aspect('equal')
    # left: rows with their blocks, padded to the slice maximum
    num = 0
    for s in range(2):
        rows = range(s * ns, (s + 1) * ns)
        width = max(lens[r] for r in rows)
        for r in rows:
            for k in range(width):
                real = k < lens[r]
                a1.add_patch(Rectangle((k, -r - 0.4 * s), 0.9, 0.9,
                                       facecolor=BLUE if real else SURF,
                                       edgecolor=BLUE if real else MUTED,
                                       hatch=None if real else '///', alpha=0.85 if real else 1, lw=1))
            a1.text(-0.35, -r - 0.4 * s + 0.45, f'row {r}', ha='right', va='center', fontsize=10)
        a1.text(width + 0.25, -(s * ns + 1.5) - 0.4 * s + 0.45, f'slice {s}\n(padded\nto {width})',
                fontsize=10, va='center', color=MUTED)
    a1.set_xlim(-1.6, 8.5); a1.set_ylim(-9.0, 1.4)
    a1.text(-1.5, 1.0, 'block rows (nodes $I$), $3\\times3$ blocks', fontsize=10.5, va='bottom')
    # right: storage order of slice 0
    width = max(lens[:ns]); pos = 0
    for k in range(width):
        for l in range(ns):
            real = k < lens[l]
            x = pos % 10; y = -(pos // 10)
            a2.add_patch(Rectangle((x, y), 0.9, 0.9, facecolor=BLUE if real else SURF,
                                   edgecolor=BLUE if real else MUTED, hatch=None if real else '///',
                                   alpha=0.85 if real else 1, lw=1))
            a2.text(x + 0.45, y + 0.45, f'{l}', ha='center', va='center', fontsize=10,
                    color=SURF if real else INK,
                    bbox=None if real else dict(facecolor=SURF, edgecolor='none', pad=0.5))
            pos += 1
    a2.set_xlim(-0.5, 10.5); a2.set_ylim(-2.8, 1.6)
    a2.text(-0.3, 1.05, 'storage of slice 0, block positions in order\n(number = row): position 0 of rows 0–3, then 1, …',
            fontsize=10.5, va='bottom')
    a2.add_patch(Rectangle((0, -2.6), 0.9, 0.9, facecolor=BLUE, alpha=0.85))
    a2.text(1.1, -2.15, 'block: 9 values', va='center', fontsize=10)
    a2.add_patch(Rectangle((5.2, -2.6), 0.9, 0.9, facecolor=SURF, edgecolor=MUTED, hatch='///'))
    a2.text(6.3, -2.15, 'padding: column $-1$, zeros', va='center', fontsize=10)
    fig.tight_layout(); fig.savefig('fig3_sliced_ellpack.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    figure_dataflow(); figure_sumfact(); figure_sell()
