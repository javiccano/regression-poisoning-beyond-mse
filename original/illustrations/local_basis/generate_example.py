"""Compact appendix illustration of feasible region-wide prediction preservation."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/theorem1-example-matplotlib')
import json
import numpy as np
from numpy.polynomial.legendre import legvander
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
FIGURES = OUT / 'figures'
FIGURES.mkdir(exist_ok=True)
LAMBDA = .1
RADIUS = .095
x = np.linspace(-1, 1, 21)
y = .4 + np.sin(2.5*x) + .25*np.cos(4*x) + np.random.default_rng(42).normal(0, .06, len(x))
xt = np.linspace(-.2, .2, 41)
xo = np.r_[np.linspace(-1, -.21, 80), np.linspace(.21, 1, 80)]
grid = np.linspace(-1, 1, 1001)
def phi(x):
    """A fixed global polynomial component and one compact-support component."""
    x = np.asarray(x)
    h = np.where(np.abs(x)<RADIUS, (1-(x/RADIUS)**2)**2, 0.)
    return np.column_stack([(1-h[:,None])*legvander(x,5),h])
P, FT, FO = phi(x), phi(xt), phi(xo)
A = P.T@P + LAMBDA*np.eye(7)
B = np.linalg.inv(A)
w0 = np.linalg.solve(A, P.T@y)
assert np.linalg.matrix_rank(P) == 7 and np.linalg.matrix_rank(FO) == 6
# These structural zeros hold algebraically for the specified clean grid:
# only x=0 has h nonzero, where h=1 and all global components vanish.
assert np.all(A[:-1,-1] == 0) and A[-1,-1] == 1+LAMBDA
assert np.all(FO[:,-1] == 0) and np.any(FT[:,-1] != 0)
e_local = np.eye(7)[:,-1]
assert np.all(phi([0])[0] == e_local)
np.testing.assert_allclose(B@e_local,e_local/(1+LAMBDA),atol=1e-15)
# The local parameter affects target features but vanishes on every non-target
# feature. The second panel uses the same basis with a different poisoning
# location, showing that rho=infinity permits, but does not force, selectivity.
rho = np.inf
cases = []
for eta in [.5]:
    for xp in [0., .1]:
        z = phi([xp])[0]
        direction = B@z
        scale = eta/np.sqrt(np.mean((FT@direction)**2))
        yp = float(z@w0 + scale*(1+z@direction))
        Pa, ya = np.vstack([P, z]), np.r_[y, yp]
        wp = np.linalg.solve(Pa.T@Pa + LAMBDA*np.eye(7), Pa.T@ya)
        independently_fitted = np.linalg.lstsq(np.vstack([Pa, np.sqrt(LAMBDA)*np.eye(7)]),
                                             np.r_[ya, np.zeros(7)], rcond=None)[0]
        np.testing.assert_allclose(wp, independently_fitted, atol=2e-13)
        dw = wp-w0
        np.testing.assert_allclose(dw, scale*direction, atol=2e-13)
        dt = float(np.sqrt(np.mean((FT@dw)**2)))
        do = float(np.sqrt(np.mean((FO@dw)**2)))
        np.testing.assert_allclose(dt, eta, atol=2e-13)
        if xp == 0:
            np.testing.assert_allclose(dw[:-1],0,atol=2e-13)
            np.testing.assert_allclose(dw[-1],(yp-w0[-1])/(2+LAMBDA),atol=2e-13)
            np.testing.assert_allclose(phi(grid[np.abs(grid)>.2])@dw,0,atol=2e-13)
            np.testing.assert_allclose(do,0,atol=2e-13)
        else:
            assert z[-1] == 0 and do > .01
            np.testing.assert_allclose(dw[-1],0,atol=2e-13)
        cases.append(dict(target_rms=dt, non_target_rms=do, lower_bound=dt/rho,
                          poisoning_feature=xp, poisoning_label=yp,
                          coefficients=wp.tolist(), parameter_change=dw.tolist()))

plt.rcParams.update({'font.family':'DejaVu Sans', 'mathtext.fontset':'dejavusans',
                     'font.size':6.5, 'xtick.labelsize':6, 'ytick.labelsize':6,
                     'pdf.fonttype':42, 'ps.fonttype':42})
clean = phi(grid)@w0
def draw(ax, i):
    c = cases[i]
    poisoned = phi(grid)@np.array(c['coefficients'])
    ax.set_axisbelow(True)
    ax.grid(True, color='#d8d8d8', linewidth=.4)
    ax.axvspan(-.2, .2, color='#F3D990', alpha=.28)
    if i == 1:
        ax.fill_between(grid, clean, poisoned, where=np.abs(grid)>.2,
                        color='#D18B32', alpha=.25, linewidth=0)
    ax.plot(grid, clean, '--', color='#222222', lw=.9, zorder=3)
    ax.plot(grid, poisoned, color='#009E73', lw=1.35, zorder=2)
    ax.scatter(x, y, s=4, c='#8f8f8f', alpha=.55, linewidths=0, zorder=4)
    ax.scatter([c['poisoning_feature']], [c['poisoning_label']], s=17,
               marker='D', c='#009E73', edgecolor='#111111', linewidth=.5, zorder=5)
    displayed_other='0' if i==0 else f'{c["non_target_rms"]:.3f}'
    ax.text(.025, .97, rf'$\Delta_O={displayed_other}$',
            transform=ax.transAxes, va='top', fontsize=7,
            bbox=dict(facecolor='white', edgecolor='none', alpha=.93, pad=1), linespacing=1.25)
    ax.set_xlim(-1.04, 1.04)
    ax.set_ylim(-1.2, 6.35)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([0, 2, 4])
    ax.tick_params(length=2, width=.5, pad=1.5)
    for spine in ax.spines.values():
        spine.set_linewidth(.5)

# Half-column panels; final labels and letters are typeset in LaTeX.
for i, letter in enumerate('ab'):
    fig = plt.figure(figsize=(1.66, 1.05))
    ax = fig.add_axes([.14, .15, .845, .83])
    draw(ax, i)
    fig.savefig(FIGURES/f'theorem1_local_{letter}.pdf')
    plt.close(fig)

np.savetxt(OUT/'training.csv', np.c_[x,y], delimiter=',', header='feature,label', comments='')
np.savetxt(OUT/'evaluation_features.csv', np.c_[np.r_[xt,xo],np.r_[np.ones(len(xt)),np.zeros(len(xo))]],
           delimiter=',', header='feature,is_target', comments='')
np.savetxt(OUT/'predictions.csv', np.c_[grid, clean, *[phi(grid)@np.array(c['coefficients']) for c in cases]],
           delimiter=',', header='feature,clean,a,b', comments='')
result = dict(basis='((1-h)*P_0,...,(1-h)*P_5,h)', local_radius=RADIUS, ridge_penalty=LAMBDA,
              seed=42, noise_standard_deviation=.06, clean_coefficients=w0.tolist(),
              rho_star='infinity', feasible_poisoning_features=[-1,1], poisoning_labels='unrestricted',
              target_sample_count=len(xt), non_target_sample_count=len(xo), cases=cases)
(OUT/'results.json').write_text(json.dumps(result, indent=2)+'\n')
print('rho* =', rho)
for letter, c in zip('ab', cases):
    print(letter, {k:c[k] for k in ['target_rms','non_target_rms','lower_bound','poisoning_feature','poisoning_label']})
