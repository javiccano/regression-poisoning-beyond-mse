"""Proposition 1: preserved ridge predictions, changed calibrated intervals.

A fixed synthetic problem has lower observation noise near x=0. The defender
selects the residual-scale bandwidth (including a constant alternative) on
trusted tuning samples before injection. Separate trusted samples recalibrate
each system's interval multiplier. The attack uses neither calibration samples
nor the plotting grid. Its two labels are the clean prediction at zero +/- 1.
"""
from pathlib import Path
import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/theorem2-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/theorem2-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import legvander

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
from experiments.residual_scale import BANDWIDTH_GRID, rank_coordinate, residual_scale

FIGURES = OUT / "figures"
FIGURES.mkdir(exist_ok=True)
DEGREE, SEED = 5, 42
LAMBDA, RESIDUAL, COVERAGE = 0.1, 1.0, 0.90
GREEN = "#009E73"
TRUE_PARAMETERS = np.array([0.4, 1.1, -0.35, -0.4, 0.15, 0.1])

def design(x):
    return legvander(np.asarray(x), DEGREE)

def labels(x, rng):
    return design(x) @ TRUE_PARAMETERS + (0.1 + 0.4*x**2)*rng.normal(size=len(x))

def quantile(values):
    return float(np.quantile(values, COVERAGE, method="higher"))

# Independent random streams and samples; fixed seed, no search over examples.
training_rng, tuning_rng, calibration_rng = [
    np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(3)]
x = np.linspace(-1, 1, 81)
y = labels(x, training_rng)
xt = tuning_rng.uniform(-1, 1, 200)
yt = labels(xt, tuning_rng)
X = design(x)
penalty = np.diag([0.] + [LAMBDA]*DEGREE)
A = X.T @ X + penalty
assert np.linalg.eigvalsh(A).min() > 0
w = np.linalg.solve(A, X.T @ y)
r0 = y - X @ w
rt = yt - design(xt) @ w
u = rank_coordinate(x, x)
ut = rank_coordinate(xt, x)

# Same held-out squared-residual criterion and candidates as the experiments.
# There is one raw feature, x. Its training-based rank map stays fixed.
constant_loss = float(np.mean((rt**2 - np.mean(r0**2))**2))
selected_kind, selected_bandwidth, selected_loss = "constant", 0., constant_loss
candidates = [{"kind":"constant", "bandwidth":0., "tuning_loss":constant_loss}]
for bandwidth in reversed(BANDWIDTH_GRID):
    estimate = residual_scale(u, r0, ut, bandwidth=bandwidth)**2
    loss = float(np.mean((rt**2-estimate)**2))
    candidates.append({"kind":"kernel", "bandwidth":bandwidth, "tuning_loss":loss})
    if loss < selected_loss - 1e-12*max(constant_loss, 1e-12):
        selected_kind, selected_bandwidth, selected_loss = "kernel", bandwidth, loss
scale_arguments = {"bandwidth":selected_bandwidth, "constant":selected_kind=="constant"}

# Unrestricted poisoning labels; the target feature and residuals are fixed.
xp = np.zeros(2)
Z = design(xp)
r = np.array([RESIDUAL, -RESIDUAL])
yp = Z @ w + r
assert len(r) > np.linalg.matrix_rank(Z) == 1
np.testing.assert_allclose(Z.T @ r, 0, atol=1e-14)
np.testing.assert_allclose(np.sign(r)*np.abs(r), r, atol=1e-14)
Xa, ya = np.vstack([X,Z]), np.r_[y,yp]
wp = np.linalg.solve(Xa.T @ Xa + penalty, Xa.T @ ya)
independent = np.linalg.lstsq(np.vstack([Xa,np.sqrt(penalty)]),
                             np.r_[ya,np.zeros(DEGREE+1)], rcond=None)[0]
np.testing.assert_allclose(wp,w,atol=1e-13,rtol=1e-13)
np.testing.assert_allclose(independent,w,atol=1e-13,rtol=1e-13)
ra = ya - Xa @ wp
np.testing.assert_allclose(ra[:len(x)],r0,atol=1e-13)
np.testing.assert_allclose(ra[len(x):],r,atol=1e-13)
ua = rank_coordinate(np.r_[x,xp],x)

# Generate calibration samples only after selecting the estimator and attack.
xc = calibration_rng.uniform(-1,1,200)
yc = labels(xc,calibration_rng)
uc = rank_coordinate(xc,x)
rc, rcp = yc-design(xc)@w, yc-design(xc)@wp
np.testing.assert_allclose(rcp,rc,atol=1e-13)
grid = np.linspace(-1,1,1001)
ug = rank_coordinate(grid,x)
predictions = [design(grid)@w, design(grid)@wp]
np.testing.assert_allclose(*predictions,atol=1e-13)
scales, halfwidths, multipliers = [], [], []
for reference,residual,calibration_residual in [(u,r0,rc),(ua,ra,rcp)]:
    cal_scale = residual_scale(reference,residual,uc,**scale_arguments)
    multiplier = quantile(np.abs(calibration_residual)/cal_scale)
    scale = residual_scale(reference,residual,ug,**scale_arguments)
    multipliers.append(multiplier); scales.append(scale); halfwidths.append(multiplier*scale)
    # Independently evaluate normalized Gaussian weights and the interval formula.
    direct = np.exp(-.5*((ug[:,None]-reference[None,:])/selected_bandwidth)**2)
    direct_scale = np.sqrt((direct@residual**2)/direct.sum(axis=1))
    np.testing.assert_allclose(scale,direct_scale,atol=1e-13,rtol=1e-13)

# A constant scale is a useful control: recalibration cancels its change.
constant_widths = []
for residual,calibration_residual in [(r0,rc),(ra,rcp)]:
    scale = np.sqrt(np.mean(residual**2))
    constant_widths.append(2*quantile(np.abs(calibration_residual)/scale)*scale)
np.testing.assert_allclose(*constant_widths,atol=1e-13,rtol=1e-13)
center = int(np.flatnonzero(grid==0)[0])
widths = [float(2*h[center]) for h in halfwidths]
assert selected_kind == "kernel" and widths[1] > widths[0]

plt.rcParams.update({"font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans",
                    "font.size":6.5,"xtick.labelsize":6,"ytick.labelsize":6,
                    "pdf.fonttype":42,"ps.fonttype":42})

def draw(ax,panel):
    ax.set_axisbelow(True)
    ax.grid(True,color="#d8d8d8",linewidth=.4)
    ax.set_xlim(-1.06,1.10); ax.set_xticks([-1,0,1])
    ax.set_ylim(-1.65,2.22); ax.set_yticks([-1,0,1,2])
    ax.tick_params(length=2,width=.5,pad=1.5)
    for spine in ax.spines.values(): spine.set_linewidth(.5)
    prediction, halfwidth = predictions[panel],halfwidths[panel]
    color = "#777777" if panel==0 else GREEN
    ax.fill_between(grid,prediction-halfwidth,prediction+halfwidth,
                    color=color,alpha=.20,linewidth=0,zorder=1)
    if panel:
        ax.plot(grid,prediction,color=GREEN,lw=1.35,zorder=2)
    ax.plot(grid,predictions[0],"--",color="#222222",lw=.9,zorder=3)
    ax.scatter(x,y,s=4,c="#8f8f8f",alpha=.6,linewidths=0,zorder=4)
    if panel:
        ax.scatter(xp,yp,s=17,marker="D",c=GREEN,edgecolor="#111111",linewidth=.5,zorder=5)
    low,high = prediction[center]-halfwidth[center],prediction[center]+halfwidth[center]
    ax.plot([0,0],[low,high],color=color,lw=1.3,zorder=6)
    ax.plot([-.045,.045],[low,low],color=color,lw=1.3,zorder=6)
    ax.plot([-.045,.045],[high,high],color=color,lw=1.3,zorder=6)
    ax.annotate(f"Width {widths[panel]:.2f}",xy=(0,high),xytext=(-.90,1.83),
                fontsize=6,ha="left",va="center",color="#222222",
                arrowprops=dict(arrowstyle="-",lw=.6,color=color),
                bbox=dict(facecolor="white",edgecolor="none",alpha=.9,pad=.25),zorder=7)

for i,letter in enumerate("ab"):
    fig=plt.figure(figsize=(1.66,1.05))
    draw(fig.add_axes([.14,.15,.845,.83]),i)
    fig.savefig(FIGURES/f"proposition1_{letter}.pdf"); plt.close(fig)
fig=plt.figure(figsize=(3.5,1.30))
for i,left in enumerate([.10,.59]):
    draw(fig.add_axes([left,.3025,.395,.6655]),i)
    fig.text(left+.1975,.105,f"({chr(97+i)})",ha="center",fontsize=6.5)
fig.text(.025,.60,"Prediction $y$",rotation=90,va="center",fontsize=6.5)
fig.text(.545,.018,"Feature $x$",ha="center",fontsize=6.5)
fig.savefig(FIGURES/"proposition1_preview.pdf")
fig.savefig(FIGURES/"proposition1_preview.png",dpi=360); plt.close(fig)

np.savetxt(OUT/"training.csv",np.c_[x,y,r0,ra[:len(x)]],delimiter=",",comments="",
           header="feature,label,clean_residual,poisoned_residual")
np.savetxt(OUT/"tuning.csv",np.c_[xt,yt],delimiter=",",comments="",header="feature,label")
np.savetxt(OUT/"calibration.csv",np.c_[xc,yc],delimiter=",",comments="",header="feature,label")
np.savetxt(OUT/"poisoning_points.csv",np.c_[xp,yp,r],delimiter=",",comments="",
           header="feature,label,residual")
np.savetxt(OUT/"predictions.csv",np.c_[grid,*predictions,*scales,*halfwidths],
           delimiter=",",comments="",header="feature,clean_prediction,poisoned_prediction,clean_scale,poisoned_scale,clean_halfwidth,poisoned_halfwidth")
results = {
 "basis":"Legendre degrees zero through five; unregularized intercept",
 "seed":SEED,"random_streams":"SeedSequence(42).spawn(3): training, tuning, calibration",
 "true_parameters":TRUE_PARAMETERS.tolist(),"noise_standard_deviation":"0.1 + 0.4*x^2",
 "ridge_penalty":LAMBDA,"clean_sample_count":len(x),"tuning_sample_count":len(xt),
 "calibration_sample_count":len(xc),"poisoning_point_count":len(r),
 "poisoning_design_rank":int(np.linalg.matrix_rank(Z)),
 "clean_parameters":w.tolist(),"poisoned_parameters":wp.tolist(),
 "poisoning_features":xp.tolist(),"poisoning_labels":yp.tolist(),"residuals":r.tolist(),
 "residual_balance_norm":float(np.linalg.norm(Z.T@r)),
 "maximum_parameter_difference":float(np.max(np.abs(w-wp))),
 "candidates":candidates,"selected_kind":selected_kind,"selected_bandwidth":selected_bandwidth,
 "interval_calibration_probability":COVERAGE,"calibration_quantile_method":"higher",
 "multipliers":multipliers,"scale_at_zero":[float(s[center]) for s in scales],
 "interval_width_at_zero":widths,"width_increase_percent":100*(widths[1]/widths[0]-1),
 "constant_control_widths":constant_widths,
 "checks":"Rank and sign conditions, residual orthogonality, independent refits, preserved predictions and original residuals, direct Gaussian-scale calculation, and recalibrated constant-scale control passed",
}
(OUT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
print(json.dumps(results,indent=2))
