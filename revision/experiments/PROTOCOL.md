# Additional experiments for the revision

These choices were written before inspecting the new results on 5 December
2026. Existing datasets, preprocessing and splits are reused. The original
experiment code and reported outputs remain unchanged.

## One-point and multi-point attacks

Compare budgets of at most one and five poisoning points on all six datasets,
12 splits, and the five existing requested target RMS changes. Poisoning
features must equal clean training feature vectors; labels must lie in the
clean training-label range. Only training data and validation tuning features
enter attack design. Test samples are used after selection.

The one-point search is the original finite search. For five points, retain
the one-point solution as a fallback, evaluate repeated-feature candidates,
and optimize labels on a fixed set of small training-feature groups. Each
group starts from a feasible update along a candidate one-point direction:
repeated anchor points produce that update and the other points are labelled
by the resulting predictor. SLSQP minimizes squared non-target validation
change subject to the requested target RMS change, nonnegative mean target
change and the same label bounds. Groups use one, two or four copies of an
anchor plus deterministic random training rows, and five identical rows.
Only feasible solutions are retained. The algorithm is a finite feature search
with local label optimization; it does not certify the best constrained attack.

Retain every request and failure. Independently refit all selected attacks
using augmented least squares; check label constraints, validation target
change and the test bound. Compare paired changes and the distance from the
bound. Report descriptive medians and interquartile ranges. At most five
points includes the one-point fallback; report the number actually used.

## Trusted-data interval control and attack sensitivity

Use the existing 72 splits, poisoning features and two residual limits. Compare
the existing training-residual scale with a scale estimated from the unchanged
trusted tuning residuals, keeping the feature, bandwidth, rank map, calibration
subset and clean abstention threshold fixed within each estimator. This uses
the same trusted-data budget. It is a control for data reuse, without a claim
of optimal tuning or protection against arbitrary poisoning.

Also compare the original balanced-residual direction with a deterministic
random direction in the same null space, normalized to the same maximum
absolute residual. This isolates the choice of direction; total residual
energy need not be equal. Refit independently and check parameter preservation.
Retain clean and poisoned coverage, widths and abstention for each estimator.

## Unknown noise variance

Check the conjugate normal--inverse-gamma update against a full posterior refit
and against the quadratic expansion of the scale parameter. Use 300 random
designs, plus zero residual, rank-deficient and large-residual cases. A small
synthetic comparison uses the existing 100-sample affine setup, 200 seeds,
and ten poisoning points at five evenly spaced target features. Paired
residuals are 0, +/-0.35 or +/-1.05. These labels preserve the posterior mean.
The prior is Lambda_0=0.1 I, a_0=2, b_0=0.35^2. Report actual Student-t
prediction intervals, epistemic variance and estimated noise variance.

No new result is treated as formally verified by the earlier Lean/Z3 files.

## Sensitivity to poisoning rate and target location

The following protocol was fixed on 7 December 2026 before running this
comparison. Retain the six datasets and 12 existing splits per dataset. Cross
nominal final-set poisoning rates 1%, 2.5%, 5% and 10% with target centers at
the upper empirical 0.25, 0.50 and 0.75 quantiles of the clean training-rank
coordinate and both existing residual limits. This gives 1,728 requests.

Use k = round(rate * n_train / (1 - rate)), without the original d+3 minimum.
Report k and the realized final-set rate. Select complete poisoning feature
vectors using the original evenly spaced order statistics of trusted tuning
features. At each rate these features are identical across target locations
and residual limits. If their augmented design has no residual null space,
retain the request with that status. This is a failure of the selected
features to support nonzero balanced residuals, not a proof that every attack
at that budget is impossible. Retain zero residual-limit and empty target-test
sets as separate statuses if they occur.

Translate the original cosine residual-energy envelope to the selected
center, use the same deterministic leading-eigenspace rule, and normalize to
0.98 times the chosen residual limit. Targets satisfy |u-center| <= 0.45,
retaining the original width. These three intervals overlap and have equal
width on the training-rank coordinate; ties and split variation can give
different sample counts. Preserve tied feature values as groups and report
target and non-target test counts. The 5% central setting must reproduce the
original attack wherever its actual point count matches.

Within each split, keep the clean model, selected scale feature and bandwidth,
rank reference, tuning/calibration split and clean abstention threshold fixed.
Refit ridge on each injected dataset and recompute the training-residual scale
and interval multiplier using the unchanged calibration set. Attack design
uses only clean training and trusted tuning data. Calibration and test samples
enter only after the poisoning points have been selected.

Save every request, poisoning labels/features and the data needed to check
the evaluated intervals. Report signed percentage changes in median target
interval width, target coverage and abstention-rate changes, clean and attacked
test MSE, and parameter/prediction differences. Also retain non-target effects
and the counts of individual abstention decisions that change. Summaries give
counts and descriptive medians, interquartile ranges and observed ranges by
rate, target location and residual limit, with separate dataset summaries.
Repeated splits and overlapping target groups are not independent replicates.

Verification uses an independent augmented least-squares fit, direct Gaussian
kernel calculations, and explicit empirical quantile and abstention rules.
Check residual balance, the unchanged regularization penalty, copied feature
vectors, residual limits, partition separation and every reported metric.
Compare the central 5% rows with the existing saved results. No result or
setting will be omitted because its effect is small, negative or absent.

Before running, add a separate zero-residual control at every rate: use the
same copied feature vectors and labels equal to the clean predictions. This
gives 288 distinct injections evaluated on all three target regions, or 864
control rows. These labels preserve parameters even when the selected design
has no nonzero balanced residual. They can still affect the residual-scale
estimator by changing its reference features and kernel denominator. The
control has no residual-limit setting and is never pooled with the nonzero
requests or counted twice across their two limits. Comparisons retain both
residual energy and maximum magnitude; changing the rate or center need not
produce monotone interval effects. Record coincident target masks caused by
tied feature values and use common feasible splits for paired comparisons.
