# Statistical methods

## Effects

Every analysis reports the adjusted absolute effect

$$
\Delta = \overline{Y}_T - \overline{Y}_C
$$

and relative effect

$$
L = \frac{\Delta}{\overline{Y}_C}.
$$

For covariate adjustment, the numerator is the adjusted average treatment
effect and the denominator is the control mean before covariate adjustment.
If winsorization precedes it, both quantities use the winsorized outcome
definition.

Relative inference is reported as unavailable when the control mean is not
positive or the lower confidence bound for the bootstrapped control mean
reaches zero. Rare zero-denominator replicates outside the central interval
are counted and reported without automatically suppressing a stable relative
interval. The absolute effect remains available.

## Bootstrap

Treatment and control units are sampled independently with replacement while
their observed group sizes remain fixed. Pre- and post-experiment values for a
unit are always sampled together.

Pooled winsorization cutoffs are fitted once from the observed experiment and
kept fixed. All CUPED or regression-adjustment coefficients are estimated
again in every bootstrap sample. The current intervals are two-sided
percentile bootstrap intervals and are conditional on fitted winsorization
cutoffs.

The number of resamples must place at least one expected draw in each
confidence-interval tail. With `alpha=0.05`, this requires at least 40
bootstrap resamples. Substantially more resamples are recommended for final
analysis.

## Winsorization

`Winsorization(lower=..., upper=...)` defines fractions to cap at the lower
and upper tails. One set of cutoff values is estimated from the pooled
treatment and control outcomes, then applied to both groups. This avoids
defining a different outcome transformation for each arm.

`Winsorization(0.01)` is shorthand for symmetric one-percent tails;
`Winsorization(lower=0.0, upper=0.01)` caps only the upper one percent.

Winsorization changes the estimand: the result is the treatment effect on the
winsorized outcome. The fitted cutoff values are included in the analysis
result. Bootstrap inference is conditional on these values rather than
including uncertainty from estimating the cutoff quantiles.

## CUPED

Let $X$ be the vector of pre-experiment covariates and $Y$ the post-experiment
outcome. Kinkajou uses the common coefficient vector that minimizes the
variance of the adjusted difference in means:

$$
\left(
  S_{X,T}/n_T + S_{X,C}/n_C
\right)\theta^*
=
\left(
  c_{XY,T}/n_T + c_{XY,C}/n_C
\right),
$$

where $S_X$ is the sample covariance matrix, $c_{XY}$ is the vector
of sample covariances with the outcome. Kinkajou solves this system after
internal column scaling and uses the minimum-norm scaled solution when it is
rank deficient. For a single covariate this reduces to

$$
\theta^* =
\frac{
  \operatorname{Cov}_T(X,Y)/n_T +
  \operatorname{Cov}_C(X,Y)/n_C
}{
  \operatorname{Var}_T(X)/n_T +
  \operatorname{Var}_C(X)/n_C
}.
$$

The adjusted absolute effect is

$$
\Delta_{\text{CUPED}} =
(\overline{Y}_T-\overline{Y}_C)
-
{\theta^*}^{\!\mathsf T}(\overline{X}_T-\overline{X}_C).
$$

### CUPED and regression adjustment

CUPED subtracts a multiple of the realized pre-experiment imbalance, which is
zero in expectation under random assignment. This preserves the treatment
estimand while reducing variance.

For mean outcomes, CUPED gives the same point estimate as common-slope ANCOVA
when both use the same coefficient. The variance-optimal, within-arm version
used here is asymptotically equivalent to fully interacted ANCOVA2. The two
ANCOVA variants are asymptotically equivalent under equal allocation but can
differ with unequal allocation or in finite samples.

This does not apply to pooled outcome-only residualization that omits treatment;
correct Frisch--Waugh--Lovell residualization adjusts both outcome and treatment
assignment.

Kinkajou also has a private, development-stage ANCOVA2 comparison path. It
centers covariates at their pooled means and fits separate control and
treatment slopes, which is equivalent to a fully treatment-interacted
regression. Its treatment contrast is exactly reproduced by FWL when both the
outcome and treatment assignment are residualized against the complete set of
nuisance regressors. It uses the same outcome transformations, relative-effect
definition, bootstrap draws, and power machinery as CUPED.

The private regression path is a sensitivity comparison, not a reason to
choose whichever method produces a more favorable result. CUPED remains the
stable public adjustment API while the regression interface is evaluated.

The reported relative effect follows Nubank's formulation:

$$
L_{\text{CUPED}} =
\frac{\Delta_{\text{CUPED}}}{\overline{Y}_C}.
$$

The within-arm weighted coefficients are more robust than naive pooled
coefficients when group sizes or pre/post covariances differ. They are
estimated again in every bootstrap sample. The implementation scales each
covariate internally, so changing measurement units does not change the
adjusted result. Constant and collinear directions use a stable minimum-norm
solution.

References:

- Deng, Xu, Kohavi, and Walker (2013), [Improving the Sensitivity of Online
  Controlled Experiments by Utilizing Pre-Experiment
  Data](https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf).
- Deng, Hagar, Stevens, Xifara, Yuan, and Gandhi (2023), [From Augmentation to
  Decomposition: A New Look at CUPED in
  2023](https://arxiv.org/abs/2312.02935).
- Lin (2013), *Agnostic Notes on Regression Adjustments to Experimental Data:
  Reexamining Freedman's Critique*, DOI
  [10.1214/12-AOAS583](https://doi.org/10.1214/12-AOAS583).
- Nubank Experimentation Platform Data Science team (2025), [3 Lessons from
  Implementing CUPED at
  Nubank](https://building.nubank.com/3-lessons-from-implementing-controlled-experiment-using-pre-experiment-data-cuped-at-nubank/).

## Power planning

With `baseline="centered"`, the observed arm difference is removed before the
requested target effect is applied. The target is therefore the total
simulated effect rather than an addition to the pilot difference. When
adjustments such as winsorization change the effect, the raw treatment
injection is calibrated so the empirical adjusted baseline has the requested
effect.

`centering="additive"` shifts each arm to a common pooled mean.
`centering="multiplicative"` scales each arm to that mean, preserving exact
zeros and nonnegativity when both original means are positive.

With `baseline="observed"`, the source arm difference is retained and the
target effect is explicitly incremental. For a relative effect, the increment
compounds with the observed relative effect.

Power uses rejection by the selected two-sided procedure, including rejection
in either direction. Results include the calibrated raw injection, the total
effect on the analyzed estimand, and the Monte Carlo standard error of the
estimated power. Relative power planning requires positive treatment and
control baseline means.

## Independence and clustering

Each input row must represent the unit independently randomized between
treatment and control. If assignment is clustered, rows must first be
aggregated to the randomization cluster. Cluster-weighted estimands and
cluster-level resampling are not yet implemented.
