---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

(business_cycle_projection)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Measurement Errors and a Misspecified Business Cycle Model

```{contents} Contents
:depth: 2
```

In addition to what's in Anaconda, this lecture needs the following library:

```{code-cell} ipython3
:tags: [hide-output]

!pip install --upgrade quantecon
```

## Overview

{cite:t}`HansenSargent1988` built an equilibrium model of straight time and overtime in which one technology shock drives every variable.

They set its parameters at "informed 'guesses'" and described how they planned to estimate them:

> Later, we plan to pursue such adjustments ruthlessly by setting down a metric (e.g., one induced by a likelihood function) and estimating parameters by finding values that make the metric attain a minimum.

With a metric induced by a likelihood function, the minimizer in a large sample is an information projection.

This lecture computes such projections.

We take Hansen and Sargent's model with measurement errors as the process that generates the data, so we know the truth.

We compute with its population means and spectral densities, so no sampling error enters, and project it onto versions of the model that misspecify the cost of adjusting straight-time employment.

We find the following.

* A model with one shock and several accurately measured series puts probability one on exact linear relations among the series. The KL divergence of almost any other process from it is infinite.
* Measurement errors make the divergence finite. As their variances shrink, the divergence grows in inverse proportion to them, with a coefficient proportional to the average over frequencies of squared residuals from weighted least squares regressions of the true responses to the shock on the model's responses.
* A projection that omits adjustment costs attributes the misspecification to measurement errors. It multiplies the variance of the error in straight-time employment by almost eight and reduces the standard deviation of the technology shock by more than a third.
* The means of the series are silent about the adjustment cost. The spectral densities identify only its ratio to a preference parameter. Together they identify both.
* A vector autoregression fitted to data from the misspecified projection has overtime and straight-time employment responding to output in fixed proportions, unlike a vector autoregression fitted to data from the true model.
* When a statistical agency filters its data with the correct model before reporting them, the divergence between reports from different economies can be much larger than the divergence between the data that the agency collects.

The lecture proceeds as follows.

* {ref}`bcp_model` describes Hansen and Sargent's model and a linear-quadratic approximation to it.
* {ref}`bcp_errors` describes measurement errors and the divergence between two models with one shock.
* {ref}`bcp_omit` describes projections onto models with the wrong adjustment cost.
* {ref}`bcp_means` describes what means and spectral densities identify, and a comparison that {cite:t}`Hall1996` made.
* {ref}`bcp_var` describes projections onto vector autoregressions.
* {ref}`bcp_filtered` describes data that a statistical agency has filtered.

The lecture builds on {doc}`information_projections`, which defines an m-projection, and {doc}`approximation_errors`, which describes the KL divergence rate between Gaussian processes.

{doc}`capacity_overtime` describes the theory of overtime of {cite:t}`Lucas1970` that Hansen and Sargent put into their model, and {ref}`co_hansen_sargent` of that lecture describes the overtime premium in the model's steady state.

{doc}`measurement_models` describes two models of measurement of {cite:t}`Sargent1989` in an economy with one shock, and {doc}`ramsey_projection` projects a growth model onto a descriptive statistical model.

We use the following imports.

```{code-cell} ipython3
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from collections import namedtuple
from scipy.linalg import block_diag, solve_discrete_lyapunov
from scipy.optimize import minimize
from quantecon import LQ

np.set_printoptions(precision=4, suppress=True, linewidth=110)
```

(bcp_model)=
## Hansen and Sargent's model

### Planning problem

A household is endowed with one unit of time.

It can work zero hours, a straight-time shift of length $h_1$, or a straight-time shift followed by an overtime shift of length $h_2$.

Let $n_{1t}$ be the fraction of households that work the straight-time shift and $n_{2t} \leq n_{1t}$ the fraction that also work overtime.

With employment lotteries like those of {cite:t}`Rogerson1988` and {cite:t}`Hansen1985`, a planner maximizes

$$
E_0 \sum_{t=0}^\infty \beta^t \left[ \log c_t - a_1 (n_{1t} - n_{2t}) - a_2 n_{2t} \right] ,
\quad
a_1 = -A \log(1 - h_1) , \quad a_2 = -A \log(1 - h_1 - h_2) ,
$$ (bcp_preferences)

subject to

$$
\begin{aligned}
c_t + x_t &= y_t = z_t k_t^\theta \left\{ h_1 \left[ n_{1t} - \tfrac{d}{2} (n_{1t} - n_{1,t-1})^2 \right]^{1 - \theta} + h_2 n_{2t}^{1 - \theta} \right\} , \\
k_{t+1} &= (1 - \delta) k_t + x_t , \\
z_{t+1} &= 1 - \rho + \rho z_t + \sigma \varepsilon_{t+1} ,
\end{aligned}
$$ (bcp_technology)

and $n_{2t} \leq n_{1t} \leq 1$.

Here $c_t$ is consumption, $x_t$ is investment, $k_t$ is capital, $y_t$ is output, and $z_t$ is the state of technology.

The parameter $A > 0$ is the weight on the logarithm of leisure, $\beta$ is the discount factor, $\theta$ is the exponent on capital, $\delta$ is the depreciation rate, and $\rho$ and $\sigma$ govern the persistence and the volatility of technology.

The technology shocks $\varepsilon_{t+1}$ are i.i.d. with mean zero and variance one.

Hansen and Sargent assumed log-normal shocks; we assume normal shocks, because we use divergence rates between Gaussian processes.

The constraints on $n_{1t}$ and $n_{2t}$ do not bind near the steady states that we study.

The parameter $d \geq 0$ governs the cost of adjusting straight-time employment.

Overtime workers already work straight time, so the planner can adjust overtime without paying that cost.

When $d = 0$ the first-order conditions for $n_{1t}$ and $n_{2t}$ imply

$$
\frac{n_{2t}}{n_{1t}} = r \equiv \left( \frac{h_2 a_1}{h_1 (a_2 - a_1)} \right)^{1/\theta} ,
$$ (bcp_ratio)

a constant.

Hansen and Sargent set $d > 0$ because in U.S. data overtime employment fluctuates more than straight-time employment and responds sooner to an innovation in output.

They chose $d = 15$ "so that the model mimics certain features of the impulse response functions" of a vector autoregression.

At that value overtime responds sooner than straight time, but Hansen and Sargent reported that overtime employment still fluctuates less in the model than in the data.

The steady state does not depend on $d$, because the adjustment cost and its derivative are both zero when $n_{1t} = n_{1,t-1}$.

```{code-cell} ipython3
Economy = namedtuple("Economy", "h1 h2 θ d A ρ β δ σ")

hs = Economy(h1=0.46, h2=0.13, θ=0.36, d=15.0, A=2.0,
             ρ=0.95, β=0.99, δ=0.025, σ=0.0075)

names = ["k", "n1", "n2", "y", "c", "x"]


def leisure_costs(e):
    return -e.A * np.log(1 - e.h1), -e.A * np.log(1 - e.h1 - e.h2)


def steady_state(e):
    "Steady-state values of (k, n1, n2, y, c, x)."
    a1, a2 = leisure_costs(e)
    r = (e.h2 * a1 / (e.h1 * (a2 - a1)))**(1 / e.θ)
    yk = (1 / e.β - 1 + e.δ) / e.θ                      # y / k
    B = e.h1 + e.h2 * r**(1 - e.θ)
    n1 = (1 - e.θ) * e.h1 * yk / (a1 * (yk - e.δ) * B)
    k = n1 * (B / yk)**(1 / (1 - e.θ))
    return np.array([k, n1, r * n1, yk * k, (yk - e.δ) * k, e.δ * k])


for name, value in zip(names, steady_state(hs)):
    print(f"{name:>2} = {value:.4f}")
```

The values of $k$, $n_1$, and $n_2$ agree with those on page 297 of Hansen and Sargent's paper to within $0.0002$.

### Linear-quadratic approximation

Following {cite:t}`KydlandPrescott1982`, Hansen and Sargent replaced the planner's problem with a linear-quadratic problem.

They used the constraints to eliminate $c_t$ from the one-period return function, and they took a second-order Taylor expansion of the result around the steady state.

The state is $(z_t, k_t, n_{1,t-1})$, the controls are $(n_{1t}, n_{2t}, x_t)$, and the law of motion is linear.

We measure all variables as deviations from the steady state.

The linear terms of the expansion do not affect the decision rule, because their expected discounted sum is the same for every feasible plan when we expand around a steady state that satisfies the first-order conditions.

The solution of the linear-quadratic problem and linear approximations to $y_t$ and $c_t$ deliver a representation

$$
\begin{aligned}
s_{t+1} &= \Phi s_t + g \sigma \varepsilon_{t+1} , \qquad g = (1, 0, 0)^\top , \\
Y_t &= C s_t ,
\end{aligned}
$$ (bcp_state_space)

where $s_t$ is the vector of deviations of $(z_t, k_t, n_{1,t-1})$ from the steady state and $Y_t$ is the vector of deviations of $(k_t, n_{1t}, n_{2t}, y_t, c_t, x_t)$.

The code below computes the derivatives symbolically and solves the linear-quadratic problem with the `LQ` class of {doc}`lqcontrol`.

```{code-cell} ipython3
symbols = sp.symbols("z k m n1 n2 x h1 h2 θ d a1 a2", positive=True)
z_, k_, m_, n1_, n2_, x_, h1_, h2_, θ_, d_, a1_, a2_ = symbols

y_ = z_ * k_**θ_ * (h1_ * (n1_ - d_ / 2 * (n1_ - m_)**2)**(1 - θ_)
                    + h2_ * n2_**(1 - θ_))
return_ = sp.log(y_ - x_) - a1_ * (n1_ - n2_) - a2_ * n2_
args_ = (z_, k_, m_, n1_, n2_, x_)

hess_return = sp.lambdify(symbols, sp.hessian(return_, args_))
grad_output = sp.lambdify(symbols, [sp.diff(y_, v) for v in args_])

g = np.array([1.0, 0.0, 0.0])


def solve_model(e):
    "Matrices Φ and C of the state-space representation, and the decision rule."
    k, n1, n2, y, c, x = steady_state(e)
    point = (1.0, k, n1, n1, n2, x, e.h1, e.h2, e.θ, e.d, *leisure_costs(e))
    H = np.array(hess_return(*point), dtype=float)
    Dy = np.array(grad_output(*point), dtype=float)
    a = np.diag([e.ρ, 1 - e.δ, 0.0])
    b = np.array([[0.0, 0, 0], [0, 0, 1], [1, 0, 0]])
    lq = LQ(-H[3:, 3:], -H[:3, :3], a, b, N=-H[3:, :3], beta=e.β)
    _, F, _ = lq.stationary_values()
    U = -F                                         # (n1, n2, x) = U s
    y_row = Dy[:3] + Dy[3:] @ U
    C = np.vstack([[0, 1, 0], U[0], U[1], y_row, y_row - U[2], U[2]])
    return a - b @ F, C, U


Φ0, C0, U0 = solve_model(hs)
print("decision rule for (n1, n2, x) as a function of (z, k, lagged n1):")
print(U0)
print("eigenvalues of Φ:", np.sort(np.linalg.eigvals(Φ0).real)[::-1])
```

The coefficients agree to four decimal places with the matrix $-f$ on page 296 of Hansen and Sargent's paper, and the eigenvalues agree with the three that they reported besides the unit eigenvalue associated with the constant term.

The figure plots responses of both kinds of employment to a technology shock of one standard deviation, with adjustment costs and without them.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Responses of employment to a technology shock
    name: fig-bcp-irf
---
def impulse_responses(e, H):
    Φ, C, _ = solve_model(e)
    return np.array([C @ np.linalg.matrix_power(Φ, j) @ g * e.σ
                     for j in range(H)])


fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, d in zip(axes, (15.0, 0.0)):
    irf = impulse_responses(hs._replace(d=d), 40)
    ax.plot(irf[:, 1], lw=2, label="straight time $n_1$")
    ax.plot(irf[:, 2], lw=2, ls="--", label="overtime $n_2$")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel(f"quarters after the shock, $d = {d:.0f}$")
axes[0].set_ylabel("deviation from steady state")
axes[0].legend()
plt.tight_layout()
plt.show()
```

With $d = 15$, overtime employment jumps at once and straight-time employment rises for about five quarters.

With $d = 0$, both jump at once, and overtime employment is always $r = 0.28$ times straight-time employment.

### One shock and many series

Write $s_t = (I - \Phi L)^{-1} g \sigma \varepsilon_t$ and define the **response vector**

$$
a(\omega) = C \left( I - \Phi e^{-i\omega} \right)^{-1} g .
$$ (bcp_response)

Its elements $a_i(\omega)$ are unrelated to the constants $a_1$ and $a_2$ in {eq}`bcp_preferences`.

The spectral density matrix of $Y_t$ is $\sigma^2 a(\omega) a(\omega)^*$, where $*$ denotes the conjugate transpose.

It is a $6 \times 6$ matrix of rank one at every frequency.

Hansen and Sargent inferred that each variable is "an *exact* ($\bar R^2 = 1$) linear function of past, present and future values of any other variable" and called it "untenable."

The KL divergence rate {eq}`ae_kl_rate_vector` between the process that generates the data and the model contains the inverse and the log determinant of the model's spectral density matrix, and here that matrix is singular.

The model puts probability one on a set of linear relations, so if the data violate one of them, the divergence is infinite, no matter how small the violation.

An infinite divergence cannot rank parameter values, and any two of the six series already have a singular spectral density matrix, so Gaussian maximum likelihood can use only one series.

(bcp_errors)=
## Measurement errors

### Hansen and Sargent's specification

Hansen and Sargent assumed that an econometrician observes

$$
\bar Y_t = Y_t + v_t ,
\qquad
v_t = D v_{t-1} + \eta_t ,
$$ (bcp_measured)

where $\bar Y_t$ denotes measured data, $D$ is a diagonal matrix and $\eta_t$ is a vector white noise, orthogonal to $\varepsilon_s$ for all $s$, with a diagonal covariance matrix.

They set the first diagonal element of $D$, for capital, to $0.95$ and the others to zero.

They set the variances of the six measurement errors to $0.15$, $0.05$, $0.05$, $0.01$, $0.07$, and $0.07$ times the variances of the true $k, n_1, n_2, y, c, x$.

Output is the best measured series.

Let $\varsigma_i^2$ and $D_i$ be the variance and the autoregressive coefficient of measurement error $i$.

The spectral density matrix of $v_t$ is the diagonal matrix $V(\omega)$ with elements $\varsigma_i^2 (1 - D_i^2) / |1 - D_i e^{-i\omega}|^2$, and the spectral density matrix of $\bar Y_t$ is

$$
\sigma^2 a(\omega) a(\omega)^* + V(\omega) ,
$$ (bcp_index)

which is nonsingular.

As Hansen and Sargent noted, {eq}`bcp_index` describes a one-index model like those of {cite:t}`SargentSims1977`; the economic model restricts the effects of the index on all six series.

In the code, `v` is a vector of the variances $\varsigma_i^2$.

```{code-cell} ipython3
n_grid = 256
ω = np.pi * (np.arange(n_grid) + 0.5) / n_grid     # integrands are even in ω
lag = np.exp(-1j * ω)

error_shares = np.array([0.15, 0.05, 0.05, 0.01, 0.07, 0.07])
D_hs = np.array([0.95, 0, 0, 0, 0, 0])


def response(e):
    "The vector a(ω) at each frequency, an n_grid × 6 array."
    Φ, C, _ = solve_model(e)
    rhs = np.broadcast_to(g[:, None], (n_grid, 3, 1))
    return np.linalg.solve(np.eye(3) - lag[:, None, None] * Φ,
                           rhs)[:, :, 0] @ C.T


def error_spectrum(v, D=D_hs):
    "Diagonal of V(ω) for measurement errors with variances v."
    return v * (1 - D**2) / np.abs(1 - D * lag[:, None])**2


def index_spectrum(a, σ2, V):
    "Spectral density of a one-index model."
    G = σ2 * a[:, :, None] * a[:, None, :].conj()
    i = np.arange(a.shape[1])
    G[:, i, i] += V
    return G


def kl_rate(F, G):
    "Divergence rate of the process with spectral density F from G."
    M = np.linalg.solve(G, F)
    trace = np.trace(M, axis1=1, axis2=2).real
    return 0.5 * np.mean(trace - F.shape[1] - np.linalg.slogdet(M)[1])


def true_variances(e):
    Φ, C, _ = solve_model(e)
    return np.diag(C @ solve_discrete_lyapunov(
        Φ, e.σ**2 * np.outer(g, g)) @ C.T)


v0 = error_shares * true_variances(hs)             # error variances
a0 = response(hs)
F0 = index_spectrum(a0, hs.σ**2, error_spectrum(v0))  # the data
```

```{note}
Hansen and Sargent reported standard deviations of the one-step-ahead prediction errors of the six measured series, among them $0.0051$ for output.
Our calculations do not reproduce those numbers at $\sigma = 0.0075$.
Without any measurement error, the one-step-ahead prediction error of output has standard deviation $0.0076$ at that value of $\sigma$, and measurement errors can only raise it.
With $\sigma = 0.005$, and with measurement error variances set by applying the shares above to the squares of median standard deviations across simulations of 150 quarters that start at the steady state, we come within ten percent of all six numbers.
We use $\sigma = 0.0075$ and population variances.
```

### Divergence between models with one shock

We write $\operatorname{KL}(F \| G)$ for the divergence rate that {doc}`approximation_errors` writes $D(F \| G)$, because $D$ here denotes the matrix in {eq}`bcp_measured`.

Let the data have spectral density matrix $F = \sigma_0^2 a a^* + \lambda V$, and let a model have spectral density matrix $G = \sigma_1^2 b b^* + \lambda V$.

Here $a$ and $b$ are the response vectors of the true and the approximating economic models, the scalar $\lambda > 0$ scales the variances of all the measurement errors, and $V$ is the same in the data and the model.

Assume that $\sigma_0^2$ and $\sigma_1^2$ are positive, that $a$ and $b$ are continuous, and that $b(\omega) \neq 0$ at almost every $\omega$.

Define the inner product $\langle b, a \rangle = b^* V^{-1} a$ and the norm $\|a\|^2 = \langle a, a \rangle$, both of which depend on $\omega$.

The Sherman–Morrison formula gives

$$
G^{-1} = \frac{1}{\lambda} \left[ V^{-1} - \frac{\sigma_1^2 V^{-1} b b^* V^{-1}}{\lambda + \sigma_1^2 \|b\|^2} \right] ,
$$

and the matrix determinant lemma gives

$$
\frac{\det F}{\det G} = \frac{\lambda + \sigma_0^2 \|a\|^2}{\lambda + \sigma_1^2 \|b\|^2} .
$$

The ratio of determinants has a finite limit as $\lambda \to 0$.

The trace of $G^{-1} F$ is

$$
\operatorname{tr}(G^{-1} F) = 6 - \frac{\sigma_1^2 \|b\|^2}{\lambda + \sigma_1^2 \|b\|^2}
+ \frac{\sigma_0^2}{\lambda} \left[ \|a\|^2 - \frac{\sigma_1^2 |\langle b, a \rangle|^2}{\lambda + \sigma_1^2 \|b\|^2} \right] .
$$

Multiplying the divergence rate by $\lambda$ and letting $\lambda \to 0$ leaves

$$
\lim_{\lambda \to 0} \lambda \operatorname{KL}(F \| G)
= \frac{\sigma_0^2}{4\pi} \int_{-\pi}^{\pi} \left[ \|a(\omega)\|^2 - \frac{|\langle b(\omega), a(\omega) \rangle|^2}{\|b(\omega)\|^2} \right] d\omega .
$$ (bcp_limit)

The term in brackets is the squared distance from $a(\omega)$ to the line spanned by $b(\omega)$:

$$
\min_{\kappa \in \mathbb{C}} \; \sum_{i=1}^6 \frac{|a_i(\omega) - \kappa\, b_i(\omega)|^2}{V_i(\omega)} .
$$ (bcp_gls)

*With small measurement errors, the KL divergence rate between two models with one shock is approximately $\sigma_0^2 / (2\lambda)$ times the average over frequencies of the sum of squared residuals from a weighted least squares regression of the true responses on the model's responses. The weights are reciprocals of the spectral densities of the measurement errors.*

The limit {eq}`bcp_limit` has three implications.

* The divergence is of order $1/\lambda$ unless $a(\omega)$ is proportional to $b(\omega)$ at almost every frequency. It becomes infinite as measurement errors vanish.
* The variance $\sigma_1^2$ of the model's shock drops out: no choice of $\sigma_1^2$ changes the limit.
* Given the responses $a$ and $b$, a reduction in $V_i$ cannot reduce {eq}`bcp_gls`. More accurate measurement of any series therefore never lowers the limit.

We compare {eq}`bcp_limit` with exact divergence rates for two misspecified adjustment costs.

```{code-cell} ipython3
def gls_residuals(a, b, V):
    "Weighted squared residuals at each frequency, by series."
    κ = np.sum(b.conj() * a / V, axis=1) / np.sum(np.abs(b)**2 / V, axis=1)
    return np.abs(a - κ[:, None] * b)**2 / V


V0 = error_spectrum(v0)
for d in (0.0, 10.0):
    b = response(hs._replace(d=d))
    limit = 0.5 * hs.σ**2 * np.mean(gls_residuals(a0, b, V0).sum(axis=1))
    print(f"d = {d:.0f}:  limit = {limit:.4f}")
    for λ in (1, 0.1, 0.01, 0.001):
        kl = kl_rate(index_spectrum(a0, hs.σ**2, λ * V0),
                     index_spectrum(b, hs.σ**2, λ * V0))
        print(f"   λ = {λ:<6} divergence = {kl:10.4f},  λ × divergence = {λ * kl:.4f}")
```

At Hansen and Sargent's measurement error variances, $\lambda = 1$, the limit is within three percent of the exact divergence for $d = 0$ and within one percent for $d = 10$.

The next calculation decomposes the limit for $d = 0$ by series.

```{code-cell} ipython3
residuals = gls_residuals(a0, response(hs._replace(d=0.0)), V0)
by_series = 0.5 * hs.σ**2 * residuals.mean(axis=0)
for name, share in zip(names, by_series / by_series.sum()):
    print(f"{name:>2}: {share:.3f}")
```

The two employment series account for most of the divergence.

Without adjustment costs, the model makes $n_{2t}$ proportional to $n_{1t}$, and no common filter $\kappa(\omega)$ applied to the technology shock can make two proportional responses match two that are not.

The figure plots the integrand of {eq}`bcp_limit` for three values of $d$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Divergence by frequency as measurement errors become small
    name: fig-bcp-frequency
---
fig, ax = plt.subplots(figsize=(8, 4.5))
for d, ls in ((0.0, "-"), (5.0, "--"), (30.0, ":")):
    resid = gls_residuals(a0, response(hs._replace(d=d)), V0).sum(axis=1)
    ax.plot(ω, 0.5 * hs.σ**2 * resid, ls=ls, lw=2, label=f"$d = {d:.0f}$")
ax.set_xlim(0, np.pi)
ax.set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi],
              ["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
ax.set_xlabel(r"frequency $\omega$")
ax.set_ylabel("contribution to divergence rate")
ax.legend()
plt.tight_layout()
plt.show()
```

The divergence comes mostly from frequencies below $\pi/4$, which correspond to cycles longer than eight quarters.

The responses of all six series to the persistent technology shock are largest there, so errors in the responses are also large relative to the measurement errors.

(bcp_omit)=
## Misspecified adjustment costs

### Projections

Now let the econometrician estimate the variance of the technology shock and the variances of the six measurement errors.

For each $d$, we compute the m-projection of the data onto the family of models with adjustment cost $d$:

$$
\min_{\sigma^2, \, \varsigma_1^2, \ldots, \varsigma_6^2} \; \operatorname{KL}\left( F_0 \,\|\, \sigma^2 b_d b_d^* + V \right) ,
$$ (bcp_projection)

where $F_0$ is the spectral density matrix of the data, $V$ depends on the variances $\varsigma_i^2$, $b_d$ is the response vector at adjustment cost $d$, and the other economic parameters and $D$ are set at their true values.

By the results of {cite:t}`HansenSargent1993` that {doc}`approximation_errors` describes, the minimizers are the probability limits of Gaussian maximum likelihood estimators computed by an econometrician who fixes $d$ at the wrong value.

```{code-cell} ipython3
def project(d, F=F0, free_D=False):
    "Project F onto models with adjustment cost d; return divergence, σ, v, D."
    b = response(hs._replace(d=d))

    def unpack(p):
        D = np.tanh(p[7:]) if free_D else D_hs
        return hs.σ**2 * np.exp(p[0]), v0 * np.exp(p[1:7]), D

    def objective(p):
        σ2, v, D = unpack(p)
        return kl_rate(F, index_spectrum(b, σ2, error_spectrum(v, D)))

    p0 = np.zeros(7)
    if free_D:
        p0 = np.concatenate([p0, np.arctanh([0.95] + [0.3] * 5)])
    res = minimize(objective, p0, method="BFGS", options={"gtol": 1e-7})
    σ2, v, D = unpack(res.x)
    return abs(res.fun), np.sqrt(σ2), v, D


d_grid = np.array([0.0, 2, 5, 10, 15, 20, 30, 60])
fixed = [abs(kl_rate(F0, index_spectrum(response(hs._replace(d=d)), hs.σ**2, V0)))
         for d in d_grid]
projections = [project(d) for d in d_grid]

print("                          ratios of error variances to true values")
print("  d   fixed  projected    σ      " + "     ".join(names))
for d, kl_fixed, (kl_proj, σ, v, _) in zip(d_grid, fixed, projections):
    print(f"{d:3.0f} {kl_fixed:7.3f} {kl_proj:8.3f}   {σ:.5f} "
          + " ".join(f"{ratio:6.2f}" for ratio in v / v0))
```

The column "fixed" holds all the variances at their true values; the column "projected" reports the minimum in {eq}`bcp_projection`.

When $d = 0$, adjusting the variances reduces the divergence from $4.03$ to $1.48$ per quarter.

The projection does so by multiplying the variance of the error in straight-time employment by $7.7$ and the variance of the error in overtime employment by $3.6$, and by reducing the standard deviation of the technology shock from $0.0075$ to $0.0047$.

An econometrician who omitted adjustment costs would wrongly conclude that employment is badly measured and that technology shocks are small.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Projections onto models with adjustment cost $d$
    name: fig-bcp-profile
---
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(d_grid, fixed, "o-", lw=2, label="variances fixed at true values")
axes[0].plot(d_grid, [p[0] for p in projections], "s--", lw=2,
             label="variances chosen by the projection")
axes[0].set_ylabel("divergence per quarter")
ratios = np.array([p[2] / v0 for p in projections])
for i, marker in ((1, "o-"), (2, "s--"), (3, "^:")):
    axes[1].plot(d_grid, ratios[:, i], marker, lw=2,
                 label=["", "$n_1$", "$n_2$", "$y$"][i])
axes[1].set_ylabel("error variance / true error variance")
for ax in axes:
    ax.axvline(hs.d, color="k", lw=0.5)
    ax.set_xlabel("adjustment cost $d$")
    ax.legend()
plt.tight_layout()
plt.show()
```

The vertical lines mark the true value $d = 15$.

The projection raises the error variances in both employment series when $d$ is too large as well as when it is too small.

### Serially correlated errors

An econometrician who doubts that measurement errors are serially uncorrelated can also estimate the diagonal elements of $D$.

```{code-cell} ipython3
serial = {d: project(d, free_D=True) for d in (0.0, 5.0, 60.0)}
for d, (kl, σ, v, D) in serial.items():
    print(f"d = {d:2.0f}: divergence = {kl:.3f}, σ = {σ:.5f}")
    print("        variance ratios", v / v0)
    print("        D              ", D)
```

The larger family lies closer to the data.

For $d = 0$ the divergence falls from $1.48$ to $0.97$, because serially correlated errors can imitate the slow adjustment of straight-time employment that the model omits.

The projection gives the error in $n_1$ an autoregressive coefficient of $0.79$, when the true coefficient is zero.

A large and serially correlated measurement error in one series can be a symptom of misspecification.

The estimates at $d = 0$ do not by themselves distinguish misspecification from true measurement error; the sections that follow describe comparisons that do.

(bcp_means)=
## Means and spectral densities

{cite:t}`Hall1996` added government purchases to Hansen and Sargent's model and replaced their adjustment cost with a timing restriction: firms choose $n_{1t}$ before they observe the shocks of quarter $t$.

He estimated the model by maximum likelihood with U.S. data.

He approximated the log likelihood in the frequency domain by the sum of a constant, log determinants of the model's spectral density matrices, traces that involve the periodogram, and the term

$$
- \frac{T}{2} \left[ m_T - \mu(\vartheta) \right]^\top G(\vartheta, 0)^{-1} \left[ m_T - \mu(\vartheta) \right] ,
$$ (bcp_hall)

where $m_T$ is the vector of sample means, $\vartheta$ is a vector of all the model's parameters, $\mu(\vartheta)$ is the vector of means that the model implies, and $G(\vartheta, 0)$ is the model's spectral density matrix at frequency zero.

Hall pointed out that {eq}`bcp_hall` is $-T/2$ times a criterion for the generalized method of moments, with sample means as the moments and $G(\vartheta, 0)^{-1}$ as the weighting matrix.

It is the sample counterpart of the means term in the divergence rate {eq}`ae_kl_rate_vector`.

We can therefore consider three projections: one that uses the whole divergence rate, one that uses only the means term, and one that uses only spectral densities.

We compute the first and the third and characterize the second analytically.

The third describes an econometrician who removes the means from the data before estimating, as do econometricians who remove trends.

### What each part identifies

The means say nothing about $d$, because the steady state does not depend on it.

Spectral densities by themselves cannot identify $d$ either.

Let $\zeta$ be a positive number.

First, multiply $A$ and $d$ by $\zeta$.

Production is homogeneous of degree one in capital and employment, utility from consumption is logarithmic, and $\zeta d$ times the square of a change in employment scales by $1/\zeta$ when employment does.

Starting from initial conditions scaled in the same way, the optimal quantities are therefore $1/\zeta$ times the original ones after every history of $z_t$, provided that $n_{1t} \leq 1$ does not bind.

Second, multiply $\sigma$ by $\zeta$.

In the linear approximation, all deviations from means are then multiplied by $\zeta$, which offsets the first step.

Economies with parameters $(A, d, \sigma)$ and $(\zeta A, \zeta d, \zeta \sigma)$ consequently have the same spectral density matrices, and their means differ by the factor $1 / \zeta$.

```{code-cell} ipython3
for ζ in (2 / 3, 2.0):
    e = hs._replace(A=ζ * hs.A, d=ζ * hs.d, σ=ζ * hs.σ)
    kl = kl_rate(F0, index_spectrum(response(e), e.σ**2, V0))
    print(f"ζ = {ζ:.3f}: A = {e.A:.3f}, d = {e.d:.0f}, σ = {e.σ:.4f}, "
          f"divergence = {abs(kl):.1e}, "
          f"ratio of means = {(steady_state(e) / steady_state(hs))[0]:.2f}, "
          f"n1 = {steady_state(e)[1]:.2f}")
```

An econometrician who fits demeaned data and sets $d = 10$ can match their spectral densities perfectly with $A = 4/3$ and $\sigma = 0.005$.

The constraint $n_{1t} \leq 1$ limits how small $\zeta$ can be: the steady state has $n_1 < 1$ only if $\zeta > 0.62$.

Spectral densities identify the ratio $d / A$; the means identify $A$; the two together identify $d$.

### Projections with and without means

Suppose again that the econometrician sets $d = 0$, which no choice of $A$ can undo.

We let the projection choose $\theta$, $\delta$, $\rho$, $\sigma$, and the variances of the measurement errors.

When the criterion includes the means, we also let it choose $A$; when it does not, $A$ and $\sigma$ are not separately identified at $d = 0$, and we set $A = 2$.

```{code-cell} ipython3
μ0 = steady_state(hs)


def zero_frequency(e, v):
    "Spectral density matrix at frequency zero."
    Φ, C, _ = solve_model(e)
    a = C @ np.linalg.solve(np.eye(3) - Φ, g)
    return (e.σ**2 * np.outer(a, a)
            + np.diag(v * (1 - D_hs**2) / (1 - D_hs)**2))


def means_term(e, v):
    gap = μ0 - steady_state(e)
    return 0.5 * gap @ np.linalg.solve(zero_frequency(e, v), gap)


def economy_from(p, d):
    "Economy and error variances from log deviations p; p[3] is logit ρ."
    e = hs._replace(d=d, A=hs.A * np.exp(p[0]), θ=hs.θ * np.exp(p[1]),
                    δ=hs.δ * np.exp(p[2]), ρ=1 / (1 + np.exp(-p[3])),
                    σ=hs.σ * np.exp(p[4]))
    return e, v0 * np.exp(p[5:])


def project_economy(d, use_means):
    def objective(p):
        e, v = economy_from(p, d)
        value = kl_rate(F0, index_spectrum(response(e), e.σ**2,
                                           error_spectrum(v)))
        return value + means_term(e, v) if use_means else value

    p0 = np.zeros(11)
    p0[3] = np.log(hs.ρ / (1 - hs.ρ))
    p0[6:8] = 1.0          # start with large errors in n1 and n2
    A_bound = 0.5 if use_means else 0.0
    bounds = ([(-A_bound, A_bound), (-0.5, 0.5), (-0.5, 0.5), (0, 6)]
              + [(-3, 3)] + [(-4, 4)] * 6)
    res = minimize(objective, p0, method="L-BFGS-B", bounds=bounds,
                   options={"ftol": 1e-12, "maxiter": 3000, "maxfun": 100_000})
    return res.fun, *economy_from(res.x, d)


for use_means in (True, False):
    kl, e, v = project_economy(0.0, use_means)
    print("with means" if use_means else "without means")
    print(f"   divergence = {kl:.3f}, A = {e.A:.4f}, θ = {e.θ:.4f}, "
          f"δ = {e.δ:.5f}, ρ = {e.ρ:.4f}, σ = {e.σ:.5f}")
    print("   variance ratios", v / v0)
```

With the means in the criterion, the projection leaves $A$, $\theta$, and $\delta$ within $0.2$ percent of their true values, and it again raises the variances of the errors in employment.

Without the means, the projection raises $\theta$ from $0.36$ to $0.39$ and reduces $\delta$ from $0.025$ to $0.021$.

A projection onto the means term alone, with the matrix $G(\vartheta, 0)$ in {eq}`bcp_hall` held fixed as Hall held it, would recover $A$, $\theta$, and $\delta$ exactly, because the misspecified model implies the same means as the true model at the same values of those parameters.

The projection that ignores means chooses $\theta$ and $\delta$ from second moments alone, so the error in $d$ distorts both.

### Precision

Hall compared the two kinds of information by comparing standard errors.

For a model in which effort takes the place of overtime, he estimated the model's parameters by maximum likelihood and then estimated six of them again from the means alone.

When he used the means alone, he fixed the weighting matrix and the other parameters at their maximum likelihood estimates.

He reported in his text that, for the five parameters for which he computed them, asymptotic standard errors from the means alone were between $1$ and about $2.3$ times those from maximum likelihood, and he concluded that little efficiency is lost by ignoring higher moments.

```{note}
The standard errors that Hall's Table 3 prints for two of the parameters imply larger ratios than his text reports, $15.3$ for labor's share and $2.7$ for the discount factor.
The ratios in the text agree better with the Hausman statistics in the same table, so we suspect misprints in the table.
```

We do a similar calculation in Hansen and Sargent's model for $A$, $\theta$, and $\delta$.

The Fisher information matrix per quarter is the sum of a part from spectral densities and a part from means, with $(i, j)$ elements

$$
\frac{1}{4\pi} \int_{-\pi}^{\pi} \operatorname{tr}\left[ G^{-1} \frac{\partial G}{\partial \vartheta_i} G^{-1} \frac{\partial G}{\partial \vartheta_j} \right] d\omega
\quad \text{and} \quad
\frac{\partial \mu}{\partial \vartheta_i}^\top G(0)^{-1} \frac{\partial \mu}{\partial \vartheta_j} .
$$ (bcp_information)

Here $G$ is the model's spectral density matrix, $G(0)$ is its value at frequency zero, and all terms are evaluated at the true parameters.

We take $T = 154$ quarters, the length of Hansen and Sargent's sample, and treat $h_1$, $h_2$, $\beta$, $d$, and the matrix $D$ as known.

When we use spectral densities we estimate $\rho$, $\sigma$, and the error variances along with $A$, $\theta$, and $\delta$; the means do not depend on those additional parameters.

The function `exact_means_covariance` computes the exact covariance matrix of the sample means, which $G(0)/T$ approximates.

```{code-cell} ipython3
def information(step=1e-5):
    "Information matrices at the true model, and derivatives of the means."
    p0 = np.zeros(11)
    p0[3] = np.log(hs.ρ / (1 - hs.ρ))

    def objects(p):
        e, v = economy_from(p, hs.d)
        return (index_spectrum(response(e), e.σ**2, error_spectrum(v)),
                steady_state(e))

    GinvdG, dμ = [], []
    for i in range(len(p0)):
        up, down = p0.copy(), p0.copy()
        up[i] += step
        down[i] -= step
        (G1, μ1), (G2, μ2) = objects(up), objects(down)
        GinvdG.append(np.linalg.solve(F0, (G1 - G2) / (2 * step)))
        dμ.append((μ1 - μ2) / (2 * step))
    I_spectral = np.array([[0.5 * np.mean(np.einsum("tij,tji->t", M, N).real)
                            for N in GinvdG] for M in GinvdG])
    dμ = np.array(dμ)
    I_means = dμ @ np.linalg.solve(zero_frequency(hs, v0), dμ.T)
    return I_spectral, I_means, dμ[:3]


def measured_system(e, v):
    "State-space matrices with the capital error added to the state."
    Φ, C, _ = solve_model(e)
    a = block_diag(Φ, [[D_hs[0]]])
    Q = np.diag([e.σ**2, 0, 0, v[0] * (1 - D_hs[0]**2)])
    c = np.hstack([C, np.eye(6)[:, :1]])
    R = np.diag(np.concatenate([[0.0], v[1:]]))
    return a, Q, c, R


def exact_means_covariance(e, v, T):
    a, Q, c, R = measured_system(e, v)
    P = solve_discrete_lyapunov(a, Q)
    total = T * P
    for j in range(1, T):
        P = a @ P                                   # autocovariance at lag j
        total = total + (T - j) * (P + P.T)
    return (c @ total @ c.T + T * R) / T**2


T_hs = 154
I_spectral, I_means, dμ = information()
cov_exact = exact_means_covariance(hs, v0, T_hs)


def percent_se(I):
    "Standard errors of A, θ, δ, in percent, from an information matrix."
    return 100 * np.sqrt(np.diag(np.linalg.inv(I)))[:3]


print("standard errors, in percent, of A, θ, δ")
print("asymptotic, means only:             ", percent_se(T_hs * I_means[:3, :3]))
print("asymptotic, spectral densities only:", percent_se(T_hs * I_spectral))
print("asymptotic, both:                   ",
      percent_se(T_hs * (I_spectral + I_means)))
print("means only, exact covariance matrix of the means")
print("   efficient weights:               ",
      percent_se(dμ @ np.linalg.solve(cov_exact, dμ.T)))
H = np.linalg.solve(I_means[:3, :3],
                    np.linalg.solve(zero_frequency(hs, v0), dμ.T).T)
print("   weights G(0)⁻¹:                  ",
      100 * np.sqrt(np.diag(H @ cov_exact @ H.T)))
print("\nstandard errors, in percent, of the sample means of", ", ".join(names))
print("asymptotic:", 100 * np.sqrt(np.diag(zero_frequency(hs, v0)) / T_hs) / μ0)
print("exact:     ", 100 * np.sqrt(np.diag(cov_exact)) / μ0)
```

According to the asymptotic formulas, the means alone estimate the three parameters almost as precisely as the means and spectral densities together, and spectral densities alone do much worse.

The technology shock is persistent, so the sample means of capital, output, consumption, and investment are imprecise when taken separately; their standard errors are between about two and three percent.

The one shock moves the sample means of all six series along a single direction, apart from terms of order $1/T$.

Five linear combinations of the sample means therefore respond to the shock only through those terms.

In a long enough sample, mainly measurement errors affect these combinations, so they are precise and make the means informative.

The terms of order $1/T$ matter in a sample of 154 quarters.

For example, the sample mean of $x_t - \delta k_t$ is $(k_{T+1} - k_1) / T$, which depends on the technology shocks.

With the exact covariance matrix of the sample means and efficient weights, the standard error of $\delta$ is about four times its asymptotic value, and that of $\theta$ is about one and a half times its asymptotic value.

With Hall's weights $G(0)^{-1}$, the standard error of $\delta$ is almost seven times its asymptotic value.

All of them remain below the asymptotic standard errors from spectral densities alone.

{doc}`specification_tests` describes how {cite:t}`Hausman1978` tests a model by comparing estimates that should agree if the model is correct.

Hall applied that test to estimates from means alone and from the full likelihood, parameter by parameter, and did not reject the model at the five percent level for any of five parameters.

He noted that his two estimates of the depreciation rate differ in the fourth decimal place although it is estimated very tightly, and he inferred that either the law of motion for capital or his model of the measurement error in capital is misspecified.

When $d = 0$, estimates of $\theta$ from means alone and from spectral densities alone converge to $0.36$ and $0.39$.

The difference is about eight times the standard error from spectral densities alone that we computed above, at the true model, for a sample of 154 quarters, so such a comparison would be likely to detect the omission of adjustment costs.

(bcp_var)=
## Vector autoregressions

### Projection onto autoregressions

Hansen and Sargent summarized U.S. data with a vector autoregression and compared its impulse responses with those of their model.

They wrote that estimated vector autoregressions converge to the vector autoregression that the model with measurement errors implies.

A vector autoregression with a finite number of lags $p$ converges to the m-projection of that process onto the family of Gaussian autoregressions of order $p$.

Let $\Gamma_j = E \bar Y_{t+j} \bar Y_t^\top$, with $\bar Y_t$ measured as a deviation from its mean.

As {ref}`ae_ar_section` of {doc}`approximation_errors` shows for a scalar process, the projection solves the population least squares normal equations, and

$$
\operatorname{KL}(F \| G_p) = \tfrac{1}{2} \left( \log \det \Sigma_p - \log \det \Sigma_\infty \right) ,
$$ (bcp_var_rate)

where $\Sigma_p$ is the covariance matrix of the residuals of the projection on $p$ lags and $\Sigma_\infty$ is the covariance matrix of the innovations to $\bar Y_t$, which we compute with the Kalman filter that {doc}`kalman` describes.

```{code-cell} ipython3
def kalman(a, Q, c, R, n_iter=2_000):
    "Steady-state gain for E[s_t | Y^t] and innovation covariance matrix."
    P = solve_discrete_lyapunov(a, Q)
    for _ in range(n_iter):
        Σ = c @ P @ c.T + R
        K = np.linalg.solve(Σ, c @ P).T
        P = a @ (P - K @ Σ @ K.T) @ a.T + Q
    return K, Σ


def var_projection(e, v, p, D=D_hs):
    "Coefficients (stacked) and residual covariance of the VAR(p) projection."
    Φ, C, _ = solve_model(e)
    P = solve_discrete_lyapunov(Φ, e.σ**2 * np.outer(g, g))
    Γ = [C @ np.linalg.matrix_power(Φ, j) @ P @ C.T + np.diag(v * D**j)
         for j in range(p + 1)]
    S = np.block([[Γ[j - i] if j >= i else Γ[i - j].T for j in range(p)]
                  for i in range(p)])
    cross = np.hstack(Γ[1:])
    B = np.linalg.solve(S, cross.T).T
    return B, Γ[0] - B @ cross.T


_, Σ_inf = kalman(*measured_system(hs, v0))
logdet = lambda M: np.linalg.slogdet(M)[1]
for p in (1, 2, 4, 8, 16):
    _, Σ_p = var_projection(hs, v0, p)
    print(f"p = {p:2d}: divergence = {0.5 * (logdet(Σ_p) - logdet(Σ_inf)):.4f}")
```

The process has no finite-order autoregressive representation.

With measurement errors, an optimal forecast extracts the state from a long history.

Hansen and Sargent used eight lags; truncating the history at eight lags costs $0.04$ per quarter.

### Responses to output innovations

We follow {cite:t}`Sims1980` and Hansen and Sargent and orthogonalize innovations with output first.

The next function computes the responses.

We apply it to the projection of the true process onto autoregressions of order eight.

We also compute the autoregression of order eight implied by the model that solves {eq}`bcp_projection` at $d = 0$.

```{code-cell} ipython3
def var_responses(e, v, p=8, H=20, order=(3, 1, 2, 0, 4, 5), D=D_hs):
    "Responses[h, i, j] of series i to orthogonalized innovation j in order."
    B, Σ = var_projection(e, v, p, D)
    order = list(order)
    impact = np.zeros((6, 6))
    impact[order] = np.linalg.cholesky(Σ[np.ix_(order, order)])
    Ψ = [np.eye(6)]
    for h in range(1, H):
        Ψ.append(sum(B[:, 6 * i:6 * i + 6] @ Ψ[h - 1 - i]
                     for i in range(min(h, p))))
    return np.array(Ψ) @ impact


_, σ_proj, v_proj, _ = projections[0]            # projection with d = 0
resp_true = var_responses(hs, v0)
resp_proj = var_responses(hs._replace(d=0.0, σ=σ_proj), v_proj)
_, σ_ser, v_ser, D_ser = serial[0.0]             # serially correlated errors
resp_ser = var_responses(hs._replace(d=0.0, σ=σ_ser), v_ser, D=D_ser)
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Responses of measured employment to an innovation in measured output
    name: fig-bcp-var
---
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, resp, label in ((axes[0], resp_true, "data, $d = 15$"),
                        (axes[1], resp_proj, "projection with $d = 0$")):
    ax.plot(resp[:, 1, 0], lw=2, label="straight time $n_1$")
    ax.plot(resp[:, 2, 0], lw=2, ls="--", label="overtime $n_2$")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(0, 20, 4))
    ax.set_xlabel(f"quarters after the innovation, {label}")
axes[0].set_ylabel("response to one standard deviation")
axes[0].legend()
plt.tight_layout()
plt.show()

print("ratio of the n2 response to the n1 response, quarters 0 to 7")
print("data:      ", resp_true[:8, 2, 0] / resp_true[:8, 1, 0])
print("projection:", resp_proj[:8, 2, 0] / resp_proj[:8, 1, 0])
print("projection, serially correlated errors:")
print("           ", resp_ser[:8, 2, 0] / resp_ser[:8, 1, 0])
```

In the data, overtime responds more than twice as much as straight time on impact and less than half as much after five quarters.

In the projection, the ratio of the two responses is $r = 0.28$ at every horizon.

When $d = 0$, $n_{2t} = r n_{1t}$, and the measurement errors in employment are white and orthogonal to output, so the ratio of the two responses is $r$ whatever the variances of the measurement errors are.

No choice of those variances lets the model with $d = 0$ reproduce the ratios in the data.

Serially correlated errors do not help much: at the projection that also chooses $D$, the ratio stays between about $0.29$ and $0.30$ in quarters 0 to 7.

Impulse responses of a vector autoregression therefore expose a misspecification that the estimated variances of measurement errors absorb.

Hansen and Sargent chose $d = 15$ by comparing responses to an innovation in output in a vector autoregression for U.S. data with their model's responses to a technology shock in the absence of measurement errors.

We compare vector autoregressions with vector autoregressions.

### An apparent accelerator

Hansen and Sargent inspected the responses of the measured series to innovations that they did not orthogonalize.

They observed that the best-measured series, output, "displays the strongest feedback to other series," and that the measured data "would spuriously appear to conform to an investment accelerator."

They wrote that the stronger feedback "is a consequence of the assumed values of the measurement error."

We check this in another way: we decompose the variance of errors in forecasting output and investment 20 quarters ahead, first with output ordered first and then with investment ordered first.

```{code-cell} ipython3
orders = {"output first": (3, 1, 2, 0, 4, 5),
          "investment first": (5, 3, 1, 2, 0, 4)}
for label, order in orders.items():
    variance = np.sum(var_responses(hs, v0, order=order)**2, axis=0)
    shares = variance / variance.sum(axis=1, keepdims=True)
    print(f"{label}:")
    print(f"   share of investment due to output innovations: "
          f"{shares[5, order.index(3)]:.2f}")
    print(f"   share of output due to investment innovations: "
          f"{shares[3, order.index(5)]:.2f}")
```

With output first, innovations in output account for $83$ percent of the variance of errors in forecasting investment, and innovations in investment, ordered last, account for about $1$ percent of the variance of errors in forecasting output.

The innovations in the two series are correlated, and whichever series is placed first gets credit for what they share.

With investment first, its innovations account for $61$ percent of the variance of errors in forecasting output.

Output, when placed first, accounts for more of investment ($83$ percent) than investment, when placed first, accounts for of output ($61$ percent).

In the model, output does not cause investment; one technology shock drives both.

Output innovations predict investment better than investment innovations predict output because output has the smallest measurement error relative to its variance and so reveals most about the state of technology.

{doc}`measurement_models` describes this mechanism in a permanent income economy, and an exercise there computes a measure of Granger causality, due to {cite:t}`Geweke1982`, that does not depend on an ordering.

(bcp_filtered)=
## Filtered data

{cite:t}`Sargent1989` described a second model of measurement.

A statistical agency collects the error-ridden $\bar Y_t$, knows the economic model and the measurement error process, and reports

$$
\hat Y_t = E\left[ Y_t \mid \bar Y_t, \bar Y_{t-1}, \ldots \right] = C \hat s_t ,
\qquad
\hat s_t = E\left[ s_t \mid \bar Y_t, \bar Y_{t-1}, \ldots \right] .
$$ (bcp_reports)

The reports are more accurate than the data that the agency collects.

They are also singular.

The six elements of $\hat Y_t$ are linear functions of the three elements of $\hat s_t$, so they satisfy three exact linear relations.

One of them is the national income identity $\hat y_t = \hat c_t + \hat x_t$, which the collected data violate.

A second comes from the first-order condition for overtime, which involves no adjustment cost; it relates $\hat y_t / y - \hat c_t / c$, where $y$ and $c$ are steady-state values, to $\hat n_{1t}$ and $\hat n_{2t}$ with coefficients that do not depend on $d$.

The coefficients of the third depend on the planner's decision rules and hence on $d$.

An econometrician who knows that the agency reports {eq}`bcp_reports` and who knows the other parameters can find $d$ exactly from a few observations.

Sargent added "typos" to the reports for the sake of generality; here they make the spectral density matrix of the reports nonsingular.

We add white noise typos with variances $\lambda \varsigma_i^2$ and compute the divergence between reports when $d = 15$ and when $d = 10$, in two cases.

* In the first, the agency's filter is the one that is appropriate for the economy that it observes, so that the filter depends on $d$ too.
* In the second, the agency uses the filter that is appropriate for $d = 15$, whatever the economy.

```{code-cell} ipython3
def report_filter(e, v):
    "Transfer function from the collected data to the reports."
    a, Q, c, R = measured_system(e, v)
    K, _ = kalman(a, Q, c, R)
    M = (np.eye(4) - K @ c) @ a
    C_s = np.hstack([c[:, :3], np.zeros((6, 1))])      # drop the error in k
    rhs = np.broadcast_to(K.astype(complex), (n_grid, 4, 6))
    return C_s @ np.linalg.solve(np.eye(4) - lag[:, None, None] * M, rhs)


def report_spectrum(H, F, λ):
    G = H @ F @ H.conj().transpose(0, 2, 1)
    i = np.arange(6)
    G[:, i, i] += λ * v0
    return G


alt = hs._replace(d=10.0)
F_alt = index_spectrum(response(alt), alt.σ**2, V0)
H0, H_alt = report_filter(hs, v0), report_filter(alt, v0)

print(f"collected data: {kl_rate(F0, F_alt):.4f}")
for λ in (1, 0.1, 0.01, 0.001):
    R0 = report_spectrum(H0, F0, λ)
    own = kl_rate(R0, report_spectrum(H_alt, F_alt, λ))
    same = kl_rate(R0, report_spectrum(H0, F_alt, λ))
    print(f"λ = {λ:<6} filter depends on d: {own:8.4f},   same filter: {same:.4f}")
```

When the same filter is applied to data from both economies, the reports are a garbling of the collected data.

By the data processing inequality that {ref}`ae_garbling_section` of {doc}`approximation_errors` describes, filtering cannot increase the divergence; at $\lambda = 1$ it reduces it from $0.104$ to $0.001$.

When the filter depends on $d$, the reports contain the agency's knowledge of $d$, and the inequality does not apply.

The divergence grows without bound as the typos vanish.

## Concluding remarks

Hansen and Sargent's model has nine economic parameters, and we misspecified one of them.

The projection responds by raising the variances of the measurement errors in employment and lowering the standard deviation of the technology shock.

Without the means, it also moves $\theta$ and $\delta$.

An econometrician who interpreted the large estimated measurement errors as facts about data collection would overlook adjustment costs.

Weighted least squares regressions at each frequency show which series the model cannot fit, and the employment series account for most of the divergence.

When $d = 0$, spectral densities and means imply different values of $\theta$ and $\delta$.

When $d = 0$ and measurement errors in employment are serially uncorrelated, no choice of their variances can reproduce the relative responses of overtime and straight time in the data.

{doc}`approximation_errors` describes projections that delete frequency bands in which an econometrician distrusts a model, and {doc}`specification_tests` describes tests that compare projections.

{doc}`gallant_tauchen` describes estimators that match a model's projection onto an auxiliary model, such as the vector autoregressions of this lecture, to the corresponding projection of the data.

## Exercises

```{exercise-start}
:label: bcp_ex1
```

Suppose that an econometrician observes only $n_{1t}$ and $n_{2t}$, both with white noise measurement errors with variances $\lambda \varsigma_{n_1}^2$ and $\lambda \varsigma_{n_2}^2$, and that the econometrician's model has $d = 0$.

1. Use {eq}`bcp_ratio` and {eq}`bcp_limit` to show that

   $$
   \lim_{\lambda \to 0} \lambda \operatorname{KL}(F \| G) = \frac{\sigma_0^2}{4\pi} \int_{-\pi}^{\pi} \frac{|a_{n_2}(\omega) - r a_{n_1}(\omega)|^2}{\varsigma_{n_2}^2 + r^2 \varsigma_{n_1}^2} \, d\omega ,
   $$

   where $a_{n_1}$ and $a_{n_2}$ are the true responses of $n_1$ and $n_2$.

2. Explain why the integral is proportional to the variance of $n_{2t} - r n_{1t}$ in the true economy.

3. Verify the formula numerically at the parameter values of the lecture.

```{exercise-end}
```

```{solution-start} bcp_ex1
:class: dropdown
```

*Part 1.* By {eq}`bcp_ratio` the model's response vector is $b(\omega) = b_1(\omega) (1, r)^\top$, so the line that it spans is the line spanned by $(1, r)^\top$ at every frequency.

With $V = \operatorname{diag}(\varsigma_{n_1}^2, \varsigma_{n_2}^2)$, we have $\|(1, r)\|^2 = 1/\varsigma_{n_1}^2 + r^2/\varsigma_{n_2}^2$ and $\langle (1, r), a \rangle = a_{n_1}/\varsigma_{n_1}^2 + r a_{n_2} / \varsigma_{n_2}^2$.

The squared distance from $a$ to the line is

$$
\frac{|a_{n_1}|^2}{\varsigma_{n_1}^2} + \frac{|a_{n_2}|^2}{\varsigma_{n_2}^2} - \frac{|a_{n_1} / \varsigma_{n_1}^2 + r a_{n_2} / \varsigma_{n_2}^2|^2}{1/\varsigma_{n_1}^2 + r^2/\varsigma_{n_2}^2}
= \frac{|a_{n_2} - r a_{n_1}|^2}{\varsigma_{n_2}^2 + r^2 \varsigma_{n_1}^2} ,
$$

where the equality follows from putting the left side over the common denominator $\varsigma_{n_1}^2 \varsigma_{n_2}^2 (1/\varsigma_{n_1}^2 + r^2/\varsigma_{n_2}^2) = \varsigma_{n_2}^2 + r^2 \varsigma_{n_1}^2$.

*Part 2.* The spectral density of $n_{2t} - r n_{1t}$ is $\sigma_0^2 |a_{n_2} - r a_{n_1}|^2$, and $\frac{1}{2\pi}$ times its integral is the variance.

So the limit is one half the variance of $n_{2t} - r n_{1t}$ divided by $\varsigma_{n_2}^2 + r^2 \varsigma_{n_1}^2$, the variance of its measurement error when $\lambda = 1$.

The model implies that $n_{2t} - r n_{1t}$ is measurement error and nothing else; the divergence compares its variance in the data with the variance of that error.

*Part 3.*

```{code-cell} ipython3
pair = [1, 2]
r = μ0[2] / μ0[1]
a_pair = a0[:, pair]
b_pair = response(hs._replace(d=0.0))[:, pair]
V_pair = V0[:, pair]

Φ, C, _ = solve_model(hs)
S = C @ solve_discrete_lyapunov(Φ, hs.σ**2 * np.outer(g, g)) @ C.T
w = np.array([-r, 1.0])
formula = 0.5 * (w @ S[np.ix_(pair, pair)] @ w) / (v0[2] + r**2 * v0[1])
print(f"formula: {formula:.4f}")
for λ in (1, 0.1, 0.01, 0.001):
    kl = kl_rate(index_spectrum(a_pair, hs.σ**2, λ * V_pair),
                 index_spectrum(b_pair, hs.σ**2, λ * V_pair))
    print(f"λ = {λ:<6} λ × divergence = {λ * kl:.4f}")
```

```{solution-end}
```

```{exercise-start}
:label: bcp_ex2
```

{doc}`capacity_overtime` describes regressions in which {cite:t}`Lucas1970` estimated elasticities of output with respect to man-hours near one.

Hansen and Sargent reported that in annual U.S. data such regressions yield "constant or slightly increasing returns to manhours and slightly negative returns to capital."

Let man-hours be $h_t = h_1 n_{1t} + h_2 n_{2t}$.

1. Compute the population coefficients in a least squares regression of $\log y_t$ on $\log h_t$ and $\log k_t$, and in a regression of $\log y_t$ on $\log h_t$ alone, for $d \in \{0, 15, 60\}$. Use first-order approximations to the logarithms. Do the calculations with and without measurement errors, and compute measured man-hours from measured $n_{1t}$ and $n_{2t}$.

2. In what sense is each regression an information projection?

3. The elasticity of output with respect to man-hours along the technology {eq}`bcp_technology`, with $z_t$ fixed and both kinds of employment changed in proportion, is $1 - \theta = 0.64$. Why are the coefficients so much larger?

```{exercise-end}
```

```{solution-start} bcp_ex2
:class: dropdown
```

*Part 1.* To a first-order approximation, $\log y_t$, $\log h_t$, and $\log k_t$ are linear functions of $\bar Y_t$, so the regression coefficients follow from the covariance matrix of $\bar Y_t$.

```{code-cell} ipython3
def hours_regressions(e, v):
    Φ, C, _ = solve_model(e)
    S = (C @ solve_discrete_lyapunov(Φ, e.σ**2 * np.outer(g, g)) @ C.T
         + np.diag(v))
    μ = steady_state(e)
    hours = np.array([0, e.h1, e.h2, 0, 0, 0])
    J = np.array([np.eye(6)[3] / μ[3], hours / (hours @ μ),
                  np.eye(6)[0] / μ[0]])            # log y, log h, log k
    M = J @ S @ J.T
    return np.linalg.solve(M[1:, 1:], M[0, 1:]), M[0, 1] / M[1, 1]


for d in (0.0, 15.0, 60.0):
    for label, v in (("no errors", 0 * v0), ("errors   ", v0)):
        both, alone = hours_regressions(hs._replace(d=d), v)
        print(f"d = {d:2.0f}, {label}: on h and k: {both[0]:.2f}, "
              f"{both[1]:.2f};  on h alone: {alone:.2f}")
```

*Part 2.* A least squares regression is the m-projection of the joint distribution onto the family of Gaussian models in which $\log y_t$ is a linear function of the regressors plus a disturbance that is independent of them and serially uncorrelated; the family leaves the distribution of the regressors unrestricted.

The coefficients minimize the KL divergence of the true conditional distribution from a model in that family; they are not parameters of the technology.

*Part 3.* The regressions omit $z_t$, and the planner chooses more man-hours when $z_t$ is high.

Man-hours therefore stand in for the technology shock.

Adjustment costs raise the coefficients further, because man-hours then vary less for a given variation in $z_t$.

The estimates exceed one, and they say nothing about returns to man-hours.

The coefficients on $\log k_t$ are about $0.6$ to $0.7$, so the model does not explain the slightly negative coefficients that Hansen and Sargent reported for U.S. data.

The mechanism differs from that of {doc}`capacity_overtime`, in which coefficients near one come from variation in the hours during which capital is used, with no technology shock.

```{solution-end}
```

```{exercise-start}
:label: bcp_ex3
```

This exercise compares the divergences of the lecture with log likelihoods for one sample.

1. Simulate $T = 154$ quarters of measured data from the lecture's economy with $d = 15$ and normally distributed shocks. Take the means as known.

2. For each $d \in \{0, 5, 10, 15, 20, 30\}$, maximize the exact Gaussian log likelihood, computed with the Kalman filter, with respect to $\sigma$ and the variances of the six measurement errors.

3. Compare twice the difference between the largest of these log likelihoods and each of the others with $2T$ times the projected divergence from the lecture.

```{exercise-end}
```

```{solution-start} bcp_ex3
:class: dropdown
```

```{code-cell} ipython3
def simulate(e, v, T, rng, burn=500):
    a, Q, c, R = measured_system(e, v)
    s, Y = np.zeros(4), np.empty((T + burn, 6))
    for t in range(T + burn):
        s = a @ s + np.sqrt(np.diag(Q)) * rng.standard_normal(4)
        Y[t] = c @ s + np.sqrt(np.diag(R)) * rng.standard_normal(6)
    return Y[burn:]


def log_likelihood(e, v, Y):
    "Gaussian log likelihood, omitting the constant that involves 2π."
    a, Q, c, R = measured_system(e, v)
    P, s, value = solve_discrete_lyapunov(a, Q), np.zeros(4), 0.0
    for y in Y:
        Σ = c @ P @ c.T + R
        u = y - c @ s
        K = np.linalg.solve(Σ, c @ P).T
        value -= 0.5 * (np.linalg.slogdet(Σ)[1] + u @ np.linalg.solve(Σ, u))
        s = a @ (s + K @ u)
        P = a @ (P - K @ Σ @ K.T) @ a.T + Q
    return value


Y_sim = simulate(hs, v0, T_hs, np.random.default_rng(1988))

ds, best = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0), []
for d in ds:
    def objective(p):
        e = hs._replace(d=d, σ=hs.σ * np.exp(p[0]))
        return -log_likelihood(e, v0 * np.exp(p[1:]), Y_sim) / T_hs
    res = minimize(objective, np.zeros(7), method="L-BFGS-B")
    best.append((-T_hs * res.fun, np.exp(res.x[2])))

top = max(L for L, _ in best)
print("  d   2 × log likelihood gap   2T × divergence   n1 variance ratio")
for d, (L, ratio) in zip(ds, best):
    kl = projections[list(d_grid).index(d)][0]
    print(f"{d:3.0f} {2 * (top - L):18.1f} {2 * T_hs * kl:20.1f} {ratio:16.2f}")
```

Apart from sampling error, the second column of the table should match the third.

For samples of 154 quarters, with the variances held at their projected values, twice the log likelihood ratio of the true model to the misspecified model has a standard deviation of about $13$ at $d = 10$ and about $61$ at $d = 0$.

At $d = 10$ the gap is $43$; the five percent critical value of a $\chi^2_1$ random variable is $3.84$.

At $d = 0$ the estimated variance of the error in $n_1$ is about nine times its true value, as the projection leads us to expect.

```{solution-end}
```
