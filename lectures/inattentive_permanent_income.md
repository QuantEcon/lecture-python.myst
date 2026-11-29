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

(inattentive_permanent_income)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# An Inattentive Permanent Income Consumer

```{contents} Contents
:depth: 2
```

## Overview

{doc}`lq_permanent_income` gives a consumer an endowment with a permanent and a purely transitory component and two information structures.

In the first, he sees the two components separately, consumes his permanent income, and saves the whole of every transitory shock.

In the second, which {cite:t}`Muth1960` posed, he sees only the sum, runs a Kalman filter on it, and treats the fraction $K$ of each surprise as permanent.

The modeler hands him $K$.

{doc}`rational_inattention` lets a decision maker buy the precision of his own signal at a price $\theta$ per nat of Shannon's mutual information.

This lecture puts that consumer in Muth's model.

He sees his income, as his own budget requires, and then decides how much to pay to learn how much of it will last.

Three results emerge.

The first concerns **what** he buys.

The matrix $Q$ that {doc}`rational_inattention` uses to price a unit of conditional variance satisfies

$$
Q = F' (H + \beta \tilde B' P \tilde B) F ,
$$

where $F$ is the feedback matrix of the consumer's own decision rule.

$Q$ therefore has rank at most the number of controls, and the consumer pays only to learn the arguments of his own decision rule.

The permanent income consumer has one control, so he buys a single number, and that number is his human wealth.

He buys it however many components his endowment has, and he weights a component with persistence $\rho$ by $\beta \rho / (1 - \beta \rho)$, which is zero for a purely transitory component.

The second concerns **how much** he buys.

A closed-form price $\theta^*$ divides the consumers who pay something from the consumers who pay nothing, and a consumer who pays nothing is exactly Muth's consumer.

The third concerns what his inattention does to his consumption.

His consumption responds to a permanent shock sluggishly and to a transitory shock far too strongly, and the variance of his consumption growth exceeds the variance that a fully informed consumer bears.

The lecture proceeds as follows.

The consumer as a linear regulator maps the model of {doc}`lq_permanent_income` into the matrices that {doc}`lqcontrol` and {doc}`perm_income_cons` use.

What imprecision costs him derives $Q$ and reports the three closed forms that the permanent income model delivers for it.

What he already knows argues that his budget hands him his income for free and reduces his remaining uncertainty to one dimension.

What he buys identifies the single combination of the endowment components that his signal reports.

How much he buys solves the dynamic problem and locates the price $\theta^*$ at which he stops buying.

Consumption and debt traces his impulse responses and his consumption growth.

What the plan costs verifies the loss decomposition of {doc}`rational_inattention` against an exact calculation.

Why a Hall consumer pays anything asks where his willingness to pay comes from and compares it with the mechanism that {cite:t}`Turmuhambetova2005` found in her continuous-time model.

### Related lectures

{doc}`lq_permanent_income` supplies the model, the two information structures, and the impulse responses that the consumer here distorts.

{doc}`rational_inattention` supplies the price of information, the loss decomposition, the water-filling rule, and the Euler equation for precision.

{doc}`perm_income_cons` supplies the mapping into an optimal linear regulator, including the penalty on debt that stands in for a transversality condition.

{doc}`kalman` supplies the filtering recursions.

{doc}`lq_robust_smoothing` and {doc}`robust_permanent_income` give the same consumer a different concern: he distrusts his model of the endowment rather than economizing on what he measures about it.

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
```

## The consumer as a linear regulator

The consumer minimizes

```{math}
:label: ipi_criterion

\mathbb{E}_0 \sum_{t=0}^{\infty} \beta^t (c_t - \gamma)^2
```

subject to the budget constraint

```{math}
:label: ipi_budget

c_t + b_t = \beta b_{t+1} + y_t ,
```

where $\gamma$ is a bliss level of consumption, $\beta = R^{-1}$, and $b_t$ is one-period debt falling due at $t$.

{doc}`lq_permanent_income` writes the return with a factor $\tfrac12$ that {eq}`ipi_criterion` drops, which rescales the price of information below and changes nothing else.

The endowment has the two components of {doc}`lq_permanent_income`,

```{math}
:label: ipi_endowment

z_{t+1} = \check{A} z_t + \check{C} w_{t+1} ,
\qquad
y_t = \check{G} z_t ,
```

with

$$
\check{A} = \begin{pmatrix} 1 & 0 \\ 0 & 0 \end{pmatrix},
\qquad
\check{C} = \begin{pmatrix} \sigma_1 & 0 \\ 0 & \sigma_2 \end{pmatrix},
\qquad
\check{G} = \begin{pmatrix} 1 & 1 \end{pmatrix} ,
$$

so $z_{1t}$ is a permanent component and $z_{2t}$ a purely transitory one.

Following {doc}`perm_income_cons`, the state is

$$
x_t = \begin{pmatrix} z_t \\ b_t \end{pmatrix}
$$

and the control is $u_t = c_t - \gamma$.

The budget constraint {eq}`ipi_budget` and the endowment {eq}`ipi_endowment` give the law of motion $x_{t+1} = \tilde A x_t + \tilde B u_t + \tilde C w_{t+1}$ with

$$
\tilde A = \begin{pmatrix} \check{A} & 0 \\ -R \check{G} & R \end{pmatrix},
\qquad
\tilde B = \begin{pmatrix} 0 \\ R \end{pmatrix},
\qquad
\tilde C = \begin{pmatrix} \check{C} \\ 0 \end{pmatrix} .
$$

The return {eq}`ipi_criterion` puts no weight on the state and weight $H = 1$ on the control.

A problem with $R_{\mathrm{LQ}} = 0$ has the solution $u_t = 0$, which sets $c_t = \gamma$ forever and violates the transversality condition

$$
\mathbb{E}_0 \sum_{t=0}^{\infty} \beta^t b_t^2 < \infty .
$$

{doc}`perm_income_cons` enforces that condition by putting a small weight $\varepsilon > 0$ on $b_t^2$, and we do the same.

The limit of the solution as $\varepsilon \downarrow 0$ is what the consumer of {doc}`lq_permanent_income` uses, and {eq}`ipi_F` below reports it.

```{code-cell} ipython3
β = 0.95
σ1, σ2 = 0.15, 0.30
R = 1 / β
ε = 1e-10                                   # stands in for transversality

A_check = np.array([[1.0, 0.0],
                    [0.0, 0.0]])
C_check = np.array([[σ1, 0.0],
                    [0.0, σ2]])
G_check = np.array([[1.0, 1.0]])

A_lq = np.block([[A_check,         np.zeros((2, 1))],
                 [-R * G_check,    np.array([[R]])]])
B_lq = np.array([[0.0], [0.0], [R]])
C_lq = np.vstack([C_check, np.zeros((1, 2))])
R_lq = np.diag([0.0, 0.0, ε])
H_lq = np.array([[1.0]])
```

```{code-cell} ipython3
def riccati(A, B, R, H, β, tol=1e-16, max_iter=200_000):
    """Iterate the Riccati equation and return P and the feedback gain F."""
    P = R.copy()
    for _ in range(max_iter):
        S = H + β * B.T @ P @ B
        P_new = R + β * A.T @ P @ A - β**2 * A.T @ P @ B @ np.linalg.solve(S, B.T @ P @ A)
        if np.max(np.abs(P_new - P)) < tol:
            P = P_new
            break
        P = P_new
    return P, β * np.linalg.solve(H + β * B.T @ P @ B, B.T @ P @ A)


P, F = riccati(A_lq, B_lq, R_lq, H_lq, β)
```

The present value of the endowment stream is $\check{G}(I - \beta \check{A})^{-1} z_t$, so total wealth is $w' x_t$ with

```{math}
:label: ipi_w

w' = \begin{pmatrix} \check{G}(I - \beta \check{A})^{-1} & -1 \end{pmatrix} .
```

The consumption function {eq}`eq:lccf` of {doc}`lq_permanent_income` sets $c_t - \gamma = (1 - \beta) w' x_t$, so

```{math}
:label: ipi_F

F = -(1 - \beta) w' .
```

```{code-cell} ipython3
w = np.append(G_check @ np.linalg.inv(np.eye(2) - β * A_check), -1.0)

print(f"wealth weights w       = {w}")
print(f"F from the Riccati eq  = {F.ravel()}")
print(f"-(1-β) w'              = {-(1 - β) * w}")
```

The permanent component carries the weight $1/(1-\beta) = 20$ and the transitory component the weight $1$, so a dollar that lasts is worth twenty times a dollar that does not.

## What imprecision costs him

{doc}`rational_inattention` shows that a consumer who observes only his own signals sets $u_t = -F \hat x_t$ and bears the loss

```{math}
:label: ipi_decomposition

L_{\text{full}} + \sum_{t \geq 0} \beta^t \operatorname{tr}(Q \hat\Sigma_t) ,
\qquad
Q = R_{\mathrm{LQ}} + \beta \tilde A' P \tilde A - P ,
```

where $\hat\Sigma_t$ is the conditional covariance of $x_t$ given his information and $L_{\text{full}}$ does not involve his attention plan.

Equation {eq}`ri_Q` of that lecture writes $Q = \beta \tilde A' P \tilde B F$.

Substituting $\tilde A' P \tilde B = \beta^{-1} F' (H + \beta \tilde B' P \tilde B)$, which the definition of $F$ supplies, gives

```{math}
:label: ipi_rank

Q = F' (H + \beta \tilde B' P \tilde B) F .
```

The matrix $H + \beta \tilde B' P \tilde B$ is positive definite and has the dimension of the control, so {eq}`ipi_rank` bounds the rank of $Q$ by the number of controls.

A consumer with one control buys information about at most one linear combination of the state, however many components his endowment has, and the combination is the one his decision rule uses.

The permanent income model makes {eq}`ipi_rank` explicit.

With $H = 1$ and $\tilde B = (0, 0, R)'$,

```{math}
:label: ipi_closed

H + \beta \tilde B' P \tilde B = \frac{1}{\beta},
\qquad
Q = \frac{1}{\beta} F' F = \frac{(1-\beta)^2}{\beta} w w' ,
\qquad
P = \frac{1}{1 - \beta} F' F ,
```

in the limit $\varepsilon \downarrow 0$.

```{code-cell} ipython3
S = H_lq + β * B_lq.T @ P @ B_lq
Q = R_lq + β * A_lq.T @ P @ A_lq - P

print(f"H + β B'PB                     = {S.item():.10f}   (1/β = {1/β:.10f})")
print(f"max |Q - F'(H + β B'PB)F|      = {np.max(np.abs(Q - F.T @ S @ F)):.2e}")
print(f"max |Q - F'F/β|                = {np.max(np.abs(Q - F.T @ F / β)):.2e}")
print(f"max |Q - (1-β)²/β · ww'|       = {np.max(np.abs(Q - (1-β)**2/β * np.outer(w, w))):.2e}")
print(f"max |P - F'F/(1-β)|            = {np.max(np.abs(P - F.T @ F / (1-β))):.2e}")
print(f"rank of Q                      = {np.linalg.matrix_rank(Q, tol=1e-8)}")
```

The identity {eq}`ipi_rank` holds for every $\varepsilon$, because the Riccati equation delivers it as algebra.

The three closed forms {eq}`ipi_closed` hold only in the limit, so their residuals report the size of $\varepsilon = 10^{-10}$ rather than the size of a rounding error.

Because $Q$ is proportional to $w w'$,

```{math}
:label: ipi_cost_var

\operatorname{tr}(Q \hat\Sigma_t) = \frac{(1-\beta)^2}{\beta} \, w' \hat\Sigma_t w
= \frac{1}{\beta} \operatorname{Var}_t \bigl( (1 - \beta) w' x_t \bigr) .
```

The quantity $(1-\beta) w' x_t$ is the consumption that a fully informed consumer would choose in the same position.

A unit of conditional variance therefore costs the consumer $\beta^{-1}$ times the conditional variance of the consumption he would have chosen had he known where he stood.

## What he already knows

The consumer's debt obeys $b_{t+1} = R(b_t + c_t - y_t)$.

He chooses $c_t$ and he carries $b_t$ from the previous period, so he knows $b_{t+1}$ if and only if he knows $y_t$.

A consumer who did not observe his income would not know his own debt, and the conditional covariance $\hat\Sigma_t$ would spread into the $b$ direction.

His budget therefore hands him $y_t$ for free, and the question he faces is not whether to read his income but how much to pay to decompose it.

Write $p_t$ for the variance of $z_{1t}$ conditional on his information through $t-1$, $g_t$ for that variance after he reads $y_t$, and $h_t$ for that variance after he buys whatever he buys.

Reading $y_t = z_{1t} + z_{2t}$ pins down the sum of the two components, so his remaining uncertainty lies along the single direction $(1, -1)$:

```{math}
:label: ipi_sigmahat

\hat\Sigma_t = h_t \begin{pmatrix} 1 \\ -1 \\ 0 \end{pmatrix} \begin{pmatrix} 1 & -1 & 0 \end{pmatrix} .
```

The standard updating formulas give

```{math}
:label: ipi_recursions

K_t = \frac{p_t}{p_t + \sigma_2^2},
\qquad
g_t = \frac{p_t \sigma_2^2}{p_t + \sigma_2^2} = K_t \sigma_2^2 = (1 - K_t) p_t ,
\qquad
p_{t+1} = h_t + \sigma_1^2 ,
```

where $K_t$ is the gain he applies to the income surprise $y_t - \hat z_{1,t-1}$ and $p_{t+1}$ follows from the random walk in $z_1$.

Muth's consumer buys nothing, so $h_t = g_t$ and {eq}`ipi_recursions` has the fixed point

$$
p^{\mathrm{M}} = \frac{\sigma_1^2 + \sqrt{\sigma_1^4 + 4 \sigma_1^2 \sigma_2^2}}{2} ,
$$

which is the quantity that {eq}`eq:kalmangain` of {doc}`lq_permanent_income` calls $\Sigma$.

Substituting {eq}`ipi_sigmahat` and {eq}`ipi_w` into {eq}`ipi_cost_var`, and using $w'(1, -1, 0)' = \beta/(1-\beta)$, gives

```{math}
:label: ipi_beta_h

\operatorname{tr}(Q \hat\Sigma_t) = \frac{(1-\beta)^2}{\beta} \cdot \frac{\beta^2}{(1-\beta)^2} \, h_t = \beta h_t .
```

```{code-cell} ipython3
p_muth = (σ1**2 + np.sqrt(σ1**4 + 4 * σ1**2 * σ2**2)) / 2
K_muth = p_muth / (p_muth + σ2**2)
g_muth = K_muth * σ2**2

e = np.array([1.0, -1.0, 0.0])
print(f"Muth's prior variance  p = {p_muth:.6f}")
print(f"Muth's gain            K = {K_muth:.6f}")
print(f"Muth's posterior       g = {g_muth:.6f}")
print(f"consumption response 1 - β(1-K) = {1 - β*(1 - K_muth):.6f}")
print(f"\ntr(Q Σ̂) at h = g      = {np.trace(Q @ (g_muth * np.outer(e, e))):.8f}")
print(f"β h                    = {β * g_muth:.8f}")
```

## What he buys

{doc}`rational_inattention` has the consumer whiten the state by its prior covariance and measure the eigenvectors of $\Sigma^{1/2} Q \Sigma^{1/2}$.

With $Q = q w w'$ of rank one, $q = (1-\beta)^2/\beta$, that matrix is $q (\Sigma^{1/2} w)(\Sigma^{1/2} w)'$, whose single eigenvector with a positive eigenvalue is $\Sigma^{1/2} w$.

The direction the consumer measures is therefore $\Sigma^{-1/2} \Sigma^{1/2} w = w$, whatever his prior covariance.

He buys a noisy reading of $w' x_t$, his own wealth.

Reading $y_t$ for free narrows the problem to the subspace of directions that income leaves uncertain, but it does not change the answer.

Writing the columns of $N$ for a basis of that subspace turns the weight into $N' Q N = q (N'w)(N'w)'$, still of rank one, and the same argument inside the subspace returns the direction $N'w$.

A reading of $(N'w)'\zeta$, where $\zeta$ holds the coordinates of $x_t$ in the subspace, is a reading of $w' x_t$ up to quantities the consumer already knows.

Let

$$
\check{A} = \operatorname{diag}(\rho_1, \ldots, \rho_n),
\qquad
\check{G} = \begin{pmatrix} 1 & \cdots & 1 \end{pmatrix} ,
$$

so that $y_t = \sum_i z_{it}$ and the component $z_i$ has persistence $\rho_i$.

The first $n$ entries of $w$ are then $1/(1 - \beta \rho_i)$ and its last entry remains $-1$.

The consumer knows $\sum_i z_{it}$ already, so a reading of $\sum_i w_i z_{it}$ tells him exactly what a reading of

```{math}
:label: ipi_persistence

\sum_{i=1}^n \Bigl( \frac{1}{1 - \beta \rho_i} - 1 \Bigr) z_{it}
= \sum_{i=1}^n \frac{\beta \rho_i}{1 - \beta \rho_i} \, z_{it}
```

tells him.

His one channel reports a persistence-weighted average of the components of his endowment and puts no weight at all on a purely transitory one.

He already knows everything about a transitory component that he needs: it adds to his income this period and to nothing else.

```{code-cell} ipython3
def measured_combination(ρ, sd, θ):
    """The combination that a consumer with endowment persistences ρ buys.

    He reads y = Σ z_i for free, so the problem lives in the subspace
    orthogonal to the vector of ones.
    """
    n = len(ρ)
    q = (1 - β)**2 / β
    w_z = 1.0 / (1.0 - β * np.asarray(ρ))
    Q_z = q * np.outer(w_z, w_z)
    Σ = np.diag(np.asarray(sd)**2)

    ones = np.ones(n)                                   # y = ones' z, read for free
    Σ_y = Σ - np.outer(Σ @ ones, Σ @ ones) / (ones @ Σ @ ones)
    N = np.linalg.svd(ones.reshape(1, -1))[2][1:].T      # basis for {v : ones'v = 0}
    L = np.linalg.cholesky(N.T @ Σ_y @ N)                # whiten inside the subspace
    λ, U = np.linalg.eigh(L.T @ (N.T @ Q_z @ N) @ L)
    λ = np.maximum(λ, 0.0)

    order = np.argsort(λ)[::-1]
    combos = np.column_stack([N @ np.linalg.solve(L.T, U[:, j]) for j in order])
    nats = np.where(2 * λ[order] > θ, 0.5 * np.log(2 * np.maximum(λ[order], 1e-300) / θ), 0.0)
    return w_z, λ[order], combos, nats


def canonical(a):
    """Shift a combination by a multiple of the vector of ones until its last
    weight vanishes, then scale it.  Adding ones changes no information, because
    the consumer reads the sum of the components for free."""
    a = a - a[-1]
    a = a / np.abs(a).max()
    return a if a[0] > 0 else -a


for ρ in [(1.0, 0.0), (1.0, 0.8, 0.0), (1.0, 0.8, 0.5, 0.0)]:
    sd = (σ1,) + (0.20,) * (len(ρ) - 2) + (σ2,)
    w_z, λ, combos, nats = measured_combination(ρ, sd, 0.05)
    pers = np.array([β * r / (1 - β * r) for r in ρ])
    print(f"persistences ρ          = {np.array(ρ)}")
    print(f"  wealth weights w      = {np.round(w_z, 4)}")
    print(f"  combination he buys   = {np.round(canonical(combos[:, 0]), 4)}")
    print(f"  βρ/(1-βρ), normalised = {np.round(pers / np.abs(pers).max(), 4)}")
    print(f"  positive eigenvalues  = {int((λ > 1e-12).sum())} of {len(ρ) - 1}\n")
```

The combination the consumer buys and the persistence weights {eq}`ipi_persistence` agree once the combination is shifted by the multiple of the vector of ones that zeroes its weight on the purely transitory component.

Shifting by the vector of ones costs him nothing, because he reads the sum of the components for free.

The count of positive eigenvalues confirms {eq}`ipi_rank`: however many components his endowment has, one number is worth buying.

## How much he buys

The consumer chooses the sequence $\{h_t\}$ to minimize

```{math}
:label: ipi_dynamic

\sum_{t \geq 0} \beta^t \Bigl[ \beta h_t + \frac{\theta}{2} \bigl( \log g_t - \log h_t \bigr) \Bigr]
\qquad \text{subject to} \quad
0 < h_t \leq g_t = \mathcal{G}(h_{t-1}) ,
```

where {eq}`ipi_beta_h` supplies the loss, {doc}`rational_inattention` supplies the bill $\tfrac{\theta}{2}\log(g_t/h_t)$ as the mutual information between his purchased signal and the component he does not already know, and {eq}`ipi_recursions` supplies

```{math}
:label: ipi_G

\mathcal{G}(h) = \frac{(h + \sigma_1^2)\sigma_2^2}{h + \sigma_1^2 + \sigma_2^2} .
```

Equation {eq}`ri_dynamic` of {doc}`rational_inattention` takes the prior variance to be the affine function $a^2 h + c^2$ of the posterior variance.

Here the free income observation intervenes between the two, so the map $\mathcal{G}$ is a nonlinear one.

The logarithm in the bill makes {eq}`ipi_dynamic` separable across dates: $h_t$ appears in the loss at $t$, in the bill at $t$, and in the bill at $t+1$ through $\log \mathcal{G}(h_t)$, and nowhere else.

Differentiating with respect to $h_t$ gives the Euler equation

```{math}
:label: ipi_euler

\beta - \frac{\theta}{2 h_t} + \frac{\beta \theta}{2} \frac{\mathcal{G}'(h_t)}{\mathcal{G}(h_t)} = 0,
\qquad
\frac{\mathcal{G}'(h)}{\mathcal{G}(h)} = \frac{\sigma_2^2}{(h + \sigma_1^2)(h + \sigma_1^2 + \sigma_2^2)} = \frac{1 - K}{p} ,
```

which generalizes {eq}`ri_euler` and which involves $h_t$ alone.

The third term is the saving that precision today delivers tomorrow: a sharper posterior today is a sharper prior tomorrow, so tomorrow's bill for any given posterior falls.

Equation {eq}`ipi_euler` does not involve $t$, so its root $h^*$ is a constant and the optimal plan is

```{math}
:label: ipi_policy

h_t = \min \bigl( h^*, \mathcal{G}(h_{t-1}) \bigr) .
```

The consumer holds his posterior variance at $h^*$ from the first date at which his income data alone leave him vaguer than $h^*$.

### The price at which he stops buying

The left side of {eq}`ipi_euler` is negative at small $h$ and positive at large $h$, so the objective in {eq}`ipi_dynamic` falls and then rises and the constraint $h_t \leq g_t$ binds when the root exceeds $g_t$.

Evaluating {eq}`ipi_euler` at Muth's fixed point $h = g = K \sigma_2^2$, where $\mathcal{G}'/\mathcal{G} = (1-K)^2/g$, gives the price

```{math}
:label: ipi_theta_star

\theta^* = \frac{2 \beta K \sigma_2^2}{1 - \beta (1 - K)^2}
```

at which the consumer stops buying.

For $\theta \geq \theta^*$ he buys nothing and is Muth's consumer, and for $\theta < \theta^*$ he buys and holds his posterior variance below Muth's.

```{code-cell} ipython3
θ_star = 2 * β * g_muth / (1 - β * (1 - K_muth)**2)


def G(h):
    """Posterior variance that reading income alone delivers, given yesterday's h."""
    return (h + σ1**2) * σ2**2 / (h + σ1**2 + σ2**2)


def euler(h, θ):
    """Left side of the Euler equation for the posterior variance."""
    return β - θ / (2 * h) + β * θ / 2 * σ2**2 / ((h + σ1**2) * (h + σ1**2 + σ2**2))


def h_star(θ):
    """Posterior variance that the consumer holds."""
    if θ <= 0:
        return 0.0
    if euler(g_muth, θ) <= 0:                    # the corner: he buys nothing
        return g_muth
    return brentq(lambda h: euler(h, θ), 1e-16, g_muth, xtol=1e-18, rtol=8.9e-16)


print(f"θ* = {θ_star:.6f}\n")
print(" θ/θ*        h*       nats/period     K      fall in h below Muth")
for r in (0.02, 0.05, 0.2, 0.5, 0.8, 0.99, 1.0, 2.0):
    h = h_star(r * θ_star)
    nats = 0.5 * np.log(G(h) / h)
    K = (h + σ1**2) / (h + σ1**2 + σ2**2)
    print(f" {r:5.2f}   {h:.6f}     {nats:.4f}     {K:.4f}      "
          f"{1 - h/g_muth:6.1%}")
```

A consumer facing a price just below $\theta^*$ buys a tiny amount, and a consumer facing two per cent of $\theta^*$ drives his posterior variance 97 per cent below Muth's and pays 1.44 nats a period for it.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Posterior variance and nats bought
    name: fig-ipi-hstar
---
ratios = np.linspace(0.005, 1.6, 400)
hs = np.array([h_star(r * θ_star) for r in ratios])
nats = 0.5 * np.log(G(hs) / hs)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].plot(ratios, hs, lw=2, color='C0')
axes[0].axhline(g_muth, color='C3', linestyle='--', lw=1, label="Muth's posterior")
axes[0].axvline(1.0, color='k', linestyle=':', lw=1, label=r'$\theta^*$')
axes[0].set_xlabel(r'$\theta / \theta^*$')
axes[0].set_ylabel(r'posterior variance $h^*$')
axes[0].legend()

axes[1].plot(ratios, nats, lw=2, color='C0')
axes[1].axvline(1.0, color='k', linestyle=':', lw=1, label=r'$\theta^*$')
axes[1].set_xlabel(r'$\theta / \theta^*$')
axes[1].set_ylabel('nats per period')
axes[1].legend()

fig.tight_layout()
plt.show()
```

Value iteration on {eq}`ipi_dynamic` confirms the policy {eq}`ipi_policy`.

```{code-cell} ipython3
def dynamic_program(θ, n_grid=1200, tol=1e-14, max_iter=40_000):
    """Value iteration on the attention problem, with yesterday's h as the state."""
    grid = np.linspace(1e-7, g_muth, n_grid)
    feasible = grid[None, :] <= G(grid)[:, None] + 1e-15
    bill = θ / 2 * np.log(np.where(feasible, G(grid)[:, None] / grid[None, :], 1.0))
    stage = np.where(feasible, β * grid[None, :] + bill, np.inf)
    V = np.zeros(n_grid)
    for _ in range(max_iter):
        total = stage + β * V[None, :]
        choice = np.argmin(total, axis=1)
        V_new = total[np.arange(n_grid), choice]
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    return grid, grid[choice]


for r in (0.1, 0.5, 0.9, 1.3):
    θ = r * θ_star
    grid, policy = dynamic_program(θ)
    print(f"θ/θ* = {r:4.1f}:  Euler h* = {h_star(θ):.6f},  "
          f"max |policy − min(h*, G(h_prev))| = "
          f"{np.max(np.abs(policy - np.minimum(h_star(θ), G(grid)))):.1e}")
```

### A consumer who starts well informed

A consumer who begins knowing $z_{1,-1}$ exactly reads his income for several periods before he pays anything, because the income data alone keep him sharper than $h^*$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Posterior variance from a sharp start
    name: fig-ipi-transition
---
fig, ax = plt.subplots()

for r, colour in ((0.98, 'C0'), (0.60, 'C3'), (0.20, 'C4')):
    θ = r * θ_star
    h = 0.0
    path = []
    for t in range(12):
        h = min(h_star(θ), G(h))
        path.append(h)
    ax.plot(range(12), path, 'o-', ms=4, lw=1.5, color=colour,
            label=rf'$\theta = {r:.2f}\,\theta^*$')

ax.axhline(g_muth, color='k', linestyle='--', lw=1, label='Muth')
ax.set_xlabel('period $t$')
ax.set_ylabel(r'posterior variance $h_t$')
ax.legend(loc='center right')
plt.show()
```

The consumer facing $\theta = 0.98 \theta^*$ buys nothing for four periods, and the consumer facing $\theta = 0.20 \theta^*$ starts buying in the first period.

## Consumption and debt

Reading income exactly makes $\hat z_{1t} + \hat z_{2t} = y_t$, so the consumption function $c_t - \gamma = (1-\beta) w' \hat x_t$ collapses to

```{math}
:label: ipi_consumption

c_t - \gamma = \beta \hat z_{1t} + (1 - \beta)(y_t - b_t) .
```

The consumer spends $1 - \beta$ of the cash he can see and $\beta$ of what he believes about the part of his income that will last.

Attention enters {eq}`ipi_consumption` through $\hat z_{1t}$ alone.

He forms $\hat z_{1t}$ in two steps.

Reading $y_t$ moves his estimate to $\hat z_{1,t-1} + K_t(y_t - \hat z_{1,t-1})$, and his purchased signal $s_t = z_{1t} + e_t$, whose error has the variance $\nu_t = g_t h_t / (g_t - h_t)$ that delivers the posterior variance $h_t$, moves it the rest of the way:

```{math}
:label: ipi_update

\hat z_{1t} = (1 - \kappa_t) \bigl[ \hat z_{1,t-1} + K_t (y_t - \hat z_{1,t-1}) \bigr] + \kappa_t s_t ,
\qquad
\kappa_t = 1 - \frac{h_t}{g_t} .
```

The weight $\kappa_t$ on the purchased signal runs from $0$ for Muth's consumer to $1$ for a consumer who pays nothing per nat.

```{code-cell} ipython3
def gains(θ, full_information=False):
    """Coefficients of ẑ₁ on z₁, on yesterday's estimate, and on the transitory shock."""
    if full_information:
        return 1.0, 0.0, 0.0, 0.0, 1.0, 1.0
    h = h_star(θ)
    p = h + σ1**2
    g = G(h)
    K = p / (p + σ2**2)
    κ = 1.0 if h <= 0 else (0.0 if g <= h * (1 + 1e-14) else 1 - h / g)
    return (1 - κ) * K + κ, (1 - κ) * (1 - K), (1 - κ) * K * σ2, h, K, κ


def impulse_response(θ, T=30, full_information=False):
    """Paths of c and b after a unit permanent or transitory shock at t = 0."""
    c_z, c_m, c_w, h, K, κ = gains(θ, full_information)
    out = {}
    for name, (d1, d2) in (('permanent', (1.0, 0.0)), ('transitory', (0.0, 1.0))):
        z1, m, b = 0.0, 0.0, 0.0
        cs, bs = [], []
        for t in range(T):
            if t == 0:
                z1 += σ1 * d1
            w2 = d2 if t == 0 else 0.0
            z1_hat = c_z * z1 + c_m * m + c_w * w2
            y = z1 + σ2 * w2
            c = β * z1_hat + (1 - β) * (y - b)
            cs.append(c)
            bs.append(b)
            m, b = z1_hat, R * (b + c - y)
        out[name] = (np.array(cs), np.array(bs))
    return out, h, K, κ
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Consumption responses under bought and given information
    name: fig-ipi-irf
---
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

full, *_ = impulse_response(0.0, full_information=True)
specs = ((0.05, 'C0', r'$\theta = 0.05\,\theta^*$'),
         (0.40, 'C2', r'$\theta = 0.40\,\theta^*$'),
         (1.00, 'C3', 'Muth'))

for ax, shock, benchmark in ((axes[0], 'permanent', σ1),
                             (axes[1], 'transitory', (1 - β) * σ2)):
    ax.axhline(benchmark, color='k', linestyle='--', lw=1, label='full information')
    for r, colour, label in specs:
        out, *_ = impulse_response(r * θ_star)
        ax.plot(out[shock][0], lw=1.8, color=colour, label=label)
    ax.set_xlabel('periods after the shock')
    ax.set_ylabel('response of $c$')
    ax.set_title(f'{shock} shock')
    ax.legend()

fig.tight_layout()
plt.show()
```

```{code-cell} ipython3
idx = [0, 1, 2, 5, 10, 29]
print("response of consumption at t = 0, 1, 2, 5, 10, 29\n")
print(f"full information  permanent  {np.round(full['permanent'][0][idx], 4)}")
print(f"                  transitory {np.round(full['transitory'][0][idx], 4)}\n")
for r in (0.05, 0.40, 1.00):
    out, h, K, κ = impulse_response(r * θ_star)
    name = 'Muth' if r >= 1 else f'θ = {r:.2f} θ*'
    print(f"{name:17s}  h = {h:.5f}  K = {K:.4f}  κ = {κ:.3f}")
    print(f"                   permanent  {np.round(out['permanent'][0][idx], 4)}")
    print(f"                   transitory {np.round(out['transitory'][0][idx], 4)}\n")
```

Muth's consumer raises consumption by $0.063$ on impact after a permanent shock worth $\sigma_1 = 0.15$ and by $0.126$ after a transitory shock worth $(1-\beta)\sigma_2 = 0.015$ to a fully informed consumer.

Both numbers equal $1 - \beta(1-K)$ times the income surprise, which is formula {eq}`eq:consexample2` of {doc}`lq_permanent_income`.

He meets less than half of the shock that matters on impact and responds more than eight times too strongly to the shock that does not.

Later income data correct him.

Having saved too much of the permanent shock, he ends holding assets that support consumption at $0.162$, above the $0.150$ that the shock warrants, and having consumed too much of the transitory shock, he ends with the whole of it dissipated.

A consumer paying $0.05 \theta^*$ per nat comes within ten per cent of the fully informed response to the permanent shock on impact, and still over-responds to the transitory shock by half.

Inattention does not smooth his consumption.

```{code-cell} ipython3
def consumption_growth_variance(θ, full_information=False, N=200_000, T=200, seed=1):
    """Stationary variance of Δc, by simulation."""
    rng = np.random.default_rng(seed)
    c_z, c_m, c_w, h, K, κ = gains(θ, full_information)
    g = G(h) if not full_information else 0.0
    ν = np.inf if (full_information or κ == 0 or h <= 0) else g * h / (g - h)

    z1 = rng.normal(0, np.sqrt((0.0 if full_information else h) + σ1**2), N)
    m, b, c_prev, var = np.zeros(N), np.zeros(N), None, 0.0
    for t in range(T):
        y = z1 + σ2 * rng.normal(0, 1, N)
        if full_information:
            z1_hat = z1
        else:
            z1_y = m + K * (y - m)
            noise = 0.0 if not np.isfinite(ν) else np.sqrt(ν) * rng.normal(0, 1, N)
            z1_hat = z1_y + κ * (z1 + noise - z1_y)
        c = β * z1_hat + (1 - β) * (y - b)
        if t > T - 50 and c_prev is not None:
            var = np.var(c - c_prev)
        c_prev, m = c.copy(), z1_hat
        b = R * (b + c - y)
        z1 = z1 + σ1 * rng.normal(0, 1, N)
    return var


var_full = consumption_growth_variance(0.0, full_information=True)
print(f"full information  Var(Δc) = {var_full:.6f}   "
      f"(theory σ1² + (1-β)²σ2² = {σ1**2 + ((1-β)*σ2)**2:.6f})\n")
print(" θ/θ*      h*       Var(Δc) / Var(Δc) under full information")
for r in (0.05, 0.3, 0.7, 1.0):
    print(f" {r:5.2f}   {h_star(r*θ_star):.5f}   "
          f"{consumption_growth_variance(r*θ_star)/var_full:.4f}")
```

Muth's consumer bears fifteen per cent more variance in his consumption growth than a fully informed consumer bears.

His ratio is $[1-\beta(1-K)]^2 (p^{\mathrm{M}} + \sigma_2^2)$ over $\sigma_1^2 + (1-\beta)^2\sigma_2^2$, because the response $1 - \beta(1-K)$ of {eq}`eq:consexample2` multiplies an income innovation whose variance is $p^{\mathrm{M}} + \sigma_2^2$.

His revisions add noise on top of the news that a fully informed consumer responds to, and buying attention removes most of it.

Consumption remains a martingale under his own information at every price, because {eq}`eq:sprob5` of {doc}`lq_permanent_income` holds for whatever filtration he has.

## What the plan costs

The decomposition {eq}`ipi_decomposition` and the per-period cost {eq}`ipi_beta_h` give the loss

```{math}
:label: ipi_total

L_{\text{full}} + \frac{\beta h^*}{1 - \beta} ,
\qquad
L_{\text{full}} = \operatorname{tr}(P \Sigma_0) + \frac{\beta}{1-\beta} \operatorname{tr}(P \tilde C \tilde C') ,
```

at a consumer who starts from the invariant prior and holds $h_t = h^*$.

The following cell computes $\mathbb{E}_0 \sum_t \beta^t (c_t - \gamma)^2$ directly instead, by propagating the second moments of the linear system that {eq}`ipi_consumption` and {eq}`ipi_update` generate, and compares the two.

```{code-cell} ipython3
def exact_loss(θ, T=4000):
    """E Σ βᵗ (c_t − γ)² from the second moments of (z₁, ẑ₁ carried in, b)."""
    c_z, c_m, c_w, h, K, κ = gains(θ)
    p, g = h + σ1**2, G(h)
    ν = np.inf if κ == 0 else g * h / (g - h)
    s_ξ = 0.0 if κ == 0 else κ * np.sqrt(ν)

    # ẑ₁ = c_z z₁ + c_m m + c_w w₂ + s_ξ ξ ;  c = β ẑ₁ + (1−β)(z₁ + σ₂ w₂ − b)
    G_c = np.array([β * c_z + (1 - β), β * c_m, -(1 - β)])
    H_c = np.array([β * c_w + (1 - β) * σ2, β * s_ξ])
    A_v = np.vstack([[1.0, 0.0, 0.0],
                     [c_z, c_m, 0.0],
                     R * (np.array([0.0, 0.0, 1.0]) + G_c - np.array([1.0, 0.0, 0.0]))])
    B_v = np.array([[0.0, 0.0, σ1],
                    [c_w, s_ξ, 0.0],
                    [R * (H_c[0] - σ2), R * H_c[1], 0.0]])

    M, total, disc = np.diag([p, 0.0, 0.0]), 0.0, 1.0
    for _ in range(T):
        total += disc * (G_c @ M @ G_c + H_c @ H_c)
        disc *= β
        M = A_v @ M @ A_v.T + B_v @ B_v.T
    return total, h, p


shock_term = β / (1 - β) * np.trace(P @ C_lq @ C_lq.T)
gaps = []

print(" θ/θ*      h*       exact loss    decomposition     L_full      information")
for r in (0.02, 0.05, 0.3, 0.7, 1.0):
    total, h, p = exact_loss(r * θ_star)
    L_full = np.trace(P @ np.diag([p, σ2**2, 0.0])) + shock_term
    info = β * h / (1 - β)
    gaps.append(abs(total - L_full - info))
    print(f" {r:5.2f}   {h:.6f}  {total:11.7f}   {L_full + info:11.7f}   "
          f"{L_full:9.6f}   {info:9.6f}")
print(f"\nlargest discrepancy: {max(gaps):.1e}")
```

The two columns agree to nine digits, which the truncation of the sum at $T = 4000$ accounts for.

The information term is small relative to $L_{\text{full}}$: a consumer at $\theta = 0.3 \theta^*$ bears $0.23$ from imprecision against a full-information loss of $9.34$.

The quantity at stake in the attention problem is two and a half per cent of what the consumer bears anyway from the shocks he cannot avoid, which is a reason to study his attention plan for what it does to his consumption path rather than for what it does to his welfare.

## Why a Hall consumer pays anything

Equation {eq}`ri_Q` of {doc}`rational_inattention` makes $Q$ vanish when $\tilde B = 0$.

A consumer who cannot act on what he learns buys nothing, and the consumer here acts through his debt, which $\tilde B$ carries.

The strength of his demand for attention comes from the curvature of his value function in his own wealth, which {eq}`ipi_closed` reports as

$$
P = \frac{1}{1-\beta} F' F ,
\qquad
P_{bb} = (1 - \beta) .
$$

A consumer with $\beta R = 1$ has the martingale for consumption that {cite:t}`Hall1978` derived, and {doc}`lq_permanent_income` draws that property from the constancy of his marginal utility of wealth along his own optimal path.

The constancy does not make his value function flat in wealth.

Quadratic preferences leave $P_{bb} = 1 - \beta > 0$, and a mean-preserving spread in his estimate of his wealth therefore costs him.

{cite:t}`Turmuhambetova2005` found the same mechanism in continuous time with a very different return function.

Her agent has the power utility $C^\lambda/\lambda$, cannot see his wealth $W_t$, and pays for precision at a rate $\kappa_t$ whose cost rises more than proportionately.

{doc}`rational_inattention` reports her first-order condition

$$
\kappa^* = \vartheta \gamma \Bigl( \tfrac{1}{2} V_{\hat W \hat W} - V_\gamma \Bigr) ,
$$

where $\gamma$ is the posterior variance of his wealth and $\vartheta$ scales his cost of precision.

Her $\gamma$ is not the bliss consumption of {eq}`ipi_criterion`, and the two lectures use the letter for different objects.

The curvature $V_{\hat W \hat W}$ of his value function in the estimate $\hat W_t$ prices his demand for precision, because buying precision raises the volatility of that estimate and a concave agent refuses the extra volatility.

The consumer here faces the same trade in a quadratic problem, where $P_{bb}$ plays the part of $V_{\hat W \hat W}$ and where the quadratic return makes the curvature a constant rather than a function of his position.

Her agent's attention therefore varies with his wealth and the consumer here holds it fixed, which is the price the linear-quadratic formulation charges for its closed forms.

## Concluding remarks

The rank identity {eq}`ipi_rank` is the organizing result.

A decision maker with $m$ controls pays to learn at most $m$ linear combinations of the state, whatever the dimension of the state and whatever the persistence of its components, because imprecision reaches his objective only through the actions he takes.

For the permanent income consumer $m = 1$, and the single combination he buys is the present value of his endowment, with the weight $\beta\rho/(1-\beta\rho)$ on a component of persistence $\rho$.

{ref}`ipi_ex2` shows that adding a durable good and a second control does not give him a second number to buy, because his endowment still reaches him only through the one present value in his one budget constraint.

A second hidden state that enters his return directly does give him a second number.

{cite:t}`Sims2003` wanted sluggish and partial responses to shocks without adjustment costs or faulty expectations.

{numref}`fig-ipi-irf` delivers them from a price per nat, and {eq}`ipi_theta_star` says how high that price has to be before the consumer settles for the filter that {cite:t}`Muth1960` handed him.

## Exercises

```{exercise-start}
:label: ipi_ex1
```

This exercise asks how the consumer's willingness to pay for attention depends on the mix of permanent and transitory variation in his endowment.

1. Derive {eq}`ipi_theta_star` from {eq}`ipi_euler`, using $g = K\sigma_2^2 = (1-K)p$ at Muth's fixed point.

2. Plot $\theta^*/\sigma_2^2$ against $\sigma_1/\sigma_2$, holding $\sigma_2$ fixed.

3. Find the two limits as $\sigma_1/\sigma_2 \to 0$ and $\sigma_1/\sigma_2 \to \infty$, and say why a consumer whose endowment is almost entirely transitory pays nothing for attention.

```{exercise-end}
```

```{solution-start} ipi_ex1
:class: dropdown
```

Here is one solution.

**Part 1.** At Muth's fixed point $h = g$, so {eq}`ipi_euler` reads

$$
\beta - \frac{\theta}{2g} + \frac{\beta\theta}{2}\frac{1-K}{p} = 0 .
$$

Substituting $g = (1-K)p$ into the third term turns $(1-K)/p$ into $(1-K)^2/g$, so

$$
\theta \Bigl[ \frac{1}{2g} - \frac{\beta(1-K)^2}{2g} \Bigr] = \beta ,
$$

which rearranges to {eq}`ipi_theta_star` with $g = K\sigma_2^2$.

The consumer buys nothing when the left side of {eq}`ipi_euler` is non-positive at $h = g$, which happens when $\theta \geq \theta^*$.

**Parts 2 and 3.**

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The price at which the consumer stops buying
    name: fig-ipi-threshold
---
def threshold(s1, s2):
    p = (s1**2 + np.sqrt(s1**4 + 4 * s1**2 * s2**2)) / 2
    K = p / (p + s2**2)
    return 2 * β * K * s2**2 / (1 - β * (1 - K)**2), K


ratios = np.logspace(-2, 2, 400)
thresholds = np.array([threshold(r * σ2, σ2)[0] for r in ratios]) / σ2**2

fig, ax = plt.subplots()
ax.semilogx(ratios, thresholds, lw=2, color='C0')
ax.axhline(2 * β, color='C3', linestyle='--', lw=1, label=r'$2\beta$')
ax.set_xlabel(r'$\sigma_1 / \sigma_2$')
ax.set_ylabel(r'$\theta^* / \sigma_2^2$')
ax.legend()
plt.show()

for r in (0.01, 0.1, 0.5, 1.0, 10.0, 100.0):
    t, K = threshold(r * σ2, σ2)
    print(f"σ1/σ2 = {r:6.2f}:  K = {K:.6f}   θ*/σ2² = {t/σ2**2:.6f}")
```

$\theta^*$ rises monotonically with $\sigma_1/\sigma_2$ from $0$ to $2\beta\sigma_2^2$.

As $\sigma_1/\sigma_2 \to \infty$, $K \to 1$ and $g^{\mathrm{M}} \to \sigma_2^2$, so {eq}`ipi_theta_star` tends to $2\beta\sigma_2^2$.

The transitory variance caps the willingness to pay, because the transitory component is the only thing that obscures the permanent one.

As $\sigma_1/\sigma_2 \to 0$, $K \to 0$ and $g^{\mathrm{M}} \to 0$, so $\theta^* \to 0$.

A consumer whose endowment is almost entirely transitory already knows what he needs: his permanent component is near zero, Muth's filter tells him so, and he has nothing left to be confused about.

The consumers who pay most for attention are the ones whose endowments mix the two components.

```{solution-end}
```

```{exercise-start}
:label: ipi_ex2
```

This exercise tests the rank bound {eq}`ipi_rank` on a consumer with two controls.

Give the consumer a durable good.

Its stock obeys $d_{t+1} = (1-\delta)d_t + x_t$, it sells at the fixed price $q_d$, and the consumer's one-period loss is

$$
(c_t - \gamma)^2 + \psi d_t^2 + \eta x_t^2 .
$$

His budget constraint becomes $c_t + q_d x_t + b_t = \beta b_{t+1} + y_t$, his state is $(z_{1t}, z_{2t}, z_{3t}, b_t, d_t)$ with a three-component endowment, and his controls are $(c_t - \gamma, x_t)$.

1. Build the matrices, solve the Riccati equation, and verify {eq}`ipi_rank`. What is the rank of $Q$?

2. What is the rank of the block of $Q$ that multiplies the hidden endowment components? How many numbers does the consumer buy?

3. Explain the answer to part 2 by inspecting the rows of $F$, and find a modification of the problem that gives the consumer a second number to buy.

```{exercise-end}
```

```{solution-start} ipi_ex2
:class: dropdown
```

Here is one solution.

```{code-cell} ipython3
ρ_3 = np.array([1.0, 0.8, 0.0])
sd_3 = np.array([0.15, 0.20, 0.30])
δ_d, q_d, ψ, η = 0.10, 1.0, 0.5, 0.02

A_d = np.zeros((5, 5))
A_d[:3, :3] = np.diag(ρ_3)
A_d[3, :3] = -R
A_d[3, 3] = R
A_d[4, 4] = 1 - δ_d

B_d = np.zeros((5, 2))
B_d[3, 0], B_d[3, 1], B_d[4, 1] = R, R * q_d, 1.0

C_d = np.zeros((5, 3))
C_d[:3, :3] = np.diag(sd_3)

R_d = np.diag([0.0, 0.0, 0.0, 1e-10, ψ])
H_d = np.diag([1.0, η])

P_d, F_d = riccati(A_d, B_d, R_d, H_d, β)
S_d = H_d + β * B_d.T @ P_d @ B_d
Q_d = R_d + β * A_d.T @ P_d @ A_d - P_d

print(f"max |Q - F'(H + β B'PB)F| = {np.max(np.abs(Q_d - F_d.T @ S_d @ F_d)):.2e}")
print(f"rank of Q                 = {np.linalg.matrix_rank(Q_d, tol=1e-8)}")
print(f"rank of the endowment block = "
      f"{np.linalg.matrix_rank(Q_d[:3, :3], tol=1e-9)}")
print(f"\nF =\n{np.round(F_d, 6)}")
print(f"\nratio of the two rows over the endowment components: "
      f"{np.round(F_d[1, :3] / F_d[0, :3], 8)}")
```

**Parts 1 and 2.** $Q$ has rank two, as {eq}`ipi_rank` allows with two controls, but the block of $Q$ that multiplies the three endowment components has rank one.

The consumer still buys one number.

**Part 3.** The two rows of $F$ are exactly proportional over the endowment components.

Both controls respond to the endowment only through the present value $\check G(I - \beta\check A)^{-1}z_t$, because the endowment reaches the consumer's problem only through the one budget constraint, which contains that one number.

Adding goods and adding assets adds controls without adding channels.

A second hidden state that enters the return directly does add a channel.

Let the durable deliver a service flow that a hidden shifter $\tau_t$ scales, so the loss becomes $(c_t - \gamma)^2 + \psi(d_t - \tau_t)^2 + \eta x_t^2$ with $\tau_{t+1} = \rho_\tau \tau_t + \sigma_\tau w_{t+1}$.

Income still reveals $z_{1t} + z_{2t}$ for free and reveals nothing about $\tau_t$.

```{code-cell} ipython3
ρ_τ, σ_τ = 0.85, 0.25

A_2 = np.zeros((5, 5))
A_2[0, 0], A_2[1, 1], A_2[2, 2] = 1.0, 0.0, ρ_τ        # z1, z2, τ
A_2[3, 0], A_2[3, 1], A_2[3, 3] = -R, -R, R            # debt
A_2[4, 4] = 1 - δ_d                                    # durable stock

B_2 = np.zeros((5, 2))
B_2[3, 0], B_2[3, 1], B_2[4, 1] = R, R * q_d, 1.0

R_2 = np.zeros((5, 5))
R_2[3, 3], R_2[4, 4], R_2[2, 2] = 1e-10, ψ, ψ
R_2[2, 4] = R_2[4, 2] = -ψ                             # the cross term in (d − τ)²

P_2, F_2 = riccati(A_2, B_2, R_2, H_d, β)
Q_2 = R_2 + β * A_2.T @ P_2 @ A_2 - P_2
Q_h = Q_2[:3, :3]

print(f"rank of the hidden block = {np.linalg.matrix_rank(Q_h, tol=1e-9)}")

Σ_h = np.diag([σ1**2, σ2**2, σ_τ**2])
D = np.array([1.0, 1.0, 0.0])                          # income reveals z1 + z2
Σ_y = Σ_h - np.outer(Σ_h @ D, Σ_h @ D) / (D @ Σ_h @ D)
N_2 = np.linalg.svd(D.reshape(1, -1))[2][1:].T
L_2 = np.linalg.cholesky(N_2.T @ Σ_y @ N_2)
λ_2, U_2 = np.linalg.eigh(L_2.T @ (N_2.T @ Q_h @ N_2) @ L_2)
λ_2 = np.sort(np.maximum(λ_2, 0.0))[::-1]

print(f"2λ in the residual subspace = {np.round(2 * λ_2, 6)}")
for θ in (0.0005, 0.003, 0.02, 0.2):
    bought = int((2 * λ_2 > θ).sum())
    nats = np.sum(np.where(2 * λ_2 > θ, 0.5 * np.log(2 * np.maximum(λ_2, 1e-300) / θ), 0.0))
    print(f"  θ = {θ:7.4f}:  numbers bought = {bought}   nats = {nats:.4f}")
```

The hidden block now has rank two and the consumer buys two numbers once the price falls below the smaller of the two eigenvalues.

He spends on finding out how rich he is and on finding out how much he wants the durable, and the water-filling rule of {doc}`rational_inattention` ranks the two.

```{solution-end}
```

```{exercise-start}
:label: ipi_ex3
```

This exercise traces the frontier between what the consumer pays for information and the loss he bears, which is the curve that the section on the frontier of {doc}`rational_inattention` draws for a static problem.

The loss that depends on his attention plan is $\sum_t \beta^t \beta h_t$, which a constant $h$ makes $\beta h / (1-\beta)$, and the nats he buys per period are $\tfrac12 \log(\mathcal{G}(h)/h)$.

1. For a grid of prices below $\theta^*$, plot the discounted plan-dependent loss against the discounted nats bought, and mark Muth's consumer.

2. The static frontier of {doc}`rational_inattention` has slope exactly $-\theta$ at the point that a price $\theta$ selects. Differentiate the two axes with respect to $h$, use the Euler equation {eq}`ipi_euler`, and show that the slope here is instead

$$
\frac{d\,\text{loss}}{d\,\text{nats}}
= -\,\theta \, \frac{1/h^* - \beta\, \mathcal{G}'(h^*)/\mathcal{G}(h^*)}{1/h^* - \mathcal{G}'(h^*)/\mathcal{G}(h^*)} .
$$

3. Verify the formula numerically, report how far the slope departs from $-\theta$, and say which feature of the problem opens the gap.

```{exercise-end}
```

```{solution-start} ipi_ex3
:class: dropdown
```

Here is one solution.

**Part 2.** Both axes carry the factor $1/(1-\beta)$, because the consumer holds $h_t$ at a constant $h^*$ and both the loss and the bill are then geometric sums with ratio $\beta$, so the factor cancels from the ratio of the derivatives.

Differentiating with respect to $h$,

$$
\frac{d\,\text{loss}}{dh} = \frac{\beta}{1-\beta},
\qquad
\frac{d\,\text{nats}}{dh} = \frac{1}{2(1-\beta)}\Bigl( \frac{\mathcal{G}'(h)}{\mathcal{G}(h)} - \frac{1}{h} \Bigr) .
$$

The Euler equation {eq}`ipi_euler` rearranges to $\beta = \tfrac{\theta}{2}\bigl(1/h - \beta \mathcal{G}'/\mathcal{G}\bigr)$.

Substituting it into the ratio of the two derivatives gives the formula.

Because $0 < \mathcal{G}'(h)/\mathcal{G}(h) < 1/h$ and $\beta < 1$, the numerator exceeds the denominator and the frontier is steeper than $-\theta$.

**Parts 1 and 3.**

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The frontier between nats bought and loss borne
    name: fig-ipi-frontier
---
def frontier(θ):
    """Discounted nats bought and discounted plan-dependent loss."""
    h = h_star(θ)
    return 0.5 * np.log(G(h) / h) / (1 - β), β * h / (1 - β)


grid = np.linspace(0.004, 1.0, 500) * θ_star
nats, loss = np.array([frontier(θ) for θ in grid]).T
muth_loss = β * g_muth / (1 - β)

fig, ax = plt.subplots()
ax.plot(nats, loss, lw=2, color='C0')

for θ in (0.25 * θ_star, 0.7 * θ_star):
    n0, l0 = frontier(θ)
    span = np.array([-6.0, 6.0])
    ax.plot(n0 + span, l0 - θ * span, color='C3', linestyle='--', lw=1)
    ax.plot([n0], [l0], 'o', color='C3', ms=5)

ax.plot([0.0], [muth_loss], 's', color='k', ms=6)
ax.annotate('Muth', xy=(0.0, muth_loss), xytext=(0.8, muth_loss * 0.96))
ax.set_xlabel('discounted nats bought')
ax.set_ylabel('discounted loss from imprecision')
ax.set_xlim(-0.4, nats.max())
ax.set_ylim(0, muth_loss * 1.08)
plt.show()
```

```{code-cell} ipython3
def G_ratio(h):
    """𝒢'(h) / 𝒢(h)."""
    return σ2**2 / ((h + σ1**2) * (h + σ1**2 + σ2**2))


print("   θ/θ*      nats       loss      slope      formula        −θ     slope/(−θ)")
for r in (0.1, 0.2, 0.4, 0.6, 0.8, 0.95):
    θ = r * θ_star
    h = h_star(θ)
    n0, l0 = frontier(θ * (1 - 1e-7))
    n1, l1 = frontier(θ * (1 + 1e-7))
    slope = (l1 - l0) / (n1 - n0)
    predicted = -θ * (1/h - β * G_ratio(h)) / (1/h - G_ratio(h))
    n, l = frontier(θ)
    print(f"  {r:5.2f}  {n:8.4f}  {l:8.5f}  {slope:+.6f}  {predicted:+.6f}  "
          f"{-θ:+.6f}    {slope/(-θ):.4f}")
```

The formula matches the numerical slope to six digits.

The frontier runs between one and three per cent steeper than $-\theta$ over this range of prices.

The gap opens because precision bought today lowers tomorrow's prior variance and so lowers tomorrow's bill, which is the third term of the Euler equation {eq}`ipi_euler`.

The consumer therefore accepts a marginal rate of substitution between nats and current loss that exceeds the price he pays, and the gap closes as $\beta \to 1$ or as $\mathcal{G}'(h^*) \to 0$.

Muth's consumer sits at the top of the vertical axis, buying no nats and bearing $\beta g^{\mathrm{M}}/(1-\beta) = 0.668$.

The slope steepens as the price rises, so the frontier is convex: a consumer who already buys many nats cuts his loss by less with the next one.

A consumer facing $\theta \to 0$ runs off to the right, driving his loss to zero and buying without bound, because the frontier approaches the horizontal axis only as the nats he buys grow without limit.

```{solution-end}
```
