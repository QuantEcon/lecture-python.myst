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

(rational_inattention)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Rational Inattention and Endogenous Information

```{contents} Contents
:depth: 2
```

## Overview

An observer in {doc}`kalman` tracks a hidden state through a signal whose precision the modeler hands him.

{cite:t}`Sims2003` let the decision maker choose that precision and constrained how much information he could process.

He wanted to explain why decision makers respond to shocks slowly and partially, as aggregate consumption, prices, and investment do in the data, without assuming that they pay adjustment costs or form expectations badly.

A decision maker who cannot measure everything measures precisely the directions that carry most of his loss and leaves the rest noisy, so his actions respond to a shock only as his estimate of it improves.

{cite:t}`Turmuhambetova2005` wrote the choice as a control problem, proved that a separation property survives it, and computed the price the decision maker pays in units of Shannon's mutual information.

This lecture poses her problem, solves it, and reports its two answers.

The first answer tells the decision maker *how precisely* to measure the hidden state.

He drives the conditional variance of each payoff-relevant direction down to a level proportional to the price of information and inversely proportional to the loss that a unit of conditional variance in that direction inflicts through his action.

He measures a direction not at all when its prior variance already lies below that level.

The second answer tells him *what* to measure.

He whitens the state by its prior covariance $\Sigma$ and measures the eigenvectors of $\Sigma^{1/2} Q \Sigma^{1/2}$, where $Q$ measures the loss that a unit of conditional variance inflicts through his action.

Those eigenvectors are in general neither the eigenvectors of $\Sigma$ nor the eigenvectors of $Q$.

Both answers follow from the separation property that {cite:t}`Wonham1968` proved for linear-quadratic control problems with exogenous signals and that {cite:t}`Turmuhambetova2005` extended to problems in which the decision maker chooses the signal.

Separation makes the conditional mean and the conditional covariance of the hidden state sufficient for the decision maker's choices.

The conditional covariance then evolves without reference to the realized data, so the attention plan solves a deterministic control problem.

The lecture proceeds as follows.

*Three control problems* poses the full information, partial information, and endogenous information problems.

*Measuring the flow of information* prices a signal with Shannon's mutual information.

*The filter and the information bill* writes the recursions that the price applies to.

*Separation* states the property that makes the conditional mean and covariance sufficient.

*Signals and measurement errors* reads the choice of a signal as the choice of a measurement error.

*What imprecision costs* derives the loss that an imprecise estimate inflicts on a decision maker who faces a quadratic return.

*How precisely to measure* answers the first question, and *What to measure* answers the second.

*The frontier* traces the curve between information bought and loss borne.

*The dynamic problem* lets precision bought today lower tomorrow's prior covariance.

*Turmuhambetova's continuous-time rate* recovers her formulas as the period shrinks.

*Turmuhambetova's applications* reports her permanent income and portfolio results.

*Attention and robustness* compares her decision maker with the robust decision maker of {doc}`lq_robust_smoothing` and {doc}`robust_permanent_income`.

{doc}`inattentive_permanent_income` carries the apparatus into the permanent income model of {doc}`lq_permanent_income`, where the rank bound {eq}`ri_Q_rank` leaves the consumer one number to buy and a closed-form price at which he stops buying it.

### Information as a priced good

{doc}`information_projections` shows that mutual information is the KL divergence of a joint distribution from the product of its marginals, and so is the value of an m-projection.

{cite:t}`Sims2003` and {cite:t}`Turmuhambetova2005` charge the decision maker that divergence.

The decision maker therefore buys divergence and must decide which directions of the state space to spend it on.

{doc}`information_projections` prices mutual information the same way, in its entropy-regularized transport problem, where a dispatcher pays a price per nat of information that the destination of a unit carries about its origin.

There the decision maker chooses a joint distribution of origins and destinations.

{doc}`ramsey_projection` computes an m-projection of the same kind for an econometric problem, projecting the distribution that a stochastic growth model implies for growth rates onto a five-parameter family of Gaussian distributions.

That projection sits at a boundary of the family, where the first-order condition in one parameter becomes an inequality, as {eq}`ri_general` does in the directions that the decision maker here leaves unmeasured.

### Related lectures

This lecture uses the filtering recursions of {doc}`kalman` and {doc}`kalman_2` and the quadratic loss functions of {doc}`lqcontrol`.

{doc}`divergence_measures` describes the KL divergence that measures the price.

{doc}`gallant_tauchen` asks which features of a data set an econometrician should match when he cannot write down a likelihood.

His moment conditions are the negative gradient of a KL divergence, and he weights them by the inverse of their own covariance, where the decision maker here weights $Q$ by the prior covariance $\Sigma$ before he ranks directions.

The two weightings answer different problems and share no theorem, but both measure a sensitivity in units that the statistical problem supplies rather than in the model's own coordinates.

{doc}`blackwell_kihlstrom` orders statistical experiments and shows that the expected fall in the entropy of a Bayesian's posterior equals the mutual information between signal and state.

Its experiments have finitely many outcomes; the decision maker here picks a Gaussian one, which {eq}`ri_gauss_mi` prices.

{doc}`pricing_information` takes the other side of the transaction: a monopolist who owns the data designs the experiments she sells and sets their prices, while the decision maker here faces a price $\theta$ that the modeler fixes.

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize
```

## Three control problems

{cite:t}`Turmuhambetova2005` poses three problems in continuous time.

We pose them in discrete time, because {doc}`kalman` and {doc}`lqcontrol` work in discrete time, and we recover her continuous-time formulas in a later section.

A hidden state $z_t \in \mathbb{R}^n$ evolves as

```{math}
:label: ri_state

z_{t+1} = A z_t + C w_{t+1}, \qquad w_{t+1} \sim \mathcal{N}(0, I_k) ,
```

with $z_0 \sim \mathcal{N}(\bar z_0, \Sigma_0)$, where $\bar z_0$ is the prior mean and $\Sigma_0$ the prior covariance.

The eigenvalues of $A$ determine the persistence of $z$; the matrix $C$ describes how the $k$-dimensional shocks $w_{t+1}$ impinge on $z$ at time $t+1$.

A decision maker chooses actions $u_t$ and receives the discounted return $E \sum_{t \geq 0} \beta^t U(u_t, z_t)$.

In the **full information problem** he observes $z_t$ before choosing $u_t$.

In the **partial information problem** he observes a signal

$$
s_t = D z_t + \varepsilon_t , \qquad \varepsilon_t \sim \mathcal{N}(0, \Sigma_{ss}) ,
$$

whose matrix $D$ and noise covariance $\Sigma_{ss}$ the modeler fixes.

In the **endogenous information problem** he observes an additional signal

```{math}
:label: ri_signal

y_t = G_t z_t + v_t , \qquad v_t \sim \mathcal{N}(0, I_m) ,
```

and he chooses the matrix $G_t$.

The rows of $G_t$ name the linear combinations of $z_t$ that the decision maker measures, and the scale of each row sets how precisely he measures it.

He pays a price $\theta > 0$ per unit of information that $y_t$ carries about $z_t$.

{cite:t}`Sims2003` constrains the decision maker's capacity instead of charging him, and {ref}`ri_ex_capacity` shows that $\theta$ is the multiplier on a capacity constraint in the one-period problem.

His problem is

```{math}
:label: ri_problem

\max_{\{u_t, G_t\}} E \sum_{t \geq 0} \beta^t \bigl[ U(u_t, z_t) - \theta \, \mathcal{I}_t \bigr] ,
```

where $\mathcal{I}_t$ is the information that $y_t$ delivers about $z_t$ beyond what the decision maker already has, defined in the next section.

The three problems bound the decision maker's welfare from above and below: the full information problem gives him more than he can buy, the partial information problem gives him only what the modeler hands him, and the endogenous information problem places him between the two at a position that $\theta$ selects.

{cite:t}`Turmuhambetova2005` restricts the decision maker to Gaussian channels, and so do we.

The optimal channel among all channels depends on the form of $U$, and {cite:t}`Turmuhambetova2005` does not construct it.

## Measuring the flow of information

{cite:t}`shannon1948mathematical` measured the uncertainty in a random vector $Z$ with density $p$ by its entropy $H(Z) = -E[\log p(Z)]$ and the information that $Y$ carries about $Z$ by

```{math}
:label: ri_mutual

I(Z; Y) = H(Z) - H(Z \mid Y) .
```

{doc}`information_projections` writes the same quantity as a KL divergence,

$$
I(Z; Y) = D\bigl( p_{Z,Y} \, \| \, p_Z \, p_Y \bigr) ,
$$

the divergence of the joint distribution of $(Z,Y)$ from the product of its marginals, which is the divergence attained by the m-projection of $p_{Z,Y}$ onto the family of distributions that make $Z$ and $Y$ independent.

A channel of capacity $\kappa = \max I(Z;Y)$ transmits a source of entropy rate $H < \kappa$ with arbitrarily small error frequency, and no coding achieves $H(Z \mid Y) < H - \kappa$.

Shannon's coding theorem makes mutual information the rate at which a physical channel can carry a source.

No other measure of statistical dependence bounds what a physical channel can carry.

For jointly normal $Z$ and $Y$,

```{math}
:label: ri_gauss_mi

I(Z;Y) = \tfrac{1}{2} \bigl( \log \det \operatorname{Var}(Z) - \log \det \operatorname{Var}(Z \mid Y) \bigr) .
```

The volume of the covariance ellipsoid of $Z$ is proportional to $\sqrt{\det \operatorname{Var}(Z)}$, so the decision maker pays the logarithm of the factor by which the signal shrinks that volume.

## The filter and the information bill

Write $\mathcal{F}_t$ for what the decision maker has seen through date $t$, the date-$t$ signals included.

Write $\Sigma_t = \operatorname{Var}(z_t \mid \mathcal{F}_{t-1})$ for the covariance of the hidden state before he sees the date-$t$ signals and $\hat\Sigma_t = \operatorname{Var}(z_t \mid \mathcal{F}_t)$ for the covariance after he sees them.

Bayes's rule for jointly normal vectors adds the precision that each conditionally independent signal contributes to the precision of the prior.

Writing $K_t = G_t^\top G_t$ for the precision that the endogenous signal contributes,

```{math}
:label: ri_filter_post

\hat\Sigma_t^{-1} = \Sigma_t^{-1} + D^\top \Sigma_{ss}^{-1} D + K_t ,
```

and the state recursion {eq}`ri_state` carries the covariance forward,

```{math}
:label: ri_filter_pred

\Sigma_{t+1} = A \hat\Sigma_t A^\top + C C^\top .
```

Equations {eq}`ri_filter_post` and {eq}`ri_filter_pred` are the Kalman recursions of {doc}`kalman`, with $K_t$ chosen rather than given.

{doc}`kalman` writes the updating step with a gain matrix instead of with precisions, and the Woodbury identity turns its form into {eq}`ri_filter_post`.

We set $D = 0$ in what follows, so that the endogenous signal is the decision maker's only source of information.

The decision maker's choice enters only through $K_t$, and $K_t = G_t^\top G_t$ is positive semidefinite of rank at most $m$.

Letting him choose the number of rows $m$ of $G_t$ makes the attainable posteriors exactly the $\hat\Sigma_t$ that satisfy $0 \prec \hat\Sigma_t \preceq \Sigma_t$.

Substituting {eq}`ri_filter_post` into {eq}`ri_gauss_mi` prices the signal,

```{math}
:label: ri_bill

\mathcal{I}_t = \tfrac{1}{2} \log \det \bigl( I + \Sigma_t K_t \bigr)
= \tfrac{1}{2} \bigl( \log \det \Sigma_t - \log \det \hat\Sigma_t \bigr) .
```

We call $\theta \mathcal{I}_t$ the information bill.

A decision maker who also sees an exogenous signal pays {eq}`ri_bill` with $\Sigma_t$ replaced by the posterior that the exogenous signal alone delivers.

Natural logarithms put $\mathcal{I}_t$ in nats, and $\log 2$ nats make one bit.

{cite:t}`Sims2003` quotes capacities in bits.

Three expressions for the bill agree.

```{code-cell} ipython3
rng = np.random.default_rng(0)
n, m = 3, 2
root = rng.normal(size=(n, n))
Σ = root @ root.T + 0.3 * np.eye(n)
G = rng.normal(size=(m, n))
K = G.T @ G

Σ_hat = np.linalg.inv(np.linalg.inv(Σ) + K)

print(f"from the two determinants  {0.5 * (np.linalg.slogdet(Σ)[1] - np.linalg.slogdet(Σ_hat)[1]):.10f}")
print(f"as log det(I + Σ K)       {0.5 * np.linalg.slogdet(np.eye(n) + Σ @ K)[1]:.10f}")
print(f"as log det(I + G Σ G')    {0.5 * np.linalg.slogdet(np.eye(m) + G @ Σ @ G.T)[1]:.10f}")
```

The third expression is $m \times m$ rather than $n \times n$, which matters when the decision maker measures few combinations of a long state vector.

## Separation

{cite:t}`Wonham1968` proved that a decision maker who faces an exogenous linear Gaussian signal and a quadratic return can restrict attention to controls that depend on the conditional mean of the hidden state.

A decision maker who chooses his own signal threatens that conclusion, because his choice of $G_t$ changes the information he will have, and he might use the choice to manufacture a filtration that a mean and a covariance fail to summarize.

{cite:t}`Turmuhambetova2005` proved that he gains nothing by doing so.

Her Theorem 5.8 states that the supremum over controls adapted to the observed history equals the supremum over controls adapted to the observed state, the exogenous signal, and the filtered mean $\hat z_t$, and her proof follows {cite:t}`MillerRunggaldier1997`.

Setting $D = 0$ leaves $(\hat z_t, \hat\Sigma_t)$.

The proof inverts the filter: from the recursions for $\hat z$ and for the observed state she recovers the innovations, so the two filtrations coincide.

{doc}`kalman_2` constructs an innovations representation and {doc}`kalman_filter_var` derives one.

Her theorem requires a positive definite initial conditional covariance, which keeps the inversion well defined.

She requires the state to evolve linearly in $z$, the covariance of its shocks not to depend on $z$, and the conditional distribution of $z$ to be Gaussian.

She does not require $U$ to be quadratic, and in her applications it is not.

The posterior covariance $\hat\Sigma_t$ enters the decision maker's problem as a state, and the recursions {eq}`ri_filter_post` and {eq}`ri_filter_pred` move it without reference to the realized signals.

The attention plan therefore solves a deterministic control problem in the covariance matrix.

## Signals and measurement errors

{cite:t}`Turmuhambetova2005` gives her problem a second reading, in her Section 6.

Let the decision maker observe $\tilde y_t = z_t + \tilde v_t$ with $\tilde v_t \sim \mathcal{N}(0, \Sigma_{yy})$, and let him choose the covariance $\Sigma_{yy}$ of his own measurement error.

The two problems coincide under

```{math}
:label: ri_equivalence

\Sigma_{yy}^{-1} = G_t^\top G_t = K_t .
```

A decision maker who buys capacity and a decision maker who buys accurate instruments solve the same problem.

The second reading connects the problem to {doc}`kalman` directly: the decision maker runs a Kalman filter whose signal-to-noise ratio he selects, and he pays for the selection.

A singular $K_t$ of rank $r < n$ corresponds to a measurement error with infinite variance in $n - r$ directions, which is to say that the decision maker ignores those directions entirely.

(ri_cost)=
## What imprecision costs

Separation lets us study the attention plan without carrying the action $u_t$ along, once we know what imprecision costs.

Let the return be quadratic, $U(u_t, z_t) = -(z_t^\top R z_t + u_t^\top H u_t)$ with $R \succeq 0$ and $H \succ 0$, and let the action move the state,

```{math}
:label: ri_lq_state

z_{t+1} = A z_t + B u_t + C w_{t+1} .
```

We write $H$ for the matrix that {doc}`lqcontrol` calls $Q$, because $Q$ here denotes the weight that {eq}`ri_decomposition` puts on the conditional covariance, and Shannon's entropy $H(\cdot)$ carries an argument where this $H$ does not.

Let $P$ solve the Riccati equation of {doc}`lqcontrol`,

```{math}
:label: ri_riccati

P = R + \beta A^\top P A - \beta^2 A^\top P B (H + \beta B^\top P B)^{-1} B^\top P A ,
```

and let $F = \beta (H + \beta B^\top P B)^{-1} B^\top P A$ be the feedback matrix that $P$ delivers.

Maximizing $U$ is minimizing the loss $z_t^\top R z_t + u_t^\top H u_t$, and we work with the loss from here on.

A decision maker who observes $z_t$ sets $u_t = -F z_t$ and bears the expected loss

```{math}
:label: ri_full_info

L_{\text{full}} = \bar z_0^\top P \bar z_0 + \operatorname{tr}(P \Sigma_0) + \frac{\beta}{1 - \beta} \operatorname{tr}(P C C^\top) ,
```

where the expectation runs over the date-zero prior $z_0 \sim \mathcal{N}(\bar z_0, \Sigma_0)$, and where {doc}`lqcontrol` derives the last term as the price of the shocks $C w_{t+1}$.

A decision maker who observes only his own signals sets $u_t = -F \hat z_t$ and bears

```{math}
:label: ri_decomposition

L_{\text{full}} + \sum_{t \geq 0} \beta^t \operatorname{tr}(Q \hat\Sigma_t) ,
\qquad
Q = R + \beta A^\top P A - P .
```

Separation, not certainty equivalence, licenses $u_t = -F \hat z_t$.

{cite:t}`Wonham1968` leaves $F$ unchanged and replaces $z_t$ by its conditional mean, while {doc}`lqcontrol` reserves the term certainty equivalence for a different property, that $F$ does not depend on $C$.

The term $L_{\text{full}}$ does not involve the attention plan, so $\operatorname{tr}(Q \hat\Sigma_t)$ is the entire price of imprecision.

The sum converges when $\beta \rho(A)^2 < 1$, which a decision maker who buys little precision needs, because $\Sigma_t$ then grows like $A^t \Sigma_0 (A^\top)^t$.

Four steps deliver {eq}`ri_decomposition`.

First, write $e_t = z_t - \hat z_t$ for the filtering error.

Because $\hat z_t$ is a conditional expectation, $e_t$ is orthogonal to every function of $\mathcal{F}_t$ and in particular to $\hat z_t$, so $E[z_t^\top R z_t] = E[\hat z_t^\top R \hat z_t] + \operatorname{tr}(R \hat\Sigma_t)$.

The same orthogonality splits the loss at every date into a part that the decision maker's own estimate carries and a part that his error carries.

Second, the filtered mean follows $\hat z_{t+1} = (A - BF) \hat z_t + \eta_{t+1}$, where $\eta_{t+1}$ is the news that the date-$(t+1)$ signal delivers.

The law of total variance, $\Sigma_{t+1} = \hat\Sigma_{t+1} + \operatorname{Var}(\hat z_{t+1} \mid \mathcal{F}_t)$, gives $\eta_{t+1}$ the covariance $\Sigma_{t+1} - \hat\Sigma_{t+1}$.

The same identity at date zero gives $\hat z_0$ the mean $\bar z_0$ and the variance $\Sigma_0 - \hat\Sigma_0$.

Third, the problem in $\hat z$ carries the same $A$, $B$, $R$, and $H$ as the full-information problem, so $F$ solves it too and its value is

$$
\bar z_0^\top P \bar z_0 + \operatorname{tr}\bigl(P (\Sigma_0 - \hat\Sigma_0)\bigr)
+ \sum_{t \geq 0} \beta^{t+1} \operatorname{tr}\bigl(P (\Sigma_{t+1} - \hat\Sigma_{t+1})\bigr) .
$$

Fourth, add $\sum_t \beta^t \operatorname{tr}(R \hat\Sigma_t)$ from the first step.

The terms in $P$ telescope: $-\operatorname{tr}(P \hat\Sigma_0) - \sum_{t \geq 0} \beta^{t+1} \operatorname{tr}(P \hat\Sigma_{t+1})$ collects into $-\sum_{t \geq 0} \beta^t \operatorname{tr}(P \hat\Sigma_t)$.

Substituting $\Sigma_{t+1} = A \hat\Sigma_t A^\top + C C^\top$ turns $\sum_{t \geq 0}\beta^{t+1}\operatorname{tr}(P\Sigma_{t+1})$ into $\sum_{t \geq 0}\beta^{t+1}\operatorname{tr}(A^\top PA\,\hat\Sigma_t)$ plus the geometric sum $\tfrac{\beta}{1-\beta}\operatorname{tr}(PCC^\top)$.

The coefficient on $\hat\Sigma_t$ is then $R - P + \beta A^\top P A$, which is $Q$.

The Riccati equation {eq}`ri_riccati` writes that coefficient two more ways,

```{math}
:label: ri_Q

Q = \beta^2 A^\top P B (H + \beta B^\top P B)^{-1} B^\top P A = \beta A^\top P B F ,
```

so $Q \succeq 0$ without further assumption.

Substituting $A^\top P B = \beta^{-1} F^\top(H + \beta B^\top P B)$ into {eq}`ri_Q` writes it a third way,

```{math}
:label: ri_Q_rank

Q = F^\top (H + \beta B^\top P B) F ,
```

which bounds the rank of $Q$ by the number of controls, because $H + \beta B^\top PB$ is positive definite and carries the dimension of $u_t$.

A decision maker with $m$ controls therefore buys information about at most $m$ linear combinations of the state, however large $n$ is, and those combinations are the rows of his own decision rule.

{doc}`inattentive_permanent_income` works out the case $m = 1$, where the single combination he buys is his own wealth.

$Q$ vanishes when $B = 0$.

A decision maker who cannot act on what he learns buys no information, however uncertain he is about $z_t$.

$Q$ therefore weights a direction of the state by the loss that a unit of conditional variance in it inflicts through the action, and not by the weight that $R$ gives it.

```{code-cell} ipython3
def riccati(A, B, R, H, β, tol=1e-15, max_iter=200_000):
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

rng = np.random.default_rng(7)
A_lq = rng.normal(size=(3, 3)) * 0.4 + np.diag([0.8, 0.5, 0.9])
B_lq = rng.normal(size=(3, 2)) * 0.6
C_lq = rng.normal(size=(3, 2)) * 0.5
R_lq, H_lq, β_lq = np.diag([1.0, 2.0, 0.5]), np.eye(2) * 0.7, 0.95

P_lq, F_lq = riccati(A_lq, B_lq, R_lq, H_lq, β_lq)
Q_lq = R_lq + β_lq * A_lq.T @ P_lq @ A_lq - P_lq
S_lq = H_lq + β_lq * B_lq.T @ P_lq @ B_lq

print(f"eigenvalues of Q: {np.round(np.linalg.eigvalsh(Q_lq), 6)}")
print(f"Q equals β A'PB F:           "
      f"{np.allclose(Q_lq, β_lq * A_lq.T @ P_lq @ B_lq @ F_lq)}")
print(f"Q equals β² A'PB S^(-1) B'PA: "
      f"{np.allclose(Q_lq, β_lq**2 * A_lq.T @ P_lq @ B_lq @ np.linalg.solve(S_lq, B_lq.T @ P_lq @ A_lq))}")
```

Setting $B = 0$ confirms it.

```{code-cell} ipython3
P_0, _ = riccati(A_lq, np.zeros((3, 1)), R_lq, np.array([[1.0]]), β_lq)
Q_0 = R_lq + β_lq * A_lq.T @ P_0 @ A_lq - P_0
print(f"with B = 0, the largest entry of Q is {np.max(np.abs(Q_0)):.2e}")
```

Propagating the mean and variance of $\hat z_t$ checks the telescoping of the third and fourth steps.

The check takes the first two steps for granted, because it computes the loss from $\operatorname{tr}(R \hat\Sigma_t)$ and from $\Sigma_{t+1} - \hat\Sigma_{t+1}$ rather than from the joint distribution of $z_t$ and $\hat z_t$.

```{code-cell} ipython3
def covariance_path(K, Σ_0, A, C, T):
    """Prior and posterior covariances under a constant precision K."""
    Σ, priors, posts = Σ_0.copy(), [], []
    for _ in range(T):
        priors.append(Σ)
        Σ_hat = np.linalg.inv(np.linalg.inv(Σ) + K)
        posts.append(Σ_hat)
        Σ = A @ Σ_hat @ A.T + C @ C.T
    return priors, posts

def exact_loss(K, Σ_0, zbar_0, A, B, C, R, H, β, F, T=3000):
    """Discounted loss under the policy u = -F ẑ, from first and second moments."""
    priors, posts = covariance_path(K, Σ_0, A, C, T)
    ABF, m, V, loss = A - B @ F, zbar_0.copy(), priors[0] - posts[0], 0.0
    for t in range(T - 1):
        loss += β**t * (m @ R @ m + np.trace(R @ (V + posts[t]))
                        + (F @ m) @ H @ (F @ m) + np.trace(F.T @ H @ F @ V))
        m = ABF @ m
        V = ABF @ V @ ABF.T + (priors[t + 1] - posts[t + 1])
        if β**t < 1e-14:
            break
    return loss

def decomposed_loss(K, Σ_0, zbar_0, A, C, β, P, Q, T=3000):
    """The full-information loss and the loss from imprecision."""
    _, posts = covariance_path(K, Σ_0, A, C, T)
    full = zbar_0 @ P @ zbar_0 + np.trace(P @ Σ_0) + β / (1 - β) * np.trace(P @ C @ C.T)
    return full, sum(β**t * np.trace(Q @ posts[t]) for t in range(T))

Σ_0 = np.eye(3) * 1.5
zbar_0 = np.array([1.0, -2.0, 0.5])     # a prior mean away from the origin
G_lq = rng.normal(size=(2, 3)) * 0.8

print(f"{'attention plan':<20}{'exact loss':>13}{'full info':>12}{'imprecision':>13}{'sum':>13}")
for name, K_try in (("K = G'G, rank two", G_lq.T @ G_lq),
                    ("K = 0", np.zeros((3, 3))),
                    ("K = 50 I", np.eye(3) * 50.0)):
    e = exact_loss(K_try, Σ_0, zbar_0, A_lq, B_lq, C_lq, R_lq, H_lq, β_lq, F_lq)
    f, a = decomposed_loss(K_try, Σ_0, zbar_0, A_lq, C_lq, β_lq, P_lq, Q_lq)
    print(f"{name:<20}{e:>13.6f}{f:>12.6f}{a:>13.6f}{f + a:>13.6f}")

print(f"\nthe prior mean contributes zbar_0' P zbar_0 = {zbar_0 @ P_lq @ zbar_0:.6f} to every row")
```

The three sums reproduce the three exact losses.

## How precisely to measure

The one-period problem that {eq}`ri_decomposition` poses is

```{math}
:label: ri_static

\min_{K \succeq 0} \ \operatorname{tr}\bigl(Q (\Sigma^{-1} + K)^{-1}\bigr) + \tfrac{\theta}{2} \log \det (I + \Sigma K) .
```

Take $\Sigma = \operatorname{diag}(\sigma_1^2, \ldots, \sigma_n^2)$ and $Q = \operatorname{diag}(q_1, \ldots, q_n)$, and let the decision maker spend $r_i$ nats on direction $i$.

By {eq}`ri_bill`, spending $r_i$ nats shrinks the conditional variance to $\hat\sigma_i^2 = \sigma_i^2 e^{-2 r_i}$, and {eq}`ri_static` becomes

$$
\min_{r \geq 0} \ \sum_i q_i \sigma_i^2 e^{-2 r_i} + \theta \sum_i r_i .
$$

The first-order condition in $r_i$ is $-2 q_i \sigma_i^2 e^{-2 r_i} + \theta = 0$, so

```{math}
:label: ri_waterfill

\hat\sigma_i^2 = \min\Bigl( \sigma_i^2, \ \frac{\theta}{2 q_i} \Bigr) ,
\qquad
r_i = \max\Bigl( 0, \ \tfrac{1}{2} \log \frac{2 q_i \sigma_i^2}{\theta} \Bigr) .
```

The decision maker equalizes $q_i \hat\sigma_i^2$ at $\theta/2$ across the directions he measures.

He measures direction $i$ not at all when $2 q_i \sigma_i^2 \leq \theta$.

Rate-distortion theory calls {eq}`ri_waterfill` reverse water-filling, and {cite:t}`CoverThomas2006` derive it for a Gaussian source under a mean-squared-error criterion.

Rational inattention adds the weights $q_i$.

The decision maker equalizes conditional variance measured in units of loss rather than conditional variance itself.

```{code-cell} ipython3
def water_fill(σ2, q, θ):
    """Posterior variances and nats spent, from the reverse water-filling rule."""
    σ2, q = np.asarray(σ2, dtype=float), np.asarray(q, dtype=float)
    post = np.minimum(σ2, θ / (2 * q))
    return post, 0.5 * np.log(σ2 / post)

σ2 = np.array([4.0, 1.0, 0.5, 0.2])
q = np.array([1.0, 3.0, 0.4, 2.0])
θ = 1.0

post, r = water_fill(σ2, q, θ)
for i in range(len(σ2)):
    print(f"direction {i}:  prior {σ2[i]:.3f}   weight {q[i]:.1f}   "
          f"nats {r[i]:.4f}   posterior {post[i]:.4f}   q*posterior {q[i]*post[i]:.4f}")
```

The decision maker ignores directions 2 and 3, and the product $q_i \hat\sigma_i^2$ is $0.5$ wherever he measures.

A general-purpose optimizer applied to {eq}`ri_static` reproduces the rule.

```{code-cell} ipython3
def static_loss(r, σ2, q, θ):
    return np.sum(q * σ2 * np.exp(-2 * np.asarray(r))) + θ * np.sum(r)

res = minimize(static_loss, np.full(len(σ2), 0.1), args=(σ2, q, θ),
               bounds=[(0, None)] * len(σ2), tol=1e-14)
print(f"rule      nats {np.round(r, 6)}   loss {static_loss(r, σ2, q, θ):.10f}")
print(f"optimizer nats {np.round(res.x, 6)}   loss {res.fun:.10f}")
```

Direction 0 has the largest prior variance and direction 1 the largest weight, and both receive attention.

Direction 3 has a larger weight than direction 0 and receives none, because its prior variance is already small enough that $2 q_3 \sigma_3^2 = 0.8$ falls below $\theta = 1$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Attention and the price of information
    name: fig-ri-waterfill
---
θ_grid = np.linspace(0.02, 6.0, 400)
nats = np.array([water_fill(σ2, q, t)[1] for t in θ_grid])
posts = np.array([water_fill(σ2, q, t)[0] for t in θ_grid])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for i in range(len(σ2)):
    lab = rf"$\sigma^2={σ2[i]}$, $q={q[i]}$"
    axes[0].plot(θ_grid, nats[:, i], lw=2, label=lab)
    axes[1].plot(θ_grid, posts[:, i], lw=2, label=lab)
axes[0].set_xlabel(r"price of information $\theta$")
axes[0].set_ylabel("nats spent")
axes[1].set_xlabel(r"price of information $\theta$")
axes[1].set_ylabel("conditional variance")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

{numref}`fig-ri-waterfill` shows each direction leaving the decision maker's attention at the price $\theta = 2 q_i \sigma_i^2$, above which its conditional variance rests at its prior value.

(ri_directions)=
## What to measure

Nothing requires $Q$ and $\Sigma$ to be diagonal in the same coordinates, and when they are not, the decision maker measures linear combinations of the components of $z$.

Let $\Sigma^{1/2}$ be the symmetric square root of $\Sigma$ and let

```{math}
:label: ri_whitened

\tilde Q = \Sigma^{1/2} Q \Sigma^{1/2} = U \Lambda U^\top , \qquad \Lambda = \operatorname{diag}(\lambda_1, \ldots, \lambda_n) ,
```

be its eigendecomposition.

Writing $\Pi = \Sigma^{-1/2} \hat\Sigma \, \Sigma^{-1/2}$ for the whitened posterior, which satisfies $0 \prec \Pi \preceq I$, the problem {eq}`ri_static` becomes

$$
\min_{0 \prec \Pi \preceq I} \ \operatorname{tr}(\tilde Q \Pi) - \tfrac{\theta}{2} \log \det \Pi .
$$

We write $\Pi$ rather than $P$, because $P$ already solves the Riccati equation {eq}`ri_riccati`.

The objective is convex in $\Pi$, and its gradient is $\tilde Q - \tfrac{\theta}{2} \Pi^{-1}$.

Setting the gradient to zero gives $\Pi = \tfrac{\theta}{2} \tilde Q^{-1}$, the matrix version of the scalar rule $\hat\sigma_i^2 = \theta / 2 q_i$.

The constraint $\Pi \preceq I$ binds in the directions where $\tfrac{\theta}{2\lambda_i}$ exceeds one, and its multiplier there drives the eigenvalue of $\Pi$ to one, so

```{math}
:label: ri_general

\Pi^* = U \operatorname{diag}\bigl( \min(1, \theta / 2\lambda_i) \bigr) U^\top ,
\qquad
\hat\Sigma^* = \Sigma^{1/2} \Pi^* \Sigma^{1/2} ,
\qquad
K^* = \Sigma^{-1/2} \bigl( (\Pi^*)^{-1} - I \bigr) \Sigma^{-1/2} .
```

Write $\zeta = \Sigma^{-1/2} z$ for the whitened state, whose prior covariance is $I$ and whose loss matrix is $\tilde Q$.

The decision maker measures the eigenvectors of $\tilde Q$ in the whitened coordinates and spends $\max(0, \tfrac{1}{2}\log(2\lambda_i/\theta))$ nats on the $i$th of them.

Collecting the rank-one terms of $K^*$ gives

```{math}
:label: ri_rows

K^* = \sum_i d_i \, (\Sigma^{-1/2} u_i) (\Sigma^{-1/2} u_i)^\top ,
\qquad
d_i = \max\Bigl( 0, \ \frac{2 \lambda_i}{\theta} - 1 \Bigr) ,
```

so the decision maker observes $\sqrt{d_i} \, (\Sigma^{-1/2} u_i)^\top z$ for each $i$ with $d_i > 0$, and the rows of $G^*$ are those vectors.

Only $K$ enters {eq}`ri_filter_post` and {eq}`ri_bill`, so the problem pins down $K^*$ and leaves $G^*$ free up to an orthogonal transformation of its rows.

Equation {eq}`ri_rows` picks the factorization that diagonalizes the precision in the whitened coordinates, and distinct eigenvalues $\lambda_i$ make that factorization unique up to signs.

The rank of $K^*$ is the number of directions with $2\lambda_i > \theta$, and we let $m$ in {eq}`ri_signal` be large enough to supply that many rows.

He measures neither the principal components of the state, which are the eigenvectors of $\Sigma$, nor the directions that his loss function weights most heavily, which are the eigenvectors of $Q$.

The matrix $\tilde Q$ combines the two: its eigenvalue $\lambda_i$ reports how much loss a direction carries after the prior covariance has scaled it.

```{code-cell} ipython3
def attention(Σ, Q, θ):
    """Solve the static problem.

    Returns the posterior covariance, the chosen precision K, the nats spent on
    each direction, the eigenvalues of Σ^(1/2) Q Σ^(1/2), and the measured
    combinations Σ^(-1/2) U as columns.
    """
    w, V = np.linalg.eigh(Σ)
    Σ_h = V @ np.diag(np.sqrt(w)) @ V.T
    Σ_mh = V @ np.diag(1 / np.sqrt(w)) @ V.T
    λ, U = np.linalg.eigh(Σ_h @ Q @ Σ_h)
    λ = np.maximum(λ, 0.0)              # eigenvalues of a positive semidefinite matrix
    measured = 2 * λ > θ                # the directions that earn any attention
    safe = np.where(measured, λ, 1.0)
    p = np.where(measured, θ / (2 * safe), 1.0)
    nats = np.where(measured, 0.5 * np.log(2 * safe / θ), 0.0)
    Π = U @ np.diag(p) @ U.T
    Σ_hat = Σ_h @ Π @ Σ_h
    K = Σ_mh @ (U @ np.diag(1 / p - 1) @ U.T) @ Σ_mh
    return Σ_hat, K, nats, λ, Σ_mh @ U       # columns are the measured combinations
```

A three-dimensional example compares the rule with a direct minimization over precision matrices.

```{code-cell} ipython3
rng = np.random.default_rng(5)
root_Q = rng.normal(size=(3, 3))
Q = root_Q @ root_Q.T
root_Σ = rng.normal(size=(3, 3))
Σ = root_Σ @ root_Σ.T + 0.5 * np.eye(3)
θ = 0.8

Σ_hat, K, nats, λ, dirs = attention(Σ, Q, θ)
rule_value = np.trace(Q @ Σ_hat) + 0.5 * θ * np.linalg.slogdet(np.eye(3) + Σ @ K)[1]

def value_of_factor(x):
    "Objective at K = L L', with L lower triangular read from x."
    L = np.zeros((3, 3))
    L[np.tril_indices(3)] = x
    K_try = L @ L.T
    post = np.linalg.inv(np.linalg.inv(Σ) + K_try)
    return np.trace(Q @ post) + 0.5 * θ * np.linalg.slogdet(np.eye(3) + Σ @ K_try)[1]

best = min((minimize(value_of_factor, rng.normal(size=6) * 0.7,
                     method="L-BFGS-B", tol=1e-14).fun for _ in range(30)))
print(f"eigenvalues of Σ^(1/2) Q Σ^(1/2): {np.round(λ, 5)}")
print(f"nats on each direction:           {np.round(nats, 5)}")
print(f"value from the rule {rule_value:.10f}")
print(f"value from search   {best:.10f}")
```

The decision maker spends nothing on the direction whose eigenvalue falls below $\theta/2 = 0.4$, and the rank of $K^*$ falls to two.

The combinations he measures are the columns of $\Sigma^{-1/2} U$, which are orthogonal in the whitened coordinates but not in the coordinates of $z$.

{ref}`ri_ex_directions` works out the two cases in which they reduce to the eigenvectors of $\Sigma$ or of $Q$, and {ref}`ri_ex_coordinates` prices the restriction to the coordinates of $z$ themselves.

```{code-cell} ipython3
unit = dirs / np.linalg.norm(dirs, axis=0)
print("measured combinations (columns), normalized:")
print(np.round(unit, 4))
print(f"\ntheir Gram matrix:\n{np.round(unit.T @ unit, 4)}")
print(f"\nrank of the chosen precision matrix: {np.linalg.matrix_rank(K, tol=1e-8)}")

d = np.maximum(0.0, 2 * λ / θ - 1)
K_rows = sum(d[i] * np.outer(dirs[:, i], dirs[:, i]) for i in range(3))
print(f"K rebuilt from its rank-one terms matches: {np.allclose(K, K_rows)}")
```

## The frontier

Varying $\theta$ traces a frontier between the nats the decision maker buys and the loss he bears.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Information bought against loss borne
    name: fig-ri-frontier
---
θ_f = np.exp(np.linspace(np.log(0.02), np.log(20.0), 500))
rows = [water_fill(σ2, q, t) for t in θ_f]
nats_tot = np.array([r[1].sum() for r in rows])
loss_tot = np.array([(q * r[0]).sum() for r in rows])

fig, ax = plt.subplots()
ax.plot(nats_tot, loss_tot, lw=2)
for t in (0.2, 1.0, 4.0):
    post_t, r_t = water_fill(σ2, q, t)
    ax.plot(r_t.sum(), (q * post_t).sum(), "o", ms=7)
    ax.annotate(rf"$\theta={t}$", (r_t.sum(), (q * post_t).sum()),
                textcoords="offset points", xytext=(8, 6))
ax.set_xlabel("nats bought")
ax.set_ylabel(r"loss $\operatorname{tr}(Q \hat\Sigma)$")
plt.tight_layout()
plt.show()
```

{numref}`fig-ri-frontier` draws it, and rate-distortion theory calls it the rate-distortion function.

{doc}`information_projections` traces the same curve for its entropy-regularized transport problem, where a dispatcher who pays a price per nat faces a convex frontier between expected shipping cost and the mutual information of his plan, with slope the negative of that price.

{doc}`blackwell_kihlstrom` describes the information bottleneck, which trades one mutual information against another, the information a representation carries about an input against the information it carries about a target, so its vertical axis measures information rather than loss.

The frontier falls with slope $-\theta$ at the allocation that the price $\theta$ selects.

Both $\sum_i r_i$ and $\sum_i q_i \hat\sigma_i^2$ move with $\theta$ only through the directions the decision maker measures, and {eq}`ri_waterfill` gives each measured direction $\partial (q_i \hat\sigma_i^2) / \partial\theta = 1/2$ and $\partial r_i / \partial\theta = -1/(2\theta)$.

```{code-cell} ipython3
h = 1e-6
total_loss = lambda t: (q * water_fill(σ2, q, t)[0]).sum()
total_nats = lambda t: water_fill(σ2, q, t)[1].sum()

print(f"{'θ':>7}{'nats':>9}{'loss':>9}{'slope':>11}{'-θ':>9}")
for t in (0.3, 0.9, 1.0, 2.5):
    slope = (total_loss(t + h) - total_loss(t - h)) / (total_nats(t + h) - total_nats(t - h))
    print(f"{t:>7.2f}{total_nats(t):>9.4f}{total_loss(t):>9.4f}{slope:>11.6f}{-t:>9.4f}")
```

## The dynamic problem

Precision bought at $t$ lowers the prior covariance at $t+1$ through {eq}`ri_filter_pred`, so a decision maker who looks ahead buys more of it than the static rule {eq}`ri_waterfill` prescribes.

Take $A = \operatorname{diag}(a_1, \ldots, a_n)$, $CC^\top = \operatorname{diag}(c_1^2, \ldots, c_n^2)$, and $Q = \operatorname{diag}(q_1, \ldots, q_n)$.

The components of $z$ then evolve independently, the covariances stay diagonal, and the problem separates into $n$ scalar problems.

The three assumptions restrict the problem rather than normalize it.

Equation {eq}`ri_Q` builds $Q$ from $A^\top P B (H + \beta B^\top PB)^{-1} B^\top P A$, which is not diagonal for a generic $B$ even when $R$ and $A$ are, so a decision maker who faces {eq}`ri_lq_state` usually solves a matrix problem in $\hat\Sigma_t$ rather than $n$ scalar problems.

We take the separable case to isolate the effect of persistence.

Fix one component, drop its subscript, and write $h_t$ for its posterior variance and $\sigma_t^2 = a^2 h_{t-1} + c^2$ for its prior variance.

The decision maker solves

```{math}
:label: ri_dynamic

V(\sigma^2) = \min_{0 < h \leq \sigma^2} \ q h + \tfrac{\theta}{2} \bigl( \log \sigma^2 - \log h \bigr) + \beta V(a^2 h + c^2) .
```

Where the constraint $h \leq \sigma^2$ slackens at every date, $\sigma^2$ enters {eq}`ri_dynamic` only through $\tfrac{\theta}{2}\log\sigma^2$, so the envelope condition gives $V'(\sigma^2) = \theta / (2 \sigma^2)$.

Where the constraint binds, $\sigma^2$ also enters through the choice set and $V'(\sigma^2) = q + \beta a^2 V'(a^2 \sigma^2 + c^2)$ instead.

Differentiating {eq}`ri_dynamic` at an interior $h$ and using the envelope condition gives the Euler equation

```{math}
:label: ri_euler

q - \frac{\theta}{2 h_t} + \frac{\beta \theta a^2}{2 (a^2 h_t + c^2)} = 0 .
```

The third term is the saving that precision today delivers tomorrow, and it rises with $a^2$.

Equation {eq}`ri_euler` is a quadratic in $h_t$ that does not involve $t$, so the decision maker holds the posterior variance at

```{math}
:label: ri_ss

2 q a^2 (h^*)^2 + \bigl[ 2 q c^2 - \theta a^2 (1 - \beta) \bigr] h^* - \theta c^2 = 0
```

from the first period in which $\sigma_t^2 \geq h^*$.

The quadratic has one positive root, because $c^2 > 0$ makes its leading coefficient positive and its constant term negative.

Setting $\beta = 0$ or $a = 0$ in {eq}`ri_euler` returns the static rule $h = \theta / 2q$.

```{code-cell} ipython3
def steady_state(a, c2, q, θ, β):
    """Posterior variance that the Euler equation holds fixed."""
    if a == 0:
        return min(c2, θ / (2 * q))
    k2 = 2 * q * a**2                             # coefficients of the quadratic
    k1 = 2 * q * c2 - θ * a**2 * (1 - β)
    k0 = -θ * c2
    h = (-k1 + np.sqrt(k1 * k1 - 4 * k2 * k0)) / (2 * k2)
    return min(h, c2 / (1 - a**2)) if a**2 < 1 else h

c2, q, θ, β = 1.0, 1.0, 1.0, 0.95
for a in (0.0, 0.5, 0.9, 0.99):
    h = steady_state(a, c2, q, θ, β)
    prior = a**2 * h + c2
    print(f"a = {a:4.2f}:  prior {prior:.5f}   posterior {h:.5f}   "
          f"nats {0.5*np.log(prior/h):.5f}   static rule would give {min(prior, θ/(2*q)):.5f}")
```

A decision maker facing a nearly permanent component spends almost twice the nats that a decision maker facing a serially independent component spends, and he holds its conditional variance a quarter lower.

Value iteration on {eq}`ri_dynamic` confirms the steady state and delivers the policy function.

```{code-cell} ipython3
def solve_scalar(a, c2, q, θ, β, n_grid=600, tol=1e-12, max_iter=5000):
    """Value iteration for the dynamic program on a log grid of prior variances."""
    lo, hi = 0.05 * c2, 40.0 * c2 / max(1e-3, 1 - min(a**2, 0.999))
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), n_grid))
    V = np.zeros(n_grid)
    choice = np.empty(n_grid)
    for _ in range(max_iter):
        V_new = np.empty(n_grid)
        for j, σ2 in enumerate(grid):
            cand = grid[grid <= σ2]
            if cand.size == 0:
                cand = np.array([σ2])
            nxt = np.interp(a**2 * cand + c2, grid, V)
            vals = q * cand + 0.5 * θ * (np.log(σ2) - np.log(cand)) + β * nxt
            k = int(np.argmin(vals))
            V_new[j], choice[j] = vals[k], cand[k]
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    return grid, V, choice

grid, V, policy = solve_scalar(0.9, c2, q, θ, β)
h_closed = steady_state(0.9, c2, q, θ, β)
σ2_closed = 0.9**2 * h_closed + c2
print(f"closed-form steady state:        posterior {h_closed:.5f}, prior {σ2_closed:.5f}")
print(f"policy at the closed-form prior: posterior {np.interp(σ2_closed, grid, policy):.5f}")
```

The grid search lands within a grid spacing of the closed form.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Attention and persistence
    name: fig-ri-persistence
---
a_grid = np.linspace(0.0, 0.995, 300)
rows = np.array([[steady_state(a, c2, q, θ, β) for a in a_grid],
                 [steady_state(a, c2, q, θ, 0.0) for a in a_grid]])
priors = a_grid**2 * rows + c2

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for k, (lab, style) in enumerate(((rf"$\beta={β}$", "-"), (r"$\beta=0$", "--"))):
    axes[0].plot(a_grid, rows[k], style, lw=2, label=lab)
    axes[1].plot(a_grid, 0.5 * np.log(priors[k] / rows[k]), style, lw=2, label=lab)
axes[0].set_xlabel(r"persistence $a$")
axes[0].set_ylabel("conditional variance")
axes[0].legend()
axes[1].set_xlabel(r"persistence $a$")
axes[1].set_ylabel("nats per period")
plt.tight_layout()
plt.show()
```

{numref}`fig-ri-persistence` compares two discount factors.

A decision maker who discounts the future completely, at $\beta = 0$, holds the conditional variance at $\theta/2q$ whatever the persistence, and spends more nats on a persistent component only because its prior variance is larger.

A decision maker who does not discount completely holds a persistent component's conditional variance below $\theta/2q$.

Persistence, the weight $q$, and the shock variance $c^2$ each move the attention that a component receives.

```{code-cell} ipython3
specs = [("transitory", 0.2, 1.0, 1.0), ("persistent", 0.95, 1.0, 1.0),
         ("transitory, weighted", 0.2, 1.0, 4.0), ("persistent, small shock", 0.95, 0.2, 1.0)]
print(f"{'component':<24}{'a':>6}{'c2':>7}{'q':>6}{'prior':>9}{'posterior':>11}{'nats':>8}")
for name, a, cc, qq in specs:
    h = steady_state(a, cc, qq, θ, β)
    pr = a**2 * h + cc
    print(f"{name:<24}{a:>6.2f}{cc:>7.2f}{qq:>6.2f}{pr:>9.4f}{h:>11.4f}{0.5*np.log(pr/h):>8.4f}")
```

## Turmuhambetova's continuous-time rate

{cite:t}`Turmuhambetova2005` works in continuous time, where the hidden state follows $dz_t = (A_{11} z_t + A_{12}) dt + \sigma^z dB_t^z$ and the endogenous signal follows $dy_t = G_t z_t \, dt + dB_t^y$.

Her Riccati equation for the conditional covariance $\gamma_t$ carries the term $-\gamma_t G_t^\top G_t \gamma_t$, and her Appendix B shows that the signal adds

```{math}
:label: ri_rate

\frac{d \mathcal{I}_t}{dt} = \tfrac{1}{2} \operatorname{tr} \bigl( G_t^\top G_t \gamma_t \bigr)
```

to the rate at which the decision maker acquires information.

A trace replaces the log determinant of {eq}`ri_bill`.

The replacement is the small-increment limit.

A period of length $\Delta$ contributes precision $K \Delta$, so

$$
\frac{1}{\Delta} \cdot \tfrac{1}{2} \log \det ( I + \Sigma K \Delta )
= \tfrac{1}{2} \operatorname{tr}(\Sigma K) + O(\Delta) ,
$$

because $\log \det (I + \epsilon M) = \epsilon \operatorname{tr}(M) + O(\epsilon^2)$.

{cite:t}`Turmuhambetova2005` calls this the simplicity induced by local normality, which lets her avoid linear-quadratic specifications.

```{code-cell} ipython3
rng = np.random.default_rng(1)
root = rng.normal(size=(3, 3))
Σ = root @ root.T + 0.3 * np.eye(3)
K = np.diag([0.7, 0.2, 1.3])

print(f"trace rate (1/2) tr(K Σ) = {0.5 * np.trace(K @ Σ):.8f}")
for Δ in (1e-1, 1e-2, 1e-3, 1e-4):
    rate = 0.5 * np.linalg.slogdet(np.eye(3) + Σ @ K * Δ)[1] / Δ
    print(f"  Δ = {Δ:7.0e}   (1/2) log det(I + Σ K Δ) / Δ = {rate:.8f}")
```

In continuous time the decision maker minimizes $\int_0^\infty e^{-\delta t} \bigl[ q \gamma_t + \tfrac{\theta}{2} k_t \gamma_t \bigr] dt$ subject to $\dot\gamma_t = 2 \bar a \gamma_t + \sigma^2 - k_t \gamma_t^2$ and $k_t \geq 0$.

The costate of $\gamma$ equals $\theta / 2\gamma$ at an interior $k$, and the stationary costate equation reduces to

```{math}
:label: ri_ct_ss

2 q \gamma^2 - \delta \theta \gamma - \theta \sigma^2 = 0 ,
\qquad
\gamma^* = \frac{\delta \theta + \sqrt{\delta^2 \theta^2 + 8 q \theta \sigma^2}}{4 q} .
```

At $\delta = 0$ the steady state is $\gamma^* = \sigma \sqrt{\theta / 2q}$, proportional to the square root of the price rather than to the price itself.

Over an interval of length $\Delta$ every component of $z$ is equally persistent to order $\Delta$, so the persistence effect of {eq}`ri_ss` vanishes as $\Delta \to 0$.

A hidden state with $\bar a < 0$ has unconditional variance $\sigma^2 / (-2\bar a)$, which no steady-state conditional variance can exceed, though a transient $\gamma_0$ can.

A decision maker whose $\gamma^*$ exceeds that bound buys nothing and carries the unconditional variance.

The discrete-time steady state {eq}`ri_ss` converges to {eq}`ri_ct_ss` under the mapping $a = e^{\bar a \Delta}$, $c^2 = \sigma^2 \Delta$, $q \mapsto q \Delta$, $\beta = e^{-\delta \Delta}$.

```{code-cell} ipython3
q_c, θ_c, σ2_c, δ, ā = 2.0, 1.0, 3.0, 0.05, -0.4
γ_star = (δ * θ_c + np.sqrt(δ**2 * θ_c**2 + 8 * q_c * θ_c * σ2_c)) / (4 * q_c)
print(f"continuous-time steady state γ* = {γ_star:.6f}")
print(f"  at δ = 0, σ sqrt(θ/2q)        = {np.sqrt(σ2_c * θ_c / (2 * q_c)):.6f}")
print("\ndiscrete-time steady state as Δ → 0:")
for Δ in (0.5, 0.1, 0.02, 0.005, 0.001, 0.0001):
    h = steady_state(np.exp(ā * Δ), σ2_c * Δ, q_c * Δ, θ_c, np.exp(-δ * Δ))
    print(f"  Δ = {Δ:8.4f}   h = {h:.6f}")
```

{ref}`ri_ex_continuous` derives the price above which the decision maker stops buying, and the drift drops out wherever {eq}`ri_ct_ss` is feasible.

```{code-cell} ipython3
Δ = 1e-4
print(f"γ* = {γ_star:.6f}\n")
print(f"{'ā':>7}{'uncond var':>13}{'h':>11}")
for ā_try in (-2.0, -1.0, -0.5, -0.4, -0.2):
    h = steady_state(np.exp(ā_try * Δ), σ2_c * Δ, q_c * Δ, θ_c, np.exp(-δ * Δ))
    print(f"{ā_try:>7.2f}{σ2_c / (-2 * ā_try):>13.6f}{h:>11.6f}")
```

Every drift from $-1$ to $-0.2$ delivers $\gamma^*$.

The drift $\bar a = -2$ gives the hidden state an unconditional variance of $0.75$, below $\gamma^* = 0.872$, so the decision maker measures nothing and sits at $0.75$.

## Turmuhambetova's applications

Under a quadratic $U$ and Gaussian shocks, {eq}`ri_decomposition` separates the attention plan from the realized state: the matrix $Q$ comes from a Riccati equation that the data do not enter, and the decision maker fixes his attention plan at date zero.

{cite:t}`Turmuhambetova2005` wanted attention to depend on the state, so she gave her decision makers constant relative risk aversion.

Her separation theorem permits that, because it requires linear state evolution and Gaussian conditional distributions and not a quadratic return.

She also charges a convex cost rather than the linear price $\theta$ of this lecture.

Her Definition 2.3 penalizes an unspecified function of the information rate $\kappa_t$, her Section 8 charges $\kappa_t^2 / \vartheta$, and her Section 9 charges a power of $\kappa_t$ with exponent above one.

We write $\vartheta$ for her cost scale, which runs the opposite way to the price $\theta$: her $\vartheta = 0$ makes information infinitely expensive.

A strictly convex cost gives her interior first-order conditions, where a linear price would send the rate to a corner.

In her permanent income model of Section 8 the decision maker does not observe his wealth $W_t$, which follows $dW_t = (\rho W_t - C_t) dt + \sigma dB_t$, and he chooses the precision $\nu_t$ of a signal $dy_t = \nu_t W_t dt + dB_t^y$.

Buying precision raises the volatility of his own wealth estimate, which carries the diffusion coefficient $\sqrt{2 \kappa_t \gamma_t}$ in her filtered equation.

Expanding around $\vartheta = 0$, she reports in her Section 8.1 that he buys nothing below a threshold wealth $W_1$ and a positive amount above it, and that his purchases rise with wealth on an interval $(W_1, W_2)$ and fall with wealth above $W_2$.

Her first-order condition sets $\kappa^* = \vartheta \gamma (\tfrac{1}{2} V_{\hat W \hat W} - V_\gamma)$, and her value function $V = f(\gamma, t) \hat W^\lambda / \lambda$ makes $V_{\hat W \hat W}$ diverge as $\hat W$ falls to zero.

A decision maker who estimates his wealth to be low is therefore the one least willing to pay for a more volatile estimate of it, and he buys nothing.

{cite:t}`Turmuhambetova2005` reads the shape differently, in terms of levels rather than second derivatives: she writes that at low wealth the value function is so small that a large $\gamma$ does not hurt much, and that at high wealth it approaches zero so a large $\gamma$ again does little harm.

The consumption share $C_t / W_t$ then falls with wealth, and the response to income shocks becomes asymmetric: a bad shock raises the consumption share, and above $W_2$ it raises the attention the decision maker buys as well.

In her fixed-capacity model of Section 8.2 the decision maker receives the same information every period, the conditional variance evolves deterministically, the consumption share rises with wealth, and the asymmetry reverses.

In her portfolio model of Section 9 the decision maker does not observe the drift $\mu_t$ of the risky return and pays for the channel out of wealth.

Expanding again around $\vartheta = 0$, she finds that wealthier investors buy more capacity when relative risk aversion exceeds one.

Her maintained restriction on the cost exponent, $\nu < 1 - 1/\lambda$ together with $\nu > 1$, confines her to that case, so her statement of the opposite sign for risk aversion below one lies outside the parameters she maintains.

Where they buy more, they estimate the drift more accurately and hold a larger share of the risky asset, and their consumption share falls with wealth.

{cite:t}`Gennotte1986` had derived the hedging demand that imperfect knowledge of $\mu$ creates under an exogenous signal, and had found portfolio shares independent of wealth.

An endogenous signal makes the shares depend on wealth.

(ri_robustness)=
## Attention and robustness

A malevolent nature in {doc}`lq_robust_smoothing` and {doc}`robust_permanent_income` pays for its distortion, and {doc}`information_projections` shows that the resulting worst-case model is an e-projection.

In robust control a malevolent nature chooses a distortion $\tilde\pi$ of the decision maker's model $\pi$ and pays $\theta D(\tilde\pi \| \pi)$ for it, and the distortion makes the decision maker's beliefs worse than his model.

Under rational inattention the decision maker chooses a signal and pays $\theta I(z; y)$ for it, and the signal makes his beliefs better than his prior.

Both problems recover a benchmark as $\theta \to \infty$, and the benchmarks differ.

As $\theta \to \infty$ the robust decision maker trusts his model and behaves as in {doc}`lqcontrol`, and {doc}`robust_permanent_income` parameterizes the same concern by $\sigma$ and reserves $\theta$ for another object.

As $\theta \to \infty$ the inattentive decision maker buys nothing and acts on his prior, and it is the case $\vartheta = 0$ around which {cite:t}`Turmuhambetova2005` expands.

Both problems also admit a constraint formulation whose multiplier is $\theta$, and {ref}`ri_ex_capacity` works out the constraint formulation for attention.

Neither problem says where $\theta$ comes from.

{doc}`pricing_information` studies the seller: a monopolist who owns the data designs a menu of experiments and charges most to the buyers whose own information leaves them closest to indifference between their actions.

She sets a price for each experiment on the menu rather than a price per nat, and the symbol $\theta$ there denotes a buyer's type rather than a price.

```{code-cell} ipython3
θ_range = np.array([0.05, 0.2, 1.0, 5.0, 50.0])
print(f"{'θ':>8}{'posterior':>12}{'nats':>9}{'loss':>9}")
for t in θ_range:
    post, nats_t = water_fill(np.array([4.0]), np.array([1.0]), t)
    print(f"{t:>8.2f}{post[0]:>12.4f}{nats_t[0]:>9.4f}{post[0] + t*nats_t[0]:>9.4f}")
```

At $\theta = 50$ the decision maker measures nothing and carries his prior variance of $4$ into his decision.

## Concluding remarks

{cite:t}`Sims2003` proposed that a decision maker chooses how much to learn about a state and pays for the choice in units of Shannon's mutual information.

{cite:t}`Turmuhambetova2005` wrote that choice as a control problem, proved that the conditional mean and covariance remain sufficient statistics for it, and derived the rate at which a Gaussian channel delivers information.

Separation reduces her problem to a deterministic control problem in the conditional covariance.

The solution tells the decision maker to whiten the state by its prior covariance, to drive the conditional variance of the $i$th eigenvector of $\Sigma^{1/2} Q \Sigma^{1/2}$ to $\theta / 2\lambda_i$, and to ignore the eigenvectors whose eigenvalues fall below $\theta/2$.

A decision maker who looks ahead buys more precision about persistent components than the static rule prescribes, because precision today lowers tomorrow's prior variance and so lowers tomorrow's bill.

A decision maker who cannot act on what he learns buys nothing, because {eq}`ri_Q` sets $Q = 0$ when $B = 0$.

Two limitations bound these results.

Gaussian channels are a restriction whose cost nobody has measured, because the channel that would be optimal among all channels depends on the shape of $U$.

{doc}`ramsey_projection` shows how to put a number on a restriction of this kind: it reports the divergence that no parameter value of its structural model removes, and attributes $94$ percent of what remains for China to a single restriction at the boundary of the descriptive family.

The quadratic loss function that makes the problem computable also makes attention independent of the realized state, and her wealth-dependent attention requires a return function that is not quadratic.

{cite:t}`MatejkaMcKay2015` solve a discrete-choice problem under the same information price and obtain the multinomial logit, whose exponential form {doc}`exponential_families` derives.

{cite:t}`CsiszarTusnady1984` analyzed the alternating minimization that computes their solution.

{doc}`information_projections` builds the same alternating scheme from repeated e-projections and applies it to entropy-regularized transport and to the RAS updating of input-output tables.

## Exercises

```{exercise}
:label: ri_ex_capacity

{cite:t}`Turmuhambetova2005` studies two problems in her Sections 8.1 and 8.2.

In the first, the decision maker pays for information, at a cost she takes to be convex in the rate.

In the second, he receives a fixed capacity $\kappa$ and pays nothing.

We replace her convex cost with the linear price $\theta$ of this lecture, which turns the comparison into one between a price and a quantity.

Consider the static problem of this lecture in both forms, with $\Sigma = \operatorname{diag}(\sigma_i^2)$ and $Q = \operatorname{diag}(q_i)$:

$$
\text{(price)} \quad \min_{r \geq 0} \ \sum_i q_i \sigma_i^2 e^{-2 r_i} + \theta \sum_i r_i ,
\qquad
\text{(capacity)} \quad \min_{r \geq 0} \ \sum_i q_i \sigma_i^2 e^{-2 r_i} \ \text{ subject to } \sum_i r_i \leq \kappa .
$$

1. Show that if $\theta$ solves $\sum_i r_i(\theta) = \kappa$, where $r(\theta)$ is the rule {eq}`ri_waterfill`, then $r(\theta)$ solves the capacity problem and $\theta$ is the multiplier on its constraint.
2. For $\sigma^2 = (5, 2, 1, 0.3)$ and $q = (1, 2, 0.5, 4)$, find the $\theta$ that corresponds to each of $\kappa \in \{0.5, 1.5, 3.0\}$ and report the allocation.
3. Check each answer against a constrained optimizer applied to the capacity problem.
4. Report the capacity at which the decision maker begins to measure a third direction.
```

```{solution-start} ri_ex_capacity
:class: dropdown
```

Here is one solution.

The capacity problem has a convex objective and a linear constraint, so the Karush-Kuhn-Tucker conditions are necessary and sufficient.

Attaching the multiplier $\theta \geq 0$ to $\sum_i r_i \leq \kappa$ and $\eta_i \geq 0$ to $r_i \geq 0$ gives

$$
-2 q_i \sigma_i^2 e^{-2 r_i} + \theta - \eta_i = 0 , \qquad \eta_i r_i = 0 .
$$

Those are the conditions of the price problem at that same $\theta$, which is {eq}`ri_waterfill`.

The sum $\sum_i r_i(\theta)$ falls continuously and strictly from $\infty$ to $0$ as $\theta$ rises over the range where any direction is measured, so a $\theta$ matching any $\kappa > 0$ exists and is unique.

```{code-cell} ipython3
σ2_e = np.array([5.0, 2.0, 1.0, 0.3])
q_e = np.array([1.0, 2.0, 0.5, 4.0])

def nats_total(t):
    return water_fill(σ2_e, q_e, t)[1].sum()

def distortion(r):
    return np.sum(q_e * σ2_e * np.exp(-2 * np.asarray(r)))

print(f"{'κ':>6}{'θ':>11}{'rule loss':>12}{'optimizer':>12}   allocation")
for κ in (0.5, 1.5, 3.0):
    θ_κ = brentq(lambda t: nats_total(t) - κ, 1e-12, 1e8, xtol=1e-14)
    r_κ = water_fill(σ2_e, q_e, θ_κ)[1]
    direct = minimize(distortion, np.full(4, κ / 4), bounds=[(0, None)] * 4,
                      constraints=[{"type": "eq", "fun": lambda r: r.sum() - κ}],
                      tol=1e-14)
    print(f"{κ:>6.1f}{θ_κ:>11.5f}{distortion(r_κ):>12.7f}{direct.fun:>12.7f}   {np.round(r_κ, 4)}")
```

The multiplier falls as capacity rises, and the rule and the optimizer agree to seven digits.

A direction enters at the capacity for which $\theta$ falls to $2 q_i \sigma_i^2$.

```{code-cell} ipython3
entry = np.sort(2 * q_e * σ2_e)[::-1]
print("prices at which each direction enters:", np.round(entry, 4))
for θ_entry in entry[:3]:
    print(f"  θ = {θ_entry:.4f} corresponds to capacity {nats_total(θ_entry):.5f}")
```

The decision maker measures one direction up to a capacity of $0.1116$ nats, two up to $1.3155$ nats, and three above that.

```{solution-end}
```

```{exercise}
:label: ri_ex_continuous

The continuous-time steady state {eq}`ri_ct_ss` holds only where the decision maker buys something.

1. A hidden state with $\bar a < 0$ has unconditional variance $\sigma^2 / (-2\bar a)$. Show that the decision maker buys nothing in the steady state exactly when

$$
q \sigma^2 \leq \theta \bigl( 2 \bar a^2 - \delta \bar a \bigr) ,
$$

and report the threshold price $\theta^*$ above which he stops buying.

2. Explain why a decision maker facing a more mean-reverting state stops buying at a lower price, and say what that implies about which components of a multidimensional state a continuous-time decision maker attends to.
3. A decision maker whose conditional variance starts at $\gamma_0 > \gamma^*$ drives it to $\gamma^*$ at once, by taking $k_t$ large for an instant. Show that the instant costs him $\tfrac{\theta}{2} \log (\gamma_0 / \gamma^*)$, a finite amount, and that this is $\theta$ times the mutual information of a single Gaussian observation that cuts the variance from $\gamma_0$ to $\gamma^*$.
4. Check parts 1 and 3 numerically.
```

```{solution-start} ri_ex_continuous
:class: dropdown
```

Here is one solution.

**Part 1.** The quadratic $2q\gamma^2 - \delta\theta\gamma - \theta\sigma^2$ of {eq}`ri_ct_ss` is negative below its positive root $\gamma^*$ and positive above it.

The decision maker buys nothing when the interior target $\gamma^*$ lies at or above the unconditional variance $\gamma_\infty = \sigma^2/(-2\bar a)$, which happens exactly when $2q\gamma_\infty^2 - \delta\theta\gamma_\infty - \theta\sigma^2 \leq 0$.

Substituting $\gamma_\infty = -\sigma^2/(2\bar a)$ and dividing by $\sigma^2 > 0$ gives $q\sigma^2/(2\bar a^2) + \delta\theta/(2\bar a) - \theta \leq 0$, and multiplying by $2\bar a^2 > 0$ gives

$$
q \sigma^2 \leq \theta \bigl( 2 \bar a^2 - \delta \bar a \bigr) ,
\qquad \text{so} \qquad
\theta^* = \frac{q \sigma^2}{2 \bar a^2 - \delta \bar a} .
$$

Both $\bar a < 0$ and $\delta > 0$ make $2\bar a^2 - \delta\bar a$ positive, so $\theta^*$ is positive.

**Part 2.** A more mean-reverting state, meaning a more negative $\bar a$, has a smaller unconditional variance, so the decision maker starts from less uncertainty and has less to gain from measuring.

The threshold $\theta^*$ falls as $\bar a^2$ rises, so he abandons the strongly mean-reverting components first.

A continuous-time decision maker facing many components therefore attends to the persistent ones, which is the ranking that {eq}`ri_ss` also delivers in discrete time.

The two routes differ.

The drift leaves the interior target $\gamma^*$ untouched, as {eq}`ri_ct_ss` shows, and governs instead whether $\gamma^*$ is feasible at all, while in discrete time the persistence $a$ enters the target itself by compounding precision into later periods.

**Part 3.** Over an instant the drift term $2\bar a\gamma_t$ and the innovation $\sigma^2$ contribute nothing at first order, so $\dot\gamma_t = -k_t\gamma_t^2$ and $dt = -d\gamma / (k\gamma^2)$.

The bill along the path is

$$
\int \frac{\theta}{2} k_t \gamma_t \, dt
= \int_{\gamma^*}^{\gamma_0} \frac{\theta}{2} k \gamma \, \frac{d\gamma}{k \gamma^2}
= \frac{\theta}{2} \log \frac{\gamma_0}{\gamma^*} ,
$$

which does not depend on $k$ and stays finite however fast he moves.

A single Gaussian observation that cuts the variance from $\gamma_0$ to $\gamma^*$ carries $\tfrac{1}{2}\log(\gamma_0/\gamma^*)$ nats, by {eq}`ri_gauss_mi`, so the instant costs $\theta$ times that mutual information.

The continuous-time problem charges a rate, and the rate integrates to the one-shot price.

**Part 4.** Both checks pass.

```{code-cell} ipython3
q_x, σ2_x, δ_x = 2.0, 3.0, 0.05

def γ_star(q, θ, σ2, δ):
    return (δ * θ + np.sqrt(δ**2 * θ**2 + 8 * q * θ * σ2)) / (4 * q)

print(f"{'ā':>7}{'θ*':>10}{'θ':>10}{'γ*':>9}{'uncond':>9}   outcome   check")
for ā_x in (-3.0, -2.0, -1.0, -0.5):
    θ_threshold = q_x * σ2_x / (2 * ā_x**2 - δ_x * ā_x)
    for θ_try in (0.5 * θ_threshold, 1.5 * θ_threshold):
        γ_inf = σ2_x / (-2 * ā_x)
        g = γ_star(q_x, θ_try, σ2_x, δ_x)
        predicted = "nothing" if q_x * σ2_x <= θ_try * (2 * ā_x**2 - δ_x * ā_x) else "buys"
        Δ_x = 1e-5                                  # the discrete-time steady state
        h = steady_state(np.exp(ā_x * Δ_x), σ2_x * Δ_x, q_x * Δ_x, θ_try, np.exp(-δ_x * Δ_x))
        actual = "nothing" if abs(h - γ_inf) < 1e-3 * γ_inf else "buys"
        print(f"{ā_x:>7.2f}{θ_threshold:>10.4f}{θ_try:>10.4f}{g:>9.4f}{γ_inf:>9.4f}"
              f"   {predicted:<9} {'agrees' if predicted == actual else 'DISAGREES'}")
```

Integrating the rate along the path reproduces $\tfrac{\theta}{2}\log(\gamma_0/\gamma_1)$ at every $k$.

```{code-cell} ipython3
θ_j, γ_0, γ_1 = 1.3, 4.0, 0.9

def rate_and_bill(t, y, k):
    """Carry the conditional variance and the accumulated bill together."""
    γ, _ = y
    return [-k * γ**2, 0.5 * θ_j * k * γ]

print(f"closed form (θ/2) log(γ_0/γ_1) = {0.5 * θ_j * np.log(γ_0 / γ_1):.8f}")
print(f"θ times the mutual information = {θ_j * 0.5 * np.log(γ_0 / γ_1):.8f}"
      f"   ({0.5 * np.log(γ_0 / γ_1):.6f} nats)")
for k_j in (50.0, 500.0, 5000.0):
    span = (1 / γ_1 - 1 / γ_0) / k_j          # the time the fall takes
    sol = solve_ivp(rate_and_bill, (0.0, span), [γ_0, 0.0], args=(k_j,),
                    rtol=1e-11, atol=1e-13)
    print(f"  integrating the rate at k = {k_j:6.0f} gives {sol.y[1, -1]:.8f}"
          f"   (γ ends at {sol.y[0, -1]:.6f})")
```

```{solution-end}
```

```{exercise}
:label: ri_ex_directions

The decision maker measures the combinations $(\Sigma^{-1/2} u_i)^\top z$, where $u_i$ are the eigenvectors of $\tilde Q = \Sigma^{1/2} Q \Sigma^{1/2}$, by {eq}`ri_general` and {eq}`ri_rows`.

1. Show that he measures the eigenvectors of $\Sigma$ when $Q = I$, and the eigenvectors of $Q$ when $\Sigma = I$.
2. Let $n = 2$, let $\Sigma$ have unit variances and correlation $\varrho$, and let $Q = e e^\top$ with $e = (1, 1)^\top / \sqrt{2}$, so that the decision maker cares only about the sum of the two components. Compute the direction he measures and the nats he spends as $\varrho$ ranges over $(-1, 1)$, and explain the behavior at $\varrho$ near $-1$.
3. Construct a $3 \times 3$ example in which the leading measured direction is close to neither the leading eigenvector of $\Sigma$ nor the leading eigenvector of $Q$, and report the angles.
```

```{solution-start} ri_ex_directions
:class: dropdown
```

Here is one solution.

**Part 1.** At $Q = I$, $\tilde Q = \Sigma$, so $U$ diagonalizes $\Sigma$.

Each $u_i$ is then an eigenvector of $\Sigma$, so $\Sigma^{-1/2} u_i = w_i^{-1/2} u_i$ is parallel to it, where $w_i$ is the eigenvalue of $\Sigma$ belonging to $u_i$, and the decision maker measures the eigenvectors of $\Sigma$.

At $\Sigma = I$, $\tilde Q = Q$ and $\Sigma^{-1/2} u_i = u_i$, so he measures the eigenvectors of $Q$.

**Part 2.** With $Q = ee^\top$ of rank one, only one eigenvalue of $\Sigma^{1/2} Q \Sigma^{1/2}$ is positive, so the decision maker measures a single direction.

That eigenvalue is $e^\top \Sigma e = 1 + \varrho$.

```{code-cell} ipython3
e = np.ones(2) / np.sqrt(2)
Q_2 = np.outer(e, e)
θ_2 = 0.4

print(f"{'ϱ':>7}{'e Σ e':>9}{'nats':>9}   measured direction")
for ϱ in (-0.95, -0.8, -0.6, -0.2, 0.0, 0.5, 0.9):
    Σ_2 = np.array([[1.0, ϱ], [ϱ, 1.0]])
    _, _, nats_2, λ_2, dirs_2 = attention(Σ_2, Q_2, θ_2)
    j = int(np.argmax(nats_2))
    lead = dirs_2[:, j] / np.linalg.norm(dirs_2[:, j])
    shown = np.round(np.sign(lead[0]) * lead, 4) if nats_2[j] > 0 else "none"
    print(f"{ϱ:>7.2f}{e @ Σ_2 @ e:>9.4f}{nats_2[j]:>9.4f}   {shown}")
```

The decision maker measures the sum of the two components, which is the only combination that enters his loss.

The eigenvalue $1 + \varrho$ falls to zero as $\varrho \to -1$, because the two components then move in opposite directions and their sum has almost no prior variance.

He stops measuring once $2(1+\varrho) \leq \theta$, which here is $\varrho \leq -0.8$.

**Part 3.** Take a prior whose largest variance lies in one direction and a loss that weights a different one.

```{code-cell} ipython3
Σ_3 = np.array([[5.52, -2.18, 2.98], [-2.18, 4.76, -5.11], [2.98, -5.11, 6.46]])
Q_3 = np.array([[1.09, 0.06, -0.54], [0.06, 2.70, 1.89], [-0.54, 1.89, 1.65]])
θ_3 = 0.3

_, _, nats_3, λ_3, dirs_3 = attention(Σ_3, Q_3, θ_3)
order = np.argsort(λ_3)[::-1]
lead = dirs_3[:, order[0]] / np.linalg.norm(dirs_3[:, order[0]])
top_Σ = np.linalg.eigh(Σ_3)[1][:, -1]
top_Q = np.linalg.eigh(Q_3)[1][:, -1]

def angle(u, v):
    return np.degrees(np.arccos(min(1.0, abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)))))

print(f"measured direction      {np.round(lead, 4)}")
print(f"leading eigvec of Σ     {np.round(top_Σ, 4)}   angle {angle(lead, top_Σ):.1f} degrees")
print(f"leading eigvec of Q     {np.round(top_Q, 4)}   angle {angle(lead, top_Q):.1f} degrees")
print(f"nats on each direction  {np.round(nats_3[order], 4)}")
```

The leading measured combination stands nearly orthogonal to both.

The prior correlates the three components strongly, so whitening by $\Sigma^{-1/2}$ turns the loss matrix $Q$ into a $\tilde Q$ whose eigenvectors point elsewhere.

```{solution-end}
```

```{exercise}
:label: ri_ex_coordinates

A decision maker who buys one instrument per component of $z$, each with an independent measurement error, achieves a diagonal $K$.

1. Show that every diagonal $K \succeq 0$ is achieved that way, and that {eq}`ri_general` already delivers a diagonal $K^*$ when $\Sigma$ and $Q$ are both diagonal, so the restriction binds only when they are not.
2. For the $\Sigma$, $Q$, and $\theta = 0.8$ of {ref}`ri_directions`, compute the loss under {eq}`ri_general` and under the best diagonal $K$, and report the gap.
3. Hold $G$ fixed and stack the measurement errors into the state, so that what the decision maker reads is a noiseless linear combination of $(z_t, v_t)$, with state matrix $\operatorname{diag}(A, 0)$ and observation matrix $[\,G \ \ I\,]$. {doc}`var_subsets` shows that such a combination obeys a vector autoregression of infinite order, whose coefficients it builds from the steady-state Kalman gain. Say why the decision maker nevertheless carries only $\hat z_t$ and $\hat\Sigma_t$, and what the infinite-order representation costs an econometrician who watches his readings and does not know the gain.
```

```{solution-start} ri_ex_coordinates
:class: dropdown
```

Here is one solution.

**Part 1.** Independent observations $y_{it} = z_{it} + v_{it}$ with $\operatorname{Var}(v_{it}) = \varsigma_i^2$ contribute precision $K = \operatorname{diag}(1/\varsigma_1^2, \ldots, 1/\varsigma_n^2)$, and choosing $\varsigma_i^2 = 1/k_i$ attains any diagonal $K = \operatorname{diag}(k_1, \ldots, k_n)$ with $k_i > 0$.

Setting $\varsigma_i^2 = \infty$ attains $k_i = 0$.

When $\Sigma$ and $Q$ are both diagonal so is $\tilde Q$, so $U$ is a permutation, and {eq}`ri_general` makes $\Pi^*$ and hence $K^*$ diagonal.

**Part 2.** Comparing the two minima puts a number on what the restriction costs.

```{code-cell} ipython3
rng_4 = np.random.default_rng(5)                 # the Σ and Q of the section on what to measure
root_Q4 = rng_4.normal(size=(3, 3))
Q_4 = root_Q4 @ root_Q4.T
root_Σ4 = rng_4.normal(size=(3, 3))
Σ_4 = root_Σ4 @ root_Σ4.T + 0.5 * np.eye(3)
θ_4 = 0.8

_, K_4, _, _, _ = attention(Σ_4, Q_4, θ_4)

def value_at(K_try):
    """Loss plus information bill at the precision K_try."""
    post = np.linalg.inv(np.linalg.inv(Σ_4) + K_try)
    return (np.trace(Q_4 @ post)
            + 0.5 * θ_4 * np.linalg.slogdet(np.eye(3) + Σ_4 @ K_try)[1])

unrestricted = value_at(K_4)
diag_obj = lambda x: value_at(np.diag(np.exp(x)))
restricted = min(minimize(diag_obj, rng_4.normal(size=3), method="Nelder-Mead",
                          options={"xatol": 1e-12, "fatol": 1e-14,
                                   "maxiter": 20000, "maxfev": 20000}).fun
                 for _ in range(20))

print(f"any linear combinations       : {unrestricted:.6f}")
print(f"one instrument per component  : {restricted:.6f}")
print(f"gap                           : {restricted - unrestricted:.6f}"
      f"   ({100 * (restricted - unrestricted) / unrestricted:.1f} percent)")
```

The printed gap is about two fifths of the unrestricted loss, and it measures what the decision maker gives up by reading components instead of the combinations that {eq}`ri_rows` names.

**Part 3.** {doc}`var_subsets` treats a combination that is observed exactly, with no measurement error, so its result applies here only after the errors $v_t$ join the state.

Stacking them makes the decision maker's readings a noiseless combination of $(z_t, v_t)$, and {doc}`var_subsets` then gives those readings an autoregression

$$
y_t = \sum_{j \geq 1} \mathcal{B}_j \, y_{t-j} + a_t ,
\qquad
\mathcal{B}_j = \mathcal{G} (\mathcal{A} - \mathcal{K} \mathcal{G})^{j-1} \mathcal{K} ,
$$

where $\mathcal{A} = \operatorname{diag}(A, 0)$ and $\mathcal{G} = [\,G \ \ I\,]$ are the stacked system's matrices and $\mathcal{K}$ is its steady-state Kalman gain.

We write $\mathcal{K}$ for that gain to keep it apart from the precision $K$ of {eq}`ri_filter_post`, which is a different object.

The representation holds in the steady state of a settled attention plan, since {doc}`var_subsets` builds $\mathcal{K}$ from a steady-state Riccati equation and requires the eigenvalues of $\mathcal{A}$ to lie inside the unit circle.

Its order is infinite because no finite list of his past readings is sufficient for the hidden state, unless the state has the special structure that {doc}`var_subsets` isolates.

The pair $(\hat z_t, \hat\Sigma_t)$ is sufficient, and {eq}`ri_filter_post` and {eq}`ri_filter_pred` move it recursively, so the decision maker carries two objects where the autoregression needs infinitely many coefficients.

The cost falls on an econometrician rather than on the decision maker.

An econometrician who regresses the readings on their own lags without knowing $\mathcal{K}$ must either truncate the lag length, accepting a bias that decays with $\|\mathcal{A} - \mathcal{K}\mathcal{G}\|$, or estimate the state space system and recover $\mathcal{K}$ from it, which is the route {doc}`kalman_filter_var` takes.

An econometrician who cannot write down the likelihood of the readings at all has the route of {doc}`gallant_tauchen`: fit a descriptive model to the readings once, then choose the decision maker's parameters to drive that model's score, averaged over data simulated from the attention problem, to zero.

```{solution-end}
```
