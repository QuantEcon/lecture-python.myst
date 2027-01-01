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

(capacity_overtime)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Overtime, Shifts, and Aggregate Production Functions

```{contents} Contents
:depth: 2
```

## Overview

{doc}`houthakker_aggregation` describes how {cite:t}`Houthakker1955` and {cite:t}`Levhari1968` aggregated over production cells with different technologies.

This lecture describes how {cite:t}`Lucas1970` aggregated over hours of the day.

Lucas wanted to reconcile diminishing returns to labor with two features of U.S. time series:

* output rises about in proportion to man-hours over the business cycle, so that estimated elasticities of output with respect to man-hours are near one and exceed labor's share;
* average hourly real earnings do not fall when man-hours rise.

In Lucas's model, a firm pays a premium for work at night, on weekends, and in overtime.

The firm therefore closes at those hours or employs fewer workers per machine, and the marginal product of labor differs across hours of the day.

An economist who sees only daily output, daily man-hours and the daily wage bill sees averages over those hours, and the averages need not obey the marginal conditions that hold at each instant.

{cite:t}`SargentWallace1974` asked which instantaneous production functions allow Lucas's model to explain the two observations.

They found that a Cobb–Douglas function does not and that the elasticity of substitution between capital and labor apparently must be well below one.

In this lecture we

* describe the two observations and the two standard theories that fail to explain them;
* solve Lucas's model with fixed proportions and with smooth substitution, and relate its fixed-proportions version to Houthakker's construction;
* derive Sargent and Wallace's results for Cobb–Douglas and CES production functions, recompute their table, and explain the discontinuities in it;
* show that these results also depend on the shape of the premium schedule;
* describe how {cite:t}`HansenSargent1988` and {cite:t}`Hall1996` put versions of Lucas's technology into equilibrium business cycle models.

We use the following imports.

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
```

## Two theories and two observations

A competitive industry produces output with capital, which is fixed within a period, and labor.

Let $x$ be man-hours per unit of capital and $y$ output per unit of capital, and let $y = f(x)$.

Lucas began with two theories of how such an industry responds to fluctuations in demand.

* **Neoclassical.** $f$ is smooth with $f' > 0$ and $f'' < 0$.
* **Fixed proportions.** $f(x) = \min\{x, 1\}$, where units are chosen so that full-capacity output is one.

The theories have different implications for a firm that takes the wage and the price of output as given.

| | neoclassical | fixed proportions |
|:---|:---|:---|
| marginal cost | rises smoothly with output | flat up to capacity |
| elasticity of output with respect to man-hours | labor's share | one |
| real wage when man-hours rise | falls | constant below capacity, falls at capacity |
| capital | always fully used | earns a return only when $y = 1$ |

Lucas estimated Cobb–Douglas functions with exponential trends six times, with U.S. data for various spans between 1891 and 1965.

His estimates of the elasticity of output with respect to man-hours, with capital fixed, were 1.14, 1.04, 0.97, 1.04, 0.99 and 0.97, and he judged none of them significantly different from one.

Labor's share is about two-thirds, so these estimates favor fixed proportions over the neoclassical theory.

Evidence on real wages contradicts both theories.

{cite:t}`Bodkin1969` concluded that most analyses of U.S. data found real wages to be positively related to the cyclical utilization of the labor force.

Lucas had another reason to reject fixed proportions.

Under that theory capital earns a return only at full capacity, so detrended output per unit of capital should reach about the same ceiling at successive cyclical peaks.

In each of the years 1944–46 it exceeded its trend by more than 20 percent, and it did so in no other year between 1890 and 1954.

## Lucas's model

{cite:t}`Marris1964` defined capital utilization as the fraction of hours in a day or a week during which equipment operates.

Lucas followed Marris and modeled how the firm chooses those hours.

### The day

Divide a period, which we call a day, into instants $s \in [0, 1]$, ordered from the most to the least attractive for workers.

Capital is fixed during the day, and we set it to one.

If the firm employs $n(s)$ workers at instant $s$, it produces output at rate $f(n(s))$.

The real wage at instant $s$ is

$$
w(s) = w_0 \phi(s) ,
$$ (co_wage)

where $w_0$ is the **straight-time real wage** and $\phi$ is a nondecreasing **premium schedule** with $\phi(0) \geq 0$.

The straight-time wage $w_0$ varies from day to day; the schedule $\phi$ does not.

Lucas wrote money wages and a money price of output; we follow Sargent and Wallace and measure wages in units of output.

An economist observes daily output $Y$, daily man-hours $H$ and the daily wage bill $B$:

$$
Y = \int_0^1 f(n(s)) \, ds,
\qquad
H = \int_0^1 n(s) \, ds,
\qquad
B = \int_0^1 w(s) n(s) \, ds .
$$ (co_day)

From these the economist computes **average hourly earnings** $\bar w$ and **labor's share** $\xi$:

$$
\bar w = \frac{B}{H},
\qquad
\xi = \frac{B}{Y} = \frac{\bar w H}{Y} .
$$ (co_averages)

Fluctuations in $w_0$ trace out a curve that relates $Y$ to $H$.

Lucas called this curve an **empirical production function**.

Here the firm takes $w_0$ as given and chooses $n(s)$ to maximize $Y - B$.

Hours fall when $w_0$ rises, so a variable that rises with $w_0$ is **countercyclical** in this model and a variable that falls with $w_0$ is **procyclical**.

### Fixed proportions

Let $f(n) = \min\{n, 1\}$ and let $\phi$ be differentiable and strictly increasing.

The firm employs one worker per machine at every instant at which $w_0 \phi(s) < 1$ and no workers at the others.

If the last operating instant $u$ is interior, it satisfies

$$
w_0 \phi(u) = 1 .
$$ (co_margin)

Let

$$
c(u) = \int_0^u \phi(s) \, ds .
$$

Then

$$
Y = u, \qquad H = u, \qquad B = w_0 c(u) .
$$ (co_fixed)

The marginal cost of output is $w_0 c'(u) = w_0 \phi(u)$.

It rises with output because the firm must extend production into hours that workers dislike, even though each machine always uses one worker.

The elasticity of output with respect to man-hours is one.

Average earnings equal labor's share, and {eq}`co_margin` gives

$$
\bar w = \xi = \frac{c(u)}{u \, \phi(u)} .
$$ (co_fixed_share)

Let $\eta(u) = u \phi'(u) / \phi(u)$ be the elasticity of the premium schedule at $u$.

Differentiating {eq}`co_fixed_share` gives Lucas's formula

$$
\frac{d \bar w}{d u} = \frac{1}{u} \Bigl[ 1 - \xi \bigl( 1 + \eta(u) \bigr) \Bigr] .
$$ (co_lucas)

Two forces affect $\bar w$ when the firm lengthens its operating day.

Premium hours have a larger weight in average earnings, which raises $\bar w$; the real wage $w_0$ must fall to make the extra hours profitable, which lowers $\bar w$.

Because $\xi < 1$ and $1 + \eta > 1$, the theory does not restrict the sign of their sum.

Lucas computed that average earnings are acyclical if $\xi = 2/3$ and $\eta = 1/2$, and he regarded an elasticity of $1/2$ as roughly in line with time-and-a-half for overtime.

### Hours as production cells

The fixed-proportions model is a version of Houthakker's.

Treat each instant $s$ as a production cell with capacity $ds$.

If we measure labor in units that cost $w_0$, the cell at $s$ needs $\phi(s)$ units of labor per unit of output, and it operates when $\phi(s) < 1/w_0$.

The capacity of all cells that need at most $x$ units is $G(x) = \phi^{-1}(x)$, and the industry's total labor in these units is $c(u)$.

The power schedule $\phi(s) = s^\eta$ gives $G(x) = x^{1/\eta}$, which is Houthakker's distribution with one variable input.

With this schedule $w_0$ is the wage at $s = 1$, the highest wage of the day, and wages at the first instants are close to zero.

We use it because it gives closed forms.

Let $w_0 \geq 1$, so that the firm closes no later than the end of the day.

Then $c = u^{1 + \eta}/(1 + \eta)$, and output is a Cobb–Douglas function of labor weighted by its premium:

$$
Y = \bigl[ (1 + \eta) \, c \bigr]^{1/(1 + \eta)} .
$$ (co_cd)

Labor's share is $\xi = 1/(1 + \eta)$ for every $w_0 \geq 1$, and $\eta = 1/2$ gives $\xi = 2/3$.

Lucas's economist does not observe $c$.

The economist observes man-hours $H$, which give an hour at midnight the same weight as an hour at noon.

A regression of $\log Y$ on $\log H$ then yields an elasticity of one, although labor's share is $2/3$ and marginal cost rises.

The next figure plots this example.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Fixed proportions, power premium schedule
    name: fig-co-fixed
---
η = 0.5
u = np.linspace(0.01, 1, 200)
c = u**(1 + η) / (1 + η)
w_0 = u**(-η)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(u, u, lw=2, label="man-hours $H$")
axes[0].plot(c, u, lw=2, ls="--", label="labor weighted by premium, $c$")
axes[0].set_xlabel("labor")
axes[0].set_ylabel("output $Y$")
axes[0].legend()

axes[1].plot(u, w_0, lw=2, label="wage at $s = 1$, $w_0$")
axes[1].plot(u, w_0 * c / u, lw=2, ls="--",
             label=r"average hourly earnings $\bar w$")
axes[1].set_xlabel("man-hours $H$")
axes[1].set_ylabel("real wage")
axes[1].set_ylim(0, 4)
axes[1].legend()
plt.tight_layout()
plt.show()
```

The wage $w_0$ falls as man-hours rise, and average hourly earnings are constant at $2/3$.

{ref}`co_ex_schedule` asks which other schedules make average earnings countercyclical or procyclical.

### Smooth substitution

Now let $f$ be twice differentiable with $f' > 0$ and $f'' < 0$.

Lucas solved for the schedule $n(s)$ that maximizes output subject to a limit on cost, $\int_0^1 \phi(s) n(s) \, ds \leq c$.

With a multiplier $\lambda$ on that constraint, the first-order condition is

$$
f'(n(s)) \leq \lambda \phi(s),
\qquad \text{with equality if } n(s) > 0 .
$$ (co_foc)

Marginal cost is $w_0/\lambda$, and it equals the price of output, which is one, when $\lambda = w_0$.

The firm hires fewer workers per machine at instants with higher premiums, and the last worker hired at those instants has a higher marginal product.

Because $\lambda$ determines $n(s)$ at every instant, it determines both $Y$ and $H$, so the model implies a stable empirical production function.

Lucas could establish only that this function is increasing.

Its elasticity can be above or below one and bears no necessary relation to labor's share.

He concluded that his theory was consistent with the evidence "in the nearly vacuous sense that it is consistent with any stable empirical production function and with any cyclical pattern in real wages and labor's share."

## The elasticity of substitution

{cite:t}`SargentWallace1974` showed that the theory has more content than that once we specify $f$.

They let output at instant $s$ be $f(n(s), k)$, where $f$ has constant returns to scale in labor and capital, and continued to treat $k$ as fixed during the day.

### Cobb–Douglas production

Let $f(n, k) = A k^\alpha n^\beta$ with $\alpha + \beta = 1$ and $0 < \alpha < 1$.

```{prf:proposition} Sargent and Wallace: Cobb–Douglas
:label: co_prop_cd

If the instantaneous production function is Cobb–Douglas, and if $\phi(0) > 0$, then

1. $n(s)/n(0)$ does not depend on $w_0$;
2. daily output is $Y = A' k^\alpha H^\beta$, where $A'$ depends on $\phi$ and not on $w_0$ or $k$;
3. $\bar w$ is proportional to $w_0$;
4. labor's share is $\xi = \beta$.
```

```{prf:proof}
Equating the marginal product $\beta A k^\alpha n(s)^{\beta - 1}$ to $w_0 \phi(s)$ gives

$$
n(s) = k \left( \frac{\beta A}{w_0} \right)^{1/\alpha} \phi(s)^{-1/\alpha} ,
$$

which implies part 1.

Part 1 makes $n(s) = g(s) H$, where $g$ depends only on $\phi$ and integrates to one.

Therefore $Y = A k^\alpha H^\beta \int_0^1 g(s)^\beta \, ds$, which is part 2, and $\bar w = w_0 \int_0^1 \phi(s) g(s) \, ds$, which is part 3.

At each instant $w(s) n(s) = \beta f(n(s), k)$, and integrating over the day gives part 4.
```

With a Cobb–Douglas function, averaging over the day changes only the constant term of the production function.

Output per man-hour and average hourly earnings both fall when man-hours rise, and labor's share is constant.

Lucas's model then explains neither observation.

### Daily elasticities

To see what other production functions imply, we compute how the daily aggregates respond to $w_0$.

Write $\epsilon_{a, b}$ for the elasticity of $a$ with respect to $b$ as $w_0$ varies, and set $k = 1$.

Let

$$
\zeta(s) = \frac{w(s) n(s)}{f(n(s))},
\qquad
e(s) = - \frac{\partial \log n(s)}{\partial \log w_0}
$$

be labor's share and the wage elasticity of employment at instant $s$.

With constant returns to scale, $f'' n / f' = -(1 - \zeta)/\sigma$, where $\sigma$ is the elasticity of substitution between labor and capital.

Differentiating $f'(n(s)) = w_0 \phi(s)$ then gives

$$
e(s) = \frac{\sigma}{1 - \zeta(s)} .
$$ (co_e)

Let $E$ and $\operatorname{cov}$ denote means and covariances across instants that weight instant $s$ by its share of man-hours, $n(s)/H$.

Then $E[w] = \bar w$, and we write $\bar e$ for $E[e]$.

```{prf:proposition} Daily elasticities
:label: co_prop_elasticities

Let $f$ be smooth and strictly concave with constant returns to scale, and consider a $w_0$ at which $Y$, $H$ and $B$ are differentiable.

Let $\chi = \operatorname{cov}(e, w)/\bar w$.

Then

$$
\epsilon_{Y, H} = \xi \left( 1 + \frac{\chi}{\bar e} \right),
\qquad
\epsilon_{\bar w, w_0} = 1 - \chi,
\qquad
\epsilon_{\xi, w_0} = 1 - (1 - \xi)(\bar e + \chi) .
$$ (co_elasticities)
```

```{prf:proof}
By the definition of $e(s)$, $dH/d \log w_0 = -\int e \, n \, ds = -\bar e H$.

The marginal product of labor at $s$ is $w(s)$, so $dY/d \log w_0 = -\int w \, e \, n \, ds = -E[e w] H$, where $E[ew] = \bar e \bar w (1 + \chi/\bar e)$.

The ratio of the two derivatives is $dY/dH = \bar w (1 + \chi / \bar e)$, and multiplying by $H/Y$ gives the first formula.

The wage bill satisfies $dB/d \log w_0 = B - E[e w] H$, so $\epsilon_{B, w_0} = 1 - \bar e - \chi$.

Adding $\bar e$, which is $-\epsilon_{H, w_0}$, gives the second formula.

Subtracting $\epsilon_{Y, w_0} = -\xi(\bar e + \chi)$ from $\epsilon_{B, w_0}$ gives the third.
```

Sargent and Wallace derived integrals equivalent to these formulas and drew the lesson that we express with a covariance: a fall in $w_0$ must raise employment proportionately more at high-wage instants than at low-wage instants.

If $\chi = 0$, the elasticity of daily output with respect to man-hours equals labor's share, as in the neoclassical theory.

To match the observations, we need

* $\epsilon_{Y, H}$ equal to one or more,
* $\epsilon_{\bar w, w_0}$ equal to zero or less,
* $\epsilon_{\xi, w_0}$ about zero, because labor's share in the postwar U.S. displayed no pronounced cyclical pattern.

### CES production

Following Sargent and Wallace, let

$$
f(n, k) = \left[ \delta k^{-\rho} + (1 - \delta) n^{-\rho} \right]^{-1/\rho},
\qquad
0 < \delta < 1, \ \rho > -1,
\qquad
\sigma = \frac{1}{1 + \rho} .
$$ (co_ces)

With $k = 1$, equating the marginal product to the wage gives labor's share at instant $s$ as a function of the wage at $s$:

$$
\zeta(s) = (1 - \delta)^\sigma \, w(s)^{1 - \sigma} .
$$ (co_zeta)

If $\sigma < 1$, then $\zeta$ and hence $e$ are higher at instants with higher wages, so $\chi > 0$; if $\sigma > 1$, they are lower and $\chi < 0$.

{prf:ref}`co_prop_elasticities` then implies the following.

```{prf:corollary}
:label: co_cor_sigma

Let the instantaneous production function be CES and let $w(s)$ take at least two values at instants with $n(s) > 0$.

If $\sigma < 1$, then $\epsilon_{Y, H} > \xi$ and $\epsilon_{\bar w, w_0} < 1$.

If $\sigma = 1$, both hold with equality, and if $\sigma > 1$, both inequalities are reversed.
```

In Lucas's model, then, an estimated elasticity of output with respect to man-hours that exceeds labor's share is evidence that $\sigma < 1$.

With a single wage all day, the same estimate would contradict the model for every $\sigma$.

Sargent and Wallace explained the mechanism with a graph of the logarithm of the marginal product of labor against the logarithm of the employment–capital ratio, which we redraw here for $\delta = 0.25$.

```{code-cell} ipython3
δ = 0.25


def output(n, σ, δ=δ):
    "CES output per unit of capital."
    if σ == 1:
        return n**(1 - δ)
    ρ = 1 / σ - 1
    return n * (δ * n**ρ + 1 - δ)**(-1 / ρ)


def marginal_product(n, σ, δ=δ):
    return (1 - δ) * (output(n, σ, δ) / n)**(1 / σ)
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Marginal product of labor, log scales
    name: fig-co-mpl
---
fig, ax = plt.subplots()
for σ, x_max in ((1, 3), (0.5, 2.5), (0.1, 0.5)):
    x = np.linspace(-3, x_max, 300)
    ax.plot(x, np.log(marginal_product(np.exp(x), σ)), lw=2,
            label=rf"$\sigma = {σ}$")
ax.set_xlabel(r"$\log (n/k)$")
ax.set_ylabel(r"$\log (\partial y / \partial n)$")
ax.legend()
plt.show()
```

A change in $w_0$ shifts $\log w(s)$ by the same amount at every instant.

When $\sigma = 1$ the curve is a line, and employment changes in the same proportion at every instant.

When $\sigma < 1$ the curve is concave, and employment changes proportionately more at instants with high wages, where $n/k$ is low and the curve is flat.

### Two shifts

Sargent and Wallace computed the three elasticities for a day with two shifts of equal length.

The premium schedule is $\phi(s) = 1$ for $s < 1/2$ and $\phi(s) = 1.5$ for $s \geq 1/2$, and $\delta = 0.25$.

When $\sigma < 1$, the marginal product of labor at zero employment is finite:

$$
f'(0) = (1 - \delta)^{-1/\rho} = (1 - \delta)^{-\sigma/(1 - \sigma)} .
$$ (co_choke)

The firm operates the second shift only if $1.5 \, w_0 < f'(0)$.

The code below solves for employment in each shift, using {eq}`co_zeta`, and evaluates {eq}`co_elasticities`.

It accepts any list of instants with premiums `φ` and lengths `m`.

```{code-cell} ipython3
def employment(w, σ, δ=δ):
    "Employment per unit of capital at which the marginal product is w."
    if σ == 1:
        return ((1 - δ) / w)**(1 / δ)
    ρ = 1 / σ - 1
    ζ = (1 - δ)**σ * w**(1 - σ)
    return np.where(ζ < 1, ((1 - δ) * np.maximum(1 - ζ, 0) / (δ * ζ))
                    **(1 / ρ), 0.0)


def daily_aggregates(w_0, σ, φ, m, δ=δ):
    "Output, man-hours and the wage bill."
    w = w_0 * φ
    n = employment(w, σ, δ)
    return m @ output(n, σ, δ), m @ n, m @ (w * n)


def daily_elasticities(w_0, σ, φ, m, δ=δ):
    "Elasticities (Y, H), (w_bar, w_0), (ξ, w_0) and labor's share."
    w = w_0 * φ
    n = employment(w, σ, δ)
    on = n > 0
    w, n, m = w[on], n[on], m[on]
    Y, H, B = m @ output(n, σ, δ), m @ n, m @ (w * n)
    e = σ / (1 - (1 - δ)**σ * w**(1 - σ))
    w_bar, ξ = B / H, B / Y
    e_bar = m @ (n * e) / H
    χ = m @ (n * e * (w - w_bar)) / (H * w_bar)
    return ξ * (1 + χ / e_bar), 1 - χ, 1 - (1 - ξ) * (e_bar + χ), ξ
```

We check the formulas against numerical derivatives of the aggregates.

```{code-cell} ipython3
φ_2, m_2 = np.array([1.0, 1.5]), np.array([0.5, 0.5])

step = 1e-5
for w_0, σ in ((0.7, 0.3), (0.8, 0.4), (0.9, 1)):
    up = np.log(daily_aggregates(w_0 * np.exp(step), σ, φ_2, m_2))
    down = np.log(daily_aggregates(w_0 * np.exp(-step), σ, φ_2, m_2))
    dY, dH, dB = (up - down) / (2 * step)
    print(f"w_0 = {w_0}, σ = {σ}")
    print("  formulas:   ", np.round(
        daily_elasticities(w_0, σ, φ_2, m_2)[:3], 4))
    print("  derivatives:", np.round([dY / dH, dB - dH, dB - dY], 4))
```

The next cell recomputes Sargent and Wallace's Table 1.

```{code-cell} ipython3
wages = (0.7, 0.8, 0.9)
print("      " + "".join(f"|      w_0 = {w_0}       " for w_0 in wages))
print("  σ   " + "|  Y,H   w_bar     ξ   " * 3)
for σ in np.append(np.round(np.arange(0.05, 1, 0.05), 2), 1):
    row = f"{σ:.2f}  "
    for w_0 in wages:
        a, b, c, _ = daily_elasticities(w_0, σ, φ_2, m_2)
        row += f"|{a:5.2f} {b:7.2f} {c:7.2f}  "
    print(row)
```

Our numbers agree with theirs to within 0.02, with one exception.

```{note}
For $\sigma = 0.15$ and $w_0 = 0.7$, their table reports $\epsilon_{Y, H} = 1.40$, and we compute 1.04.

Their other two entries in that row, $-6.78$ and $-5.84$, agree with ours.

By {eq}`co_elasticities`, those two entries and 1.40 would together require labor's share to be about 0.33, but it is 0.79 at these parameters, so two digits of 1.04 were probably transposed.
```

Sargent and Wallace drew three conclusions from the table, the third of which we qualify below.

* For $w_0 = 0.7$ and $w_0 = 0.8$, some values of $\sigma$ well below one make $\epsilon_{Y, H} > 1$, $\epsilon_{\bar w, w_0} < 0$ and $\epsilon_{\xi, w_0} < 0$.
* For $w_0 = 0.9$, no value of $\sigma$ does so.
* Each elasticity jumps at the value of $\sigma$ below which the second shift closes, and below that value the model is a one-shift model in which $\epsilon_{\bar w, w_0} = 1$ and $\epsilon_{\xi, w_0} = 1 - \sigma$.

They found in the table that whenever one of the three inequalities holds, so do the other two.

On a finer grid this is only approximately true.

```{code-cell} ipython3
def critical_σ(w_0, φ_max=1.5):
    "Value of σ at which the second shift closes."
    a = np.log(φ_max * w_0) / -np.log(1 - δ)     # equals σ / (1 - σ)
    return a / (1 + a)


for w_0 in wages:
    σ_c = critical_σ(w_0)
    grid = σ_c + np.geomspace(1e-8, 1 - σ_c - 1e-3, 5_000)
    E = np.array([daily_elasticities(w_0, σ, φ_2, m_2) for σ in grid])
    print(f"w_0 = {w_0}: second shift operates if σ > {σ_c:.3f}")
    for name, holds in (("  ε(Y,H)   >= 1", E[:, 0] >= 1),
                        ("  ε(w_bar) <= 0", E[:, 1] <= 0),
                        ("  ε(ξ)     <= 0", E[:, 2] <= 0)):
        print(name, f"for σ up to {grid[holds].max():.3f}"
              if holds.any() else "never")
```

With $w_0 = 0.8$, the three inequalities all hold for $\sigma$ between 0.388 and 0.424.

The next figure plots two of the elasticities against $\sigma$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Two-shift elasticities as functions of σ
    name: fig-co-two-shift
---
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for w_0, color in zip(wages, ("C0", "C1", "C2")):
    σ_c = critical_σ(w_0)
    below = np.linspace(0.03, σ_c - 1e-6, 100)
    above = σ_c + np.geomspace(1e-6, 1 - σ_c - 1e-3, 1_500)
    pieces = [(below, None), (above, rf"$w_0 = {w_0}$")]
    if σ_c > 0.5:                  # elasticities are continuous at σ_c
        pieces = [(np.append(below, above), rf"$w_0 = {w_0}$")]
    for grid, label in pieces:
        E = np.array([daily_elasticities(w_0, σ, φ_2, m_2) for σ in grid])
        for j in (0, 1):
            axes[j].plot(grid, E[:, j], color=color, lw=2, label=label)
for ax, target in zip(axes, (1, 0)):
    ax.axhline(target, color="0.5", lw=1, ls="--")
    ax.set_xlabel(r"$\sigma$")
axes[0].set_ylabel(r"$\epsilon_{Y, H}$")
axes[1].set_ylabel(r"$\epsilon_{\bar w, w_0}$")
axes[1].set_ylim(-3, 1.2)
axes[0].legend()
plt.tight_layout()
plt.show()
```

The left panel has a dashed line at one and the right panel has a dashed line at zero.

The observations require a curve above the first line and below the second.

### The critical elasticity one-half

The behavior of the model near the critical value of $\sigma$ depends on how employment in a shift responds to its wage when the shift is about to close.

As $n \to 0$ with $\sigma < 1$, {eq}`co_ces` implies that $1 - \zeta$ behaves like $\frac{\delta}{1 - \delta} n^\rho$, so {eq}`co_e` implies

$$
- \frac{\partial n}{\partial \log w_0} = e \, n \approx \frac{\sigma (1 - \delta)}{\delta} \, n^{1 - \rho} .
$$ (co_edge)

If $\sigma < 1/2$, then $\rho > 1$ and this response is unbounded as the shift closes.

If $\sigma > 1/2$, then $\rho < 1$ and the response goes to zero.

{ref}`co_ex_half` asks you to show that, as a consequence, $\epsilon_{\bar w, w_0} \to -\infty$ and $\epsilon_{Y, H}$ approaches a limit above one as the second shift closes if $\sigma < 1/2$, and that both elasticities approach their one-shift values if $\sigma > 1/2$.

The second shift closes at $\sigma = 1/2$ when $1.5 \, w_0 = f'(0) = 4/3$, which gives $w_0 = 8/9 \approx 0.89$.

For $w_0$ between $2/3$ and $8/9$, the second shift closes at a critical $\sigma$ between zero and $1/2$, and an interval of values of $\sigma$ just above the critical one therefore satisfies all three inequalities.

For $w_0 < 2/3$ the second shift operates at every $\sigma$.

For $w_0 = 0.9$ the critical value is 0.511, and the apparent jump in Sargent and Wallace's table is a steep but continuous change.

The same value of $\sigma$ separates the cases in {doc}`houthakker_aggregation`, where the density of cells that generates a CES function is infinite at the lowest labor requirement if $\sigma < 1/2$ and zero if $\sigma > 1/2$.

(That lecture uses $\rho$ with the opposite sign: there $\sigma = 1/(1 - \rho)$.)

Both results describe how much labor an industry adds when the reciprocal of the wage first rises above the lowest labor requirement.

### The range of straight-time wages

For a given $\sigma$, the two-shift model satisfies the three inequalities only if $w_0$ lies in a narrow interval just below the wage at which the second shift closes.

```{code-cell} ipython3
print("   σ    interval of w_0 in which all three inequalities hold")
for σ in (0.1, 0.2, 0.3, 0.4, 0.45):
    w_close = (1 - δ)**(-σ / (1 - σ)) / 1.5
    grid = w_close * (1 - np.geomspace(1e-7, 0.5, 4_000))
    E = np.array([daily_elasticities(w_0, σ, φ_2, m_2) for w_0 in grid])
    holds = (E[:, 0] >= 1) & (E[:, 1] <= 0) & (E[:, 2] <= 0)
    print(f"  {σ:.2f}     {grid[holds].min():.3f} to {grid[holds].max():.3f}")
```

The widest of these intervals spans about 3 percent of the straight-time wage.

The third inequality is weaker than the observation that labor's share is roughly acyclical, because $\epsilon_{\xi, w_0}$ is large and negative when the second shift is about to close.

The range of wages that matches all three observations is therefore narrower still: requiring $\epsilon_{\xi, w_0} > -0.5$ as well shrinks the interval for $\sigma = 0.4$ from 3.1 percent to 1.7 percent of the wage at which the second shift closes.

Sargent and Wallace recognized this dependence on $w_0$.

They observed that output per man-hour can rise with man-hours over one range of straight-time wages and fall over another.

## The premium schedule

The two-shift schedule has one step, so the firm can add high-wage hours only when the second shift is close to its shutdown point.

With a continuous schedule, some instant is always at that margin if the firm closes for part of the day.

Consider the linear schedule

$$
\phi(s) = 1 + b s, \qquad b > 0,
$$ (co_linear)

and suppose that the last operating instant $u$, which satisfies $w_0 (1 + b u) = f'(0)$, is less than one.

The following result is not in either paper.

It holds for any smooth, strictly concave $f$ with $f(0) = 0$ and $f'(0)$ finite, whether or not $f$ is CES.

```{prf:proposition} A linear premium schedule
:label: co_prop_linear

If $\phi(s) = 1 + b s$ and the firm closes at $u < 1$, then

$$
\epsilon_{Y, H} < 1
\qquad \text{and} \qquad
\epsilon_{\bar w, w_0} > 0 .
$$
```

```{prf:proof}
Use employment $n$ rather than $s$ as the variable of integration.

From $f'(n(s)) = w_0 (1 + b s)$ we have $ds = f''(n) \, dn / (b w_0)$, and $n$ falls from $n_0 = n(0)$ at $s = 0$ to zero at $s = u$.

Let $q = b w_0$, $f_0 = f(n_0)$ and $I = \int_0^{n_0} f'(n)^2 \, dn$.

Integrating by parts and using $f'(n_0) = w_0$,

$$
\begin{aligned}
q H &= \int_0^{n_0} n \, |f''(n)| \, dn = f_0 - n_0 w_0, \\
q Y &= \int_0^{n_0} f(n) \, |f''(n)| \, dn = I - f_0 w_0, \\
q B &= \int_0^{n_0} n f'(n) \, |f''(n)| \, dn = \tfrac{1}{2} \left( I - n_0 w_0^2 \right) .
\end{aligned}
$$

Because $e \, n = f'/|f''|$, we also have $q \int e \, n \, ds = \int_0^{n_0} f' \, dn = f_0$ and $q \int w \, e \, n \, ds = I$.

The ratio of the last two integrals is $dY/dH = I/f_0$, so

$$
\epsilon_{Y, H} = \frac{I}{f_0} \, \frac{f_0 - n_0 w_0}{I - f_0 w_0} ,
$$

which is less than one if and only if $f_0^2 < n_0 I$.

Since $f_0 = \int_0^{n_0} f' \, dn$ and $f'$ is not constant, this is the Cauchy–Schwarz inequality.

For average earnings, $\epsilon_{\bar w, w_0} = \epsilon_{B, w_0} - \epsilon_{H, w_0}$, which equals

$$
1 - \frac{2 I}{I - n_0 w_0^2} + \frac{f_0}{f_0 - n_0 w_0} .
$$

Let $z = n_0 w_0/f_0 \in (0, 1)$ be labor's share at $s = 0$.

The Cauchy–Schwarz inequality gives $n_0 w_0^2 / I < z^2$, so the expression exceeds

$$
1 - \frac{2}{1 - z^2} + \frac{1}{1 - z} = \frac{z (1 - z)}{1 - z^2} = \frac{z}{1 + z} > 0 .
$$
```

With fixed proportions $f'$ is constant, the Cauchy–Schwarz inequality holds with equality, and $\epsilon_{Y, H} = 1$, as Lucas found.

While the firm closes for part of the day, a linear schedule therefore cannot make output per man-hour or average earnings procyclical, however small $\sigma$ is.

It can bring $\epsilon_{Y, H}$ close to one over a wide range of straight-time wages.

The two-shift schedule differs from the linear one in that it is flat after its step.

To check that this feature, and not the jump, accounts for Sargent and Wallace's results, we also study a smooth schedule that rises steeply near $s = 1/2$ and then flattens:

$$
\phi(s) = 1 + \frac{0.5}{1 + e^{-\kappa (s - 1/2)}} .
$$ (co_step)

It approaches the two-shift schedule as $\kappa \to \infty$, and we set $\kappa = 20$.

To compute the elasticities, we use Gauss–Legendre nodes that are concentrated near the closing time $u$, because {eq}`co_edge` says that $e \, n$ changes rapidly there.

```{code-cell} ipython3
nodes, weights = np.polynomial.legendre.leggauss(400)
nodes, weights = (nodes + 1) / 2, weights / 2


def choke_wage(σ, δ=δ):
    "Marginal product of labor at zero employment, for σ < 1."
    return (1 - δ)**(-σ / (1 - σ))


def discretize(w_0, σ, φ, φ_inverse, δ=δ):
    "Premiums and lengths of instants for an increasing schedule φ."
    u, p = 1.0, 1.0
    if σ < 1 and choke_wage(σ, δ) / w_0 < φ(1.0):
        u = φ_inverse(choke_wage(σ, δ) / w_0)     # closing time
        p = max(1.0, 1 / σ - 1)    # makes e * n smooth in the nodes near u
    s = u * (1 - nodes**p)
    return φ(s), u * p * nodes**(p - 1) * weights


def linear_schedule(w_0, σ, b=1.0, δ=δ):
    return discretize(w_0, σ, lambda s: 1 + b * s,
                      lambda x: (x - 1) / b, δ)


def φ_step(s, κ=20):
    return 1 + 0.5 / (1 + np.exp(-κ * (s - 0.5)))


def step_schedule(w_0, σ, κ=20, δ=δ):
    return discretize(w_0, σ, lambda s: φ_step(s, κ),
                      lambda x: 0.5 - np.log(0.5 / (x - 1) - 1) / κ, δ)
```

The next figure compares the three schedules when $\sigma = 0.2$ and $b = 1$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Three premium schedules, σ = 0.2
    name: fig-co-schedules
---
σ = 0.2
w_close = choke_wage(σ) / 1.5
w_grid = np.sort(np.concatenate([
    np.linspace(0.45, 0.99 * choke_wage(σ), 300),
    w_close * (1 + np.linspace(-0.05, 0.05, 400)),
    w_close * (1 - np.geomspace(1e-6, 0.1, 300))]))

two = np.array([daily_elasticities(w_0, σ, φ_2, m_2) for w_0 in w_grid])
linear = np.array([daily_elasticities(w_0, σ, *linear_schedule(w_0, σ))
                   for w_0 in w_grid])
smooth = np.array([daily_elasticities(w_0, σ, *step_schedule(w_0, σ))
                   for w_0 in w_grid])
two[np.searchsorted(w_grid, w_close)] = np.nan     # break line at the jump

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for j, (ax, target) in enumerate(zip(axes, (1, 0))):
    ax.plot(w_grid, two[:, j], lw=2, label="two shifts")
    ax.plot(w_grid, linear[:, j], lw=2, label=r"$\phi(s) = 1 + s$")
    ax.plot(w_grid, smooth[:, j], lw=2, ls="--", label="smooth step")
    ax.axhline(target, color="0.5", lw=1, ls="--")
    ax.set_xlabel("$w_0$")
axes[0].set_ylabel(r"$\epsilon_{Y, H}$")
axes[1].set_ylabel(r"$\epsilon_{\bar w, w_0}$")
axes[1].set_ylim(-3, 1.2)
axes[0].legend()
plt.tight_layout()
plt.show()

holds = (smooth[:, 0] >= 1) & (smooth[:, 1] <= 0) & (smooth[:, 2] <= 0)
print("smooth step: all three inequalities hold for w_0 from "
      f"{w_grid[holds].min():.3f} to {w_grid[holds].max():.3f}")
```

Under the linear schedule, $\epsilon_{Y, H}$ is between 0.96 and 1 at every $w_0$ that makes the firm close for part of the day.

The elasticity $\epsilon_{\bar w, w_0}$ is then about one-half, so average earnings are countercyclical but move about half as much as the straight-time wage.

At lower values of $w_0$ the firm operates all day and both elasticities move toward their values in a one-shift model.

The smooth step satisfies the three inequalities, as the two-shift schedule does, and it does so again only in a narrow range of wages.

In that range the firm closes on the upper flat part of the schedule or has just begun to operate all day, so a small fall in $w_0$ adds a large amount of labor at hours that pay a high premium.

To see what Lucas's regressions would find, we let $w_0$ fluctuate under a linear schedule and regress $\log Y$ and $\log \bar w$ on $\log H$.

For this experiment we choose parameters that make labor's share about two-thirds, as in U.S. data.

When $\sigma = 1$, labor's share is $1 - \delta$, so we set $\delta = 1/3$.

When $\sigma < 1$ and the firm closes at $u < 1$, $\zeta(u) = 1$ and {eq}`co_zeta` implies that labor's share at instant $s$ is

$$
\zeta(s) = \left[ \frac{\phi(s)}{\phi(u)} \right]^{1 - \sigma} ,
$$ (co_share_closing)

which does not depend on $\delta$.

Labor's share is therefore low only if the premium at closing is high relative to premiums earlier in the day.

Under a linear schedule, a premium of time-and-a-half at closing would make labor's share 0.83 or more.

A share near $2/3$ requires a premium at closing of about three for low values of $\sigma$.

We therefore set $b = 4$ and, for $\sigma < 1$, draw $w_0$ from an interval around $f'(0)/3$, so that the firm closes near the middle of the day.

For $\sigma = 1$ the firm never closes, and the scale of $w_0$ does not matter.

```{code-cell} ipython3
rng = np.random.default_rng(1970)
draws = rng.uniform(0.31, 0.36, 200)
δ_r, b_r = 1 / 3, 4

print("   σ    log Y on log H    log w_bar on log H    mean labor share")
for σ in (0.1, 0.2, 0.4, 1):
    scale = choke_wage(σ, δ_r) if σ < 1 else 1
    data = np.array([
        daily_aggregates(w_0, σ, *linear_schedule(w_0, σ, b_r, δ_r), δ_r)
        for w_0 in scale * draws])
    Y, H, B = np.log(data.T)
    slope_Y = np.polyfit(H, Y, 1)[0]
    slope_w = np.polyfit(H, B - H, 1)[0]
    print(f"  {σ:.1f}{slope_Y:>14.2f}{slope_w:>20.2f}"
          f"{np.mean(np.exp(B - Y)):>22.2f}")
```

When $\sigma$ is low, the elasticity of output with respect to man-hours is above 0.9 and far above labor's share, even though the firm faces diminishing returns to labor at every instant.

Lucas's first observation thus emerges at a realistic labor share, but only with a premium at closing of about three, which is well above time-and-a-half.

His second observation does not emerge.

The slopes in the second column are negative, so average earnings fall when man-hours rise, as {prf:ref}`co_prop_linear` says they must for $\sigma < 1$.

When $\sigma = 1$, the regression of output recovers the labor exponent of the instantaneous Cobb–Douglas function.

These results separate the two observations that Lucas set out to explain.

A low elasticity of substitution and a rising premium schedule together explain an output elasticity near one for a wide range of wages.

In our examples, acyclical or procyclical average earnings also require a schedule that is flat enough at the last hours that the firm adds.

With fixed proportions, {eq}`co_lucas` says how flat: $\eta(u) \leq 1/\xi - 1$.

## Applications

Lucas and Sargent and Wallace studied one side of a labor market.

The premium schedule $\phi$ and the fluctuations in $w_0$ came from outside their models.

Lucas wrote that a deeper analysis "would, of course, go behind the schedule $\phi(s)$ to the preference functions of labor suppliers."

(co_hansen_sargent)=
### An equilibrium premium

{cite:t}`HansenSargent1988` supplied such an analysis in a stochastic growth model.

In this section $c_t$ is consumption, $A$ is a weight on leisure, and $\beta$ is a discount factor.

A household has one unit of time and utility $\log c_t + A \log \ell_t$ over consumption and leisure.

It can work zero hours, a straight-time shift of length $h_1$, or both that shift and an overtime shift of length $h_2$.

Following {cite:t}`Rogerson1988` and {cite:t}`Hansen1985`, the household trades employment lotteries.

Let $n_{1t}$ be the fraction of people who work the straight-time shift and $n_{2t}$ the fraction who also work overtime.

Expected utility is

$$
\log c_t - a_1 (n_{1t} - n_{2t}) - a_2 n_{2t},
\qquad
a_1 = -A \log(1 - h_1),
\quad
a_2 = -A \log(1 - h_1 - h_2) .
$$ (co_hs_utility)

Output is a sum over the two shifts of a Cobb–Douglas function, multiplied by a technology shock $z_t$:

$$
y_t = z_t k_t^{\alpha} \left\{ h_1 \left[ n_{1t} - \tfrac{d}{2} (n_{1t} - n_{1, t-1})^2 \right]^{1 - \alpha} + h_2 \, n_{2t}^{1 - \alpha} \right\} .
$$ (co_hs_output)

We write $\alpha$ for the capital exponent, which they call $\theta$.

The term multiplied by $d$ is a cost of adjusting straight-time employment.

Overtime workers are already employed on the straight-time shift, so adjusting overtime is free.

In a steady state the adjustment cost is zero, and the wage in each shift equals both the marginal product of an hour of labor and the marginal rate of substitution:

$$
w_1 = \frac{a_1 c}{h_1},
\qquad
w_2 = \frac{(a_2 - a_1) c}{h_2} .
$$

The overtime premium is therefore

$$
\frac{w_2}{w_1}
= \frac{h_1}{h_2} \,
\frac{\log(1 - h_1) - \log(1 - h_1 - h_2)}{-\log(1 - h_1)} ,
$$ (co_hs_premium)

which depends only on the lengths of the two shifts.

It exceeds one because the marginal utility of leisure rises as leisure falls.

Hansen and Sargent took $h_1$ and $h_2$ as given, so their model determines the premium but not the lengths of the shifts.

They set $h_1 = 0.46$ and $h_2 = 0.13$, which correspond to shifts of 37 and 10 hours in an 80-hour week.

The cell below computes the steady state at their parameter values.

```{code-cell} ipython3
def overtime_premium(h_1, h_2):
    return ((np.log(1 - h_1) - np.log(1 - h_1 - h_2)) / h_2
            / (-np.log(1 - h_1) / h_1))


h_1, h_2 = 0.46, 0.13
α, A, β, δ_k = 0.36, 2, 0.99, 0.025      # δ_k is the depreciation rate

premium = overtime_premium(h_1, h_2)
ratio = premium**(-1 / α)                # n_2 / n_1, from marginal products
yk = (1 / β - 1 + δ_k) / α               # y / k, from the Euler equation
S = h_1 + h_2 * ratio**(1 - α)
n_1 = ((1 - α) * h_1 / (-A * np.log(1 - h_1))
       / (S * (1 - δ_k / yk)))           # straight-time labor supply
k = n_1 * (S / yk)**(1 / (1 - α))
w_1 = (1 - α) * (k / n_1)**α

print(f"k = {k:.4f},  n_1 = {n_1:.4f},  n_2 = {ratio * n_1:.4f}")
print(f"w_1 = {w_1:.4f},  w_2 = {premium * w_1:.4f},  "
      f"w_2 / w_1 = {premium:.2f}")
```

These numbers agree to four significant digits with the means that Hansen and Sargent reported.

They set $h_2$ arbitrarily and wrote that they got close to the "time and a half" that they sought to explain "with little coaxing."

With $d = 0$, the wages on both shifts are proportional to $c_t$ at every date, so the premium is constant over time and {prf:ref}`co_prop_cd` applies: $n_{2t}$ is a constant multiple of $n_{1t}$.

In U.S. data overtime employment fluctuates more than straight-time employment and responds sooner to an innovation in output.

Hansen and Sargent therefore set $d > 0$, which makes straight-time employment respond slowly and overtime employment respond at once.

They noted that overtime employment nevertheless fluctuates less in their model than in the data.

In their model, unlike in Sargent and Wallace's calculations, technology shocks shift the instantaneous production function.

Output per man-hour can then rise with man-hours even though the instantaneous function is Cobb–Douglas.

### Overtime and the propagation of shocks

{cite:t}`Hall1996` used a version of this model to study how technology shocks spread over time.

He kept the two shifts, the lotteries and a Cobb–Douglas function for each shift, added shocks to government purchases, and replaced the adjustment cost with a timing restriction.

Firms choose $n_{1t}$ before they observe the shocks of date $t$ and choose $n_{2t}$ after they observe them.

When technology improves unexpectedly, firms can raise employment at first only by adding overtime.

In the next period they raise straight-time employment, and overtime employment falls part of the way back to its steady-state level.

Hall estimated the model by maximum likelihood with quarterly U.S. data for 1955–1992.

His point estimates imply a straight-time shift of 34.7 hours a week and an overtime shift of 12.2 hours.

At those estimates, a technology shock of 1 percent raises output by 1.09 percent in the first quarter and by 1.48 percent in the second.

Hall compared his model with a version of the labor hoarding model of {cite:t}`BurnsideEichenbaumRebelo1993`, in which firms adjust workers' effort after they observe shocks.

In that model the same shock raises output by 1.20 percent and then by 1.37 percent.

The first-order autocorrelation of output growth is 0.30 in the overtime model, 0.17 in the effort model and 0.42 in the data.

The overtime model thus propagates shocks more strongly than the effort model, and it does so with overtime employment, which is measured, in place of effort, which is not.

Hall reported that overtime employment is more than twice as volatile as total employment in the data but has nearly the same volatility as total employment in his model.

Without the one-period restriction on $n_{1t}$, the model would make $n_{2t}$ proportional to $n_{1t}$, as {prf:ref}`co_prop_cd` says.

Hall omitted adjustment costs to sharpen the contrast between his two models, and he noted that adding them can make overtime employment more than twice as volatile as total employment.

## Concluding remarks

Lucas's model and Houthakker's model both distinguish an aggregate production function from the production functions that operate beneath it.

In Houthakker's model the aggregate depends on the distribution of technologies across cells.

In Lucas's model it depends on the distribution of wages across hours.

When wages differ across hours, the elasticity in a regression of output on man-hours need not equal labor's share.

It does when the instantaneous function is Cobb–Douglas.

Sargent and Wallace used this fact to learn about the elasticity of substitution from time series on output, capital and labor, which many economists had thought to be uninformative about it.

Hansen and Sargent derived the overtime premium from preferences, given the lengths of the two shifts, and Hall used the distinction between straight time and overtime to explain how shocks are propagated.

## Exercises

```{exercise}
:label: co_ex_schedule

This exercise studies average hourly earnings in Lucas's fixed-proportions model, where {eq}`co_fixed_share` gives $\bar w = c(u) / (u \phi(u))$.

1. Show that $\bar w$ is the same for every $u \in (0, 1]$ only if $\phi(s) = \phi(1) s^\eta$ for some $\eta \geq 0$.
2. Show that $\bar w$ falls as $u$ rises if $\phi(s) = 1 + b s$ with $b > 0$.
3. Let $\phi(s) = 1$ for $s < 1/2$ and $\phi(s) = 1.5$ for $s \geq 1/2$. Suppose that $w_0 = 2/3$, so that the firm earns zero profit on each hour of the second shift and is willing to operate any $u \in [1/2, 1]$. Show that $\bar w$ rises with $u$.
4. Plot $\bar w$ against $u$ for the schedules in parts 2 and 3, with $b = 1$, and for the smooth step {eq}`co_step` with $\kappa = 40$. Relate the results to {eq}`co_lucas`.
```

```{solution-start} co_ex_schedule
:class: dropdown
```

Here is one solution.

For part 1, let $a(u) = c(u)/u$ be the average premium and suppose that $a(u)/\phi(u) = \xi$ for all $u$.

Since $c(u) = u a(u)$, we have $\phi(u) = c'(u) = a(u) + u a'(u)$.

Substituting $\phi = a/\xi$ gives $u a'(u) / a(u) = 1/\xi - 1$, so $a$ is proportional to $u^\eta$ with $\eta = 1/\xi - 1$, and so is $\phi$.

Because $\phi$ is nondecreasing, $a \leq \phi$, so $\xi \leq 1$ and $\eta \geq 0$.

For part 2, $c(u) = u + b u^2/2$ and

$$
\bar w = \frac{1 + b u / 2}{1 + b u} = \frac{1}{2} \left( 1 + \frac{1}{1 + b u} \right) ,
$$

which decreases in $u$.

For part 3, $c(u) = 1/2 + 1.5 (u - 1/2) = 1.5 u - 1/4$ for $u \geq 1/2$.

With $w_0 = 1/1.5$,

$$
\bar w = \frac{w_0 c(u)}{u} = 1 - \frac{1}{6 u} ,
$$

which rises from $2/3$ at $u = 1/2$ to $5/6$ at $u = 1$.

For part 4:

```{code-cell} ipython3
u = np.linspace(0.01, 1, 1_000)
u_2 = u[u >= 0.5]


def step_cost(u, κ=40):
    "Integral of φ_step from 0 to u."
    return u + 0.5 / κ * (np.logaddexp(0, κ * (u - 0.5))
                          - np.logaddexp(0, -κ * 0.5))


fig, ax = plt.subplots()
ax.plot(u, (1 + u / 2) / (1 + u), lw=2, label=r"$\phi(s) = 1 + s$")
ax.plot(u_2, 1 - 1 / (6 * u_2), lw=2, label="two shifts, second shift open")
ax.plot(u, step_cost(u) / (u * φ_step(u, 40)), lw=2, ls="--",
        label="smooth step")
ax.set_xlabel("man-hours $u$")
ax.set_ylabel(r"average hourly earnings $\bar w$")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, fontsize=9)
plt.show()
```

By {eq}`co_lucas`, $\bar w$ rises with $u$ if $\eta(u) < 1/\xi - 1$.

Where the smooth schedule rises steeply, $\eta(u)$ is large and $\bar w$ falls.

Where the schedule flattens, $\eta(u)$ is near zero and $\bar w$ rises, because the firm adds premium hours while $w_0$ hardly changes.

Average earnings are procyclical only on the upper flat part.

On the lower flat part all hours pay the straight-time wage, $\xi$ is near one, and $\bar w$ is constant.

```{solution-end}
```

```{exercise}
:label: co_ex_half

Consider the two-shift model with the CES function {eq}`co_ces`, $k = 1$ and $\sigma < 1$.

Let $w_0$ rise toward the value $f'(0)/1.5$ at which the second shift closes, so that second-shift employment $n_2$ falls to zero, while first-shift employment $n_1$ stays positive.

1. Derive {eq}`co_edge`.
2. Show that if $\sigma < 1/2$, then $\epsilon_{\bar w, w_0} \to -\infty$ and $\epsilon_{Y, H} \to f'(0) \, n_1 / y_1 > 1$, where $y_1 = f(n_1)$.
3. Show that if $\sigma > 1/2$, both elasticities approach their values in a one-shift model.
4. Check the limits in parts 2 and 3 numerically for $\sigma = 0.3$ and $\sigma = 0.7$.
```

```{solution-start} co_ex_half
:class: dropdown
```

Here is one solution.

For part 1, {eq}`co_ces` gives $f'(n) = (1 - \delta)(f/n)^{1 + \rho}$, so

$$
1 - \zeta = 1 - (1 - \delta) \left( \frac{f}{n} \right)^{\rho}
= 1 - \frac{(1 - \delta) n^{-\rho}}{\delta + (1 - \delta) n^{-\rho}}
= \frac{\delta n^\rho}{\delta n^\rho + 1 - \delta} .
$$

As $n \to 0$ with $\rho > 0$, this is approximately $\delta n^\rho/(1 - \delta)$, and $e \, n = \sigma n/(1 - \zeta)$ gives {eq}`co_edge`.

For parts 2 and 3, let $r_i = e_i n_i$ for $i = 1, 2$.

With shifts of equal length,

$$
\epsilon_{Y, H} = \frac{w_0 r_1 + 1.5 w_0 r_2}{r_1 + r_2} \, \frac{n_1 + n_2}{y_1 + y_2},
\qquad
\epsilon_{\bar w, w_0} = 1 + \frac{r_1 + r_2}{n_1 + n_2} - \frac{r_1 + 1.5 r_2}{n_1 + 1.5 n_2} .
$$

If $\sigma < 1/2$, then $n_2 \to 0$ and $r_2 \to \infty$ while $r_1$ stays finite.

Therefore $\epsilon_{Y, H} \to 1.5 w_0 \, n_1/y_1 = f'(0) \, n_1/y_1$.

Since $f$ is strictly concave with $f(0) = 0$, $y_1 < f'(0) n_1$, and the limit exceeds one.

The coefficient on $r_2$ in $\epsilon_{\bar w, w_0}$ tends to $(1 - 1.5)/n_1 < 0$, so $\epsilon_{\bar w, w_0} \to -\infty$.

If $\sigma > 1/2$, then $n_2 \to 0$ and $r_2 \to 0$.

The limits are $\epsilon_{Y, H} \to w_0 n_1/y_1$, which is labor's share in the first shift, and $\epsilon_{\bar w, w_0} \to 1$.

For part 4:

```{code-cell} ipython3
for σ in (0.3, 0.7):
    f_prime_0 = choke_wage(σ)
    w_close = f_prime_0 / 1.5
    n_1 = employment(w_close, σ)
    productivity = output(n_1, σ) / n_1
    print(f"σ = {σ}: f'(0) n_1 / y_1 = {f_prime_0 / productivity:.3f}, "
          f"first-shift labor share = {w_close / productivity:.3f}")
    for gap in (1e-1, 1e-3, 1e-6, 1e-9):
        a, b, *_ = daily_elasticities(w_close * (1 - gap), σ, φ_2, m_2)
        print(f"   w_0 below closing by {gap:.0e}: "
              f"ε(Y,H) = {a:.3f},  ε(w_bar) = {b:.3g}")
```

```{solution-end}
```

```{exercise}
:label: co_ex_premium

This exercise derives a continuous premium schedule from the preferences in {ref}`co_hansen_sargent`.

Let a person who works until instant $x$ of the day have leisure $1 - x$ and utility $\log c + A \log(1 - x)$, and suppose that everyone who works at instant $s$ has also worked at all earlier instants.

Let $n(s)$ be the fraction of people at work at $s$, with $n$ nonincreasing and $n(s) \to 0$ fast enough as $s \to 1$.

1. Show that expected utility is $\log c - A \int_0^1 \frac{n(s)}{1 - s} \, ds$.
2. Show that a household that takes $w(s)$ as given chooses an $n(s)$ that is strictly decreasing, with values between zero and one, only if $w(s) = A c/(1 - s)$ at every instant, so that $\phi(s) = 1/(1 - s)$.
3. Average this schedule over a first shift of length $h_1$ and a second shift of length $h_2$, and show that the ratio of the averages is {eq}`co_hs_premium`.
4. Evaluate {eq}`co_hs_premium` for $h_1 \in \{0.40, 0.46, 0.50\}$ and $h_2 \in \{0.05, 0.13, 0.20\}$. Find the limit as $h_2 \to 0$ and explain why it exceeds one.
```

```{solution-start} co_ex_premium
:class: dropdown
```

Here is one solution.

For part 1, the fraction of people who stop work between $s$ and $s + ds$ is $-dn(s)$, and their disutility of work is $-A \log(1 - s)$.

Integrating by parts, with boundary terms that vanish because $\log 1 = 0$ and $n(s) \log(1 - s) \to 0$ as $s \to 1$,

$$
\int_0^1 \bigl[ -A \log(1 - s) \bigr] \bigl( -dn(s) \bigr)
= A \int_0^1 \frac{n(s)}{1 - s} \, ds .
$$

For part 2, a person who works until $x$, rather than not at all, adds

$$
W(x) = \int_0^x \left[ \frac{w(s)}{c} - \frac{A}{1 - s} \right] ds
$$

to expected utility.

If $n$ is strictly decreasing, some people stop work near every $x$, so the household must be indifferent among all stopping times.

Then $W(x) = 0$ for every $x$, and differentiating gives $w(s) = A c/(1 - s)$.

Setting $w_0 = A c$ gives $\phi(s) = 1/(1 - s)$.

For part 3, $\int_0^{h_1} \frac{ds}{1 - s} = -\log(1 - h_1)$ and $\int_{h_1}^{h_1 + h_2} \frac{ds}{1 - s} = \log(1 - h_1) - \log(1 - h_1 - h_2)$.

Dividing each by the length of its shift and taking the ratio gives {eq}`co_hs_premium`.

With two indivisible shifts, $n$ is constant within each shift, and only the average wage over each shift is determined.

For part 4:

```{code-cell} ipython3
print("  h_1    h_2=0.05   h_2=0.13   h_2=0.20   h_2 → 0")
for h_1 in (0.40, 0.46, 0.50):
    row = [overtime_premium(h_1, h_2) for h_2 in (0.05, 0.13, 0.20)]
    limit = h_1 / ((1 - h_1) * -np.log(1 - h_1))
    print(f"  {h_1:.2f}" + "".join(f"{x:>11.2f}" for x in row)
          + f"{limit:>10.2f}")
```

As $h_2 \to 0$, the second-shift average tends to $\phi(h_1) = 1/(1 - h_1)$, and the ratio tends to

$$
\frac{h_1}{-(1 - h_1) \log(1 - h_1)} .
$$

This limit exceeds one because $\phi$ is increasing, so its value at the end of the first shift exceeds its average over that shift.

```{solution-end}
```
