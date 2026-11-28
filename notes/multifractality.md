# Is equity volatility multifractal, or just moody?

*Write-up of the first investigation in this repo — an exploration run
interactively with the Vibe agent (Mistral AI). Exploratory in intent, strict
in method: everything regenerates from `../src/`, with matched-bootstrap
nulls, controls and power checks.*

## The question

Two scaling facts about equity volatility sit uneasily next to each other:

- **Roughness**: log realized variance has an increment scaling exponent
  H ≈ 0.1, far below Brownian 1/2 ([Gatheral, Jaisson & Rosenbaum 2018](https://doi.org/10.1080/14697688.2017.1393551)).
- **Multifractality**: cascade models predict a genuinely concave spectrum
  ζ(q), of which roughness would just be the small-q slope.

The catch: a concave ζ(q) is not identifiable evidence of a cascade. It is
known since [Calvet & Fisher 2004](https://doi.org/10.1093/jjfinec/nbh003)
that a simple *mixture of regimes* — Markov-switching components with
heterogeneous persistence — reproduces multifractal signatures without any
scale-free mechanism. On a single long window, cascade and mixture look alike.

The idea tested here: **split the sample and ask whether the curvature is a
stable property.** A stationary cascade's concavity is structural and must
appear in any sufficiently long subwindow. A regime-mixture artefact depends
on the window's composition and may switch on and off.

## Method

- **Data**: Oxford-Man realized library, 5-min realized variance (rv5),
  27 equity indices, 4096 trading days each ending Feb 2022.
- **Scaling measurement**: Haar wavelet leaders (octaves 1–7), structure
  functions Z(q,j), quadratic fit ζ(q) = aq + bq² on q ∈ {0.5, 1, 1.5, 2, 3, 4}.
  b < 0 is the multifractal curvature.
- **Null**: matched fBm bootstrap — 100 fractional Brownian paths per window at
  the window's own estimated H, through the identical pipeline. This matters:
  on a genuine fBm of length 4096, the estimator produces spurious curvature
  of about −0.006 on average (5th–95th pct [−0.009, −0.001]). Comparing b̂ to
  zero would manufacture multifractality.
- **Controls and power**: fractional OU nulls (mean-reverting, half-lives 1
  and 5 years) show the same small-sample bias as fBm — mean reversion does
  not absorb the statistic. Synthetic cascades calibrated to realistic
  parameters are detected at b ≈ −0.057, well beyond the null band: the test
  has power.
- **Diagnostic**: each index tested full-sample and on both halves
  separately (2048 days each). *stable* = curvature (p < 0.05) in both halves;
  *intermittent* = one half only; *none* = no rejection.

## Results

**Full sample — replication of the stylised fact.** 24/27 indices reject
monofractality at 5% (all p ≤ 0.01 except KSE, p = 0.020); increment-based H
ranges 0.096 (AORD, MXX) to 0.155 (SPX), median 0.133.

![SPX full-sample scaling](../figures/fig4_real_spx.svg)

**Split sample — the verdict.** 19 indices stable, 8 intermittent:

| Index | b half 1 | p half 1 | b half 2 | p half 2 | Pattern |
|---|---|---|---|---|---|
| .SPX | −0.0153 | 0.000 | −0.0073 | 0.450 | on → off |
| .RUT | −0.0166 | 0.000 | −0.0043 | 0.840 | on → off |
| .GDAXI | −0.0179 | 0.000 | −0.0085 | 0.260 | on → off |
| .FCHI | −0.0171 | 0.000 | −0.0088 | 0.190 | on → off |
| .GSPTSE | −0.0116 | 0.020 | −0.0086 | 0.270 | on → off |
| .AORD | −0.0112 | 0.010 | −0.0049 | 0.680 | on → off |
| .DJI | −0.0134 | 0.000 | −0.0104 | 0.110 | borderline |
| .SSMI | −0.0084 | 0.200 | −0.0197 | 0.000 | off → on (reverse) |

(Full table for all 27 indices: `../results/table1_27indices.csv`.)

![27-index split-sample scatter](../figures/fig13_split_meta.svg)

**The COVID falsification.** The S&P 500's second half (Aug 2013 – Feb 2022)
contains the March 2020 crash — the largest realized-variance shock of the
whole sample. Yet it is the *least* curved window available: b = −0.0073,
p = 0.45. The curved first half contains the 2008 global financial crisis
and the 2011 euro crisis: multi-year layers of structurally different
volatility. **Amplitude does not create apparent multifractality; persistence
and stacking of regimes do.**

**Pooled statistics mask the effect.** AORD's full-sample test finds nothing
(p = 0.58) because its curvature is confined to one half; SPX is the mirror
case — full-sample p = 0.21, while the first half alone rejects at p ≤ 10⁻³.
Full-sample scaling statistics average over the very heterogeneity that
identifies the mechanism.

**The intermittent group is a mature-market cluster**: US (SPX, DJI, RUT),
core Europe (GDAXI, FCHI), Canada (GSPTSE), Australia (AORD), plus the reverse
case Switzerland (SSMI). The stable group is dominated by Asia-Pacific and
emerging markets. Why mature markets' regime composition changed after 2013
(electronification, systematic volatility supply, ETF intermediation) is
flagged as a hypothesis only — it was not tested here.

**What this rules out, and what it does not.** For the 8 intermittent indices,
a stationary cascade operating alone is incompatible with the data: whatever
bends ζ(q) in 2005–2013 turns off afterwards. The leading candidate is exactly
Calvet–Fisher regime mixing. But the 19 stable indices are compatible with
both a genuine cascade and a mixture active in both halves; stability is
consistency with the cascade, never proof. Two power caveats: at N = 2048 the
test bounds curvature at |b| ≲ 0.01 (the SPX second half shows *at most half*
its first-half curvature, not zero), and a cascade with time-varying intensity
remains logically consistent with the data — what is excluded is intensity
*constancy*. This complements the estimation-theoretic critique of
[Cont & Das 2024](https://doi.org/10.1007/s13571-024-00322-2): scaling
statistics on pooled long windows conflate mechanisms.

## Mechanisms measured along the way

Four side investigations from the same exploration, each with its script and
figure:

- **Leverage asymmetry** (`leverage.py`): SPX corr(vol, same-day return) is
  −0.22, but the response to past returns is ~9× stronger after down moves
  (b− ≈ −20.9 vs b+ ≈ −2.4).

  ![leverage effect](../figures/fig8_leverage.svg)

- **Memory asymmetry** (`memory.py`): price has long memory (variogram slope
  0.91, 2-year autocorrelation 0.84); volatility does not (slope 0.31,
  autocorrelation 0.05). Price integrates, volatility forgets — the frame the
  Cramer test slots into (see the companion note).

  ![price vs volatility memory](../figures/fig10_memory.svg)

- **VIX vs realized vol** (`vix_test.py`): the VIX is far less rough than
  realized volatility (H ≈ 0.39 vs 0.16) and much slower to decay (half-life
  ~40 days vs ~9 days), and rises the day after a shock (mean +1.36 in log) —
  consistent with a slow-moving risk-premium overlay on fast rough vol.

  ![VIX vs realized vol](../figures/fig11_vix.svg)

- **Post-shock short-vol backtest** (`backtest_shock.py`): shorting vol after
  large shocks earns +1.34 VIX points per event (62% hit rate), but the 95% CI
  [−0.74, +3.32] contains zero, and a stop-loss destroys the edge (+0.64).
  Not tradable on this evidence.

  ![post-shock backtest](../figures/fig12_backtest.svg)

## References

- Gatheral, Jaisson & Rosenbaum (2018), *Volatility is rough*, [Quantitative Finance](https://doi.org/10.1080/14697688.2017.1393551)
- Calvet & Fisher (2004), [J. Financial Econometrics](https://doi.org/10.1093/jjfinec/nbh003)
- Cont & Das (2024), *Rough volatility: fact or artefact?*, [Sankhya B](https://doi.org/10.1007/s13571-024-00322-2)
- Bacry & Muzy (2003), [Comm. Math. Physics](https://doi.org/10.1007/s00220-003-0827-3)
- Jaffard, Lashermes & Abry (2006), *Wavelet leaders in multifractal analysis*, Birkhäuser (method)
- Heber, Lunde & Shephard (2009), OMI realized library (data)
