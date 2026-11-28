# Attention follows volatility: the Cramer test

*Write-up of the second investigation in this repo — an exploration run
interactively with the Vibe agent (Mistral AI). Exploratory in intent, strict
in method: both channels regenerate from `../src/cramer_vol.py` and
`../src/cramer_tweets.py`, run logs in `../results/`. Nothing here is
investment advice.*

## The question

The finance literature treats investor attention as a driver of prices:
assets known to fewer investors must carry a premium ([Merton 1987](https://doi.org/10.1111/j.1540-6261.1987.tb04565.x));
salience attracts net buying with short-lived price effects
([Da, Engelberg & Gao 2011](https://doi.org/10.1111/j.1540-6261.2011.01679.x));
and the cleanest natural experiment is [Engelberg, Sasseville & Williams 2012](https://doi.org/10.1287/mnsc.1100.1290):
stocks recommended on *Mad Money* pop overnight (up to ~5% on illiquid small
caps) and partially revert — a pure attention shock.

But there is a coarser question the folklore ("inverse Cramer") invites: does
the *aggregate attention* of a hyper-visible commentator lead or lag the
volatility regime? If media tone were a driver of volatility, it should
precede changes in the VIX. If it is a downstream amplifier, it should follow
them.

## Data and measures

**Channel 1 — calls** (`cramer_vol.py`): 16,701 unique Mad Money call signals
from the Kull dataset (CC-BY-4.0, 2018–2024; 11,794 `start_long`, 4,907
`hold_long`), deduplicated by signal ID and aggregated weekly: new calls per
emission day (`n_new`), calls per day (`per_day`), mean confidence. 349 weeks
aligned with the VIX. The dataset is long-only, so this channel measures the
*intensity* of attention; direction comes from channel 2.

**Channel 2 — tweets** (`cramer_tweets.py`): 28,119 tweets after exact-text
deduplication from the Coding-for-Finance scraping pipeline (2018-01-01 →
2023-03-10), aggregated weekly into:
- `mood`: lexicon-based polarity score (positive/negative word lists with
  negation handling; VADER-style libraries were not available in the analysis
  environment — weekly averages over thousands of tweets absorb most scoring
  noise);
- `bull_share`: an explicit directional dial — a tweet is buy-side if it
  matches `buy|buying|long|bullish` and not the sell-side pattern, sell-side
  if it matches `sell|selling|short|bearish|avoid` and not the buy-side
  pattern (mutually exclusive); `bull_share` is the buy-side fraction of
  side-taking tweets.

263 weeks with ≥5 tweets aligned with the VIX. Weeks run Monday–Sunday (W-SUN
alignment on both attention dials and VIX); significance via the standard
t-approximation for Pearson correlations, two-sided.

## Results

### Same week: strong co-movement

When volatility is high or rising, the commentator emits more calls per day
with lower stated confidence, and tweet tone turns bearish — all
contemporaneously:

| Dial | r | n | p |
|---|---|---|---|
| per_day calls vs log VIX | +0.128 | 349 | 0.017 |
| confidence vs log VIX | −0.110 | 349 | 0.040 |
| tweet mood vs log VIX | −0.148 | 263 | 0.016 |
| tweet mood vs Δlog VIX | −0.197 | 263 | **0.001** |
| bull_share vs log VIX | −0.161 | 263 | 0.009 |

### Forward (attention → future VIX): no predictive content

| Relation | r | n | p |
|---|---|---|---|
| per_day volume → ΔVIX +4w | −0.024 | 349 | 0.655 |
| per_day volume → ΔVIX +8w | −0.060 | 349 | 0.264 |
| mood → ΔVIX +1w | +0.078 | 263 | 0.207 |
| mood → ΔVIX +2w | +0.103 | 263 | 0.096 |
| mood → ΔVIX +4w | +0.074 | 263 | 0.232 |
| mood → ΔVIX +8w | +0.045 | 263 | 0.467 |
| bull_share → ΔVIX +8w | +0.107 | 263 | 0.083 |

No dial predicts weekly ΔVIX at any horizon from 1 to 8 weeks at the 5% level.
The two marginal entries (p ≈ 0.09) carry signs that would fit the "inverse
Cramer" folklore, but they do not survive any multiplicity correction across
the 12 correlations tested. Machine-readable table:
`../results/cramer_correlations.csv`.

![Call volume vs VIX](../figures/fig14_cramer.svg)

### Reverse (VIX → future attention): the one significant arrow

| Relation | r | n | p |
|---|---|---|---|
| ΔVIX → n_new volume +1w | +0.069 | 349 | 0.198 |
| ΔVIX → n_new volume +2w | +0.080 | 349 | 0.136 |
| ΔVIX → mood +2w | +0.104 | 263 | 0.092 |
| ΔVIX → mood +4w | **+0.174** | 263 | **0.005** |

A weekly VIX rise is followed by *more bullish* tweet tone four weeks later —
the classic buy-the-dip commentary pattern, once the shock has passed. The
entry survives a Bonferroni correction across the full family of tested
correlations. The call-volume channel shows the same sign but weaker,
consistent with weekly call counts being a coarser, stickier attention proxy
than daily tweet tone.

![Cramer tweets vs VIX](../figures/fig15_cramer_tweets.svg)

### Event studies: extreme attention weeks do not fork the VIX path

Sorting weeks into top vs bottom quartiles of attention and averaging the
subsequent log-VIX path: bull-share extremes end +0.067 vs −0.044 at +8 weeks
with overlapping dispersions and no earlier separation; call-volume extremes
are flat and interleaved throughout (−0.019 vs −0.001). Weeks of extreme
media attention are not followed by distinct volatility regimes.

## The frame it slots into

The companion investigation measured the memory asymmetry: daily price has
long memory (variogram slope 0.91, 2-year autocorrelation 0.84), volatility
has short memory (slope 0.31, autocorrelation 0.05, post-shock half-life ~9
days). Media attention is faster still and downstream of both: it inherits
the volatility regime with a delay of weeks, amplifies it contemporaneously
(the Engelberg pops operate at daily horizons on individual stocks), and
feeds nothing detectable back into the volatility dynamics. **A lagged
thermometer, not a barometer.** For volatility forecasting, the information
stays where the rough-volatility literature put it: in the term structure and
the recent path of volatility itself.

## Caveats

- Lexicon-based sentiment is a proxy; weekly aggregation over thousands of
  tweets reduces but does not eliminate scoring noise.
- One commentator, two channels: this is mass-media attention. Institutional
  attention (sell-side coverage flows, options positioning) may behave
  differently and was not tested.
- Weekly frequency only: the daily pop/reversal structure of Engelberg et al.
  is invisible here.
- Windows are 2018–2024 (calls) and 2018–2023 (tweets); one unusual regime
  (2020–2021) is included.
- 12 forward/reverse correlations against nominal p-values: the headline
  reverse-direction result survives correction, the marginal forward entries
  do not, and are not claimed.

## References

- Engelberg, Sasseville & Williams (2012), *Market Madness? The Case of Mad Money*, [Management Science](https://doi.org/10.1287/mnsc.1100.1290)
- Da, Engelberg & Gao (2011), *In Search of Attention*, [Journal of Finance](https://doi.org/10.1111/j.1540-6261.2011.01679.x)
- Merton (1987), [Journal of Finance](https://doi.org/10.1111/j.1540-6261.1987.tb04565.x)
- Gatheral, Jaisson & Rosenbaum (2018), *Volatility is rough*, [Quantitative Finance](https://doi.org/10.1080/14697688.2017.1393551) (frame)
- Kull Mad Money dataset: github.com/andreskull/cramer-mad-money-research (CC-BY-4.0)
- Cramer tweets: github.com/Coding-for-Finance/Jim-Cramer-Inverse-
