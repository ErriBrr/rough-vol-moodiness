# Shannon's casino: information, rebalancing, and the liquidity pull

*Third exploration in this repo, continuing
[`cramer-attention.md`](cramer-attention.md) — run interactively with the Vibe
agent (Mistral AI). Exploratory in intent, strict in method: every number
cited from this repo regenerates from `../src/`.*

## From attention to information

Attention theory (the previous note) describes *who looks at what*.
Shannon's communication theory ([1948](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x))
describes something more fundamental: a source, a noisy channel, and the
channel's *capacity* — the maximum rate at which information crosses it.
Reframed this way, every correlation measured in the Cramer test becomes a
channel measurement, and for approximately Gaussian pairs the mutual
information follows directly from the correlation: I = −½·log₂(1−r²).

Applying that to the measured dials:

| Channel (weekly) | r | Information |
|---|---|---|
| tweet mood → ΔVIX next 2 weeks (forward) | +0.103 | 7.7 millibits/week — *not significant* |
| ΔVIX → tweet mood 4 weeks (reverse) | +0.174 | 22.2 millibits/week |
| tweet mood ↔ ΔVIX same week | −0.197 | 28.6 millibits/week |

The reading is stark: the forward channel — media tone carrying information
about future volatility — has a capacity indistinguishable from zero
(8 millibits/week is a whisper, and the correlation behind it does not survive
a multiplicity correction). The channels that do carry something are the
contemporaneous co-movement and the *reverse* direction, from the market to
the media. Shannon's own framework would say: the media is not a signal source
about future vol; it is a downstream receiver retransmitting what the market
already emitted.

The market's *own* channels are not much wider, by our measurements: realized
volatility is rough (H ≈ 0.16) with a post-shock half-life of ~9 days, so the
information in the past of the fine-scale vol process decays in days; the VIX,
slower and smoother (H ≈ 0.39, half-life ~40 days), behaves like a heavily
compressed, lagged re-encoding of that source ([vix_test.py](../src/vix_test.py)).

## Kelly: what a channel is worth

[Kelly 1956](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x), written at
Bell Labs in the Shannon circle, made the bridge explicit: the asymptotic
growth rate of a gambler's capital is bounded by the information rate of the
channel feeding the bets. A gambler with no informational edge has zero
capacity, and the Kelly prescription is unambiguous: *the optimal bet is
zero*. Betting on a channel whose capacity is not distinguishable from zero
is, in this exact sense, paying to listen to noise. Our measured
attention-to-volatility channel is such a channel.

## Shannon's demon: the 1.06

But Shannon also knew the casino pays for something other than information.
His famous lecture example (retold in Poundstone's *Fortune's Formula*):
a stock that each period either doubles or halves with equal probability.

- **Buy and hold**: geometric mean wealth growth √(2 × 0.5) = **1.0000** —
  despite wild swings, expected log-growth is exactly zero. Pure noise, zero
  drift, zero return.
- **Rebalance 50/50 between the stock and cash every period**:
  an up-flip multiplies wealth by 1.5, a down-flip by 0.75, and the geometric
  mean is √(1.5 × 0.75) = **1.0607** — about +6.07% per flip, with *no
  information, no edge, and no drift*. The variance itself is the meal.

This is "Shannon's demon" (or ratchet): value extracted purely from
mean-zero volatility by systematic rebalancing — volatility harvesting. Two
facts make the example more than a curiosity. First, for comparison, Kelly's
own flagship example — a biased coin with p = 0.6, bet at the optimal Kelly
fraction f* = 0.2 — compounds at only ×1.0203 per toss: *structure (the
demon) outperforms a 60/40 informational edge (Kelly)*. Second, Shannon
reportedly ran his personal portfolio at ~28%/year over decades
(Poundstone 2005), and with Ed Thorp built the first wearable computer (1961)
to time the roulette ball: even Shannon, when he entered an actual casino,
went looking for a physical edge rather than trusting the demon alone.

## The demon meets the data

The structure our pipeline measured is, on paper, exactly what the demon
feeds on: volatility is mean-reverting after shocks (half-life ~9 days, the
VIX rises the day after a shock and decays after), which is the regime where
rebalancing-type harvesting has a theoretical basis. But the naive version
tested here — shorting volatility after large shocks
([backtest_shock.py](../src/backtest_shock.py)) — earned +1.34 VIX points per
event with a 62% hit rate *and a 95% confidence interval [−0.74, +3.32] that
contains zero*; adding a stop-loss destroyed the edge (+0.64), and in 2008
the same trade cost −12.9 points. The casino charges for the harvest:
spreads, tails, and the optionality others sell you. The 1.06 lives in a
frictionless lecture; our data says the friction is real and the edge is,
on this evidence, unproven.

![post-shock backtest](../figures/fig12_backtest.svg)

## Conclusion: a casino where liquidity is the one observable driver

Put together, the three explorations of this repo measured the mechanics of
the market casino with some precision — and each one removed a piece of the
illusion of control:

- the fine-scale volatility process is rough and short-memoried (H ≈ 0.16,
  half-life ~9 days): the near future of vol is mostly noise;
- the multifractal curvature of its scaling spectrum is unstable in mature
  markets, tracking the stacking of regimes rather than any scale-free
  cascade (see [`multifractality.md`](multifractality.md));
- media attention carries no forward information about it (channel capacity
  ≈ 0), and merely follows the volatility regime;
- even Shannon's structural free lunch (the 1.06) does not survive contact
  with transaction costs and tails in our backtest.

What *is* robust across every test: the liquidity pull. Agents occasionally
want — or are forced — to convert positions into cash, and that pull is the
one exogenous shock that leaves footprints everywhere in the data: volatility
responds ~9× more to past down moves than to up moves (b− ≈ −20.9 vs
b+ ≈ −2.4, the leverage asymmetry — the signature of forced selling), the VIX
rises the day after shocks, and the media's attention floods in behind, weeks
late. The picture is not a market whose future can be read from its
commentary or its own past, but a casino where the only predictable actors
are the ones occasionally needing to cash out — and the only demonstrably
paid positions are those that stand on the other side of that need, at a
price, with the humility that our own backtest of that idea remained
statistically inconclusive.

Shannon would not have been surprised. His demon never claimed to know the
future; it extracts rent from noise. In markets as in Shannon's casino, the
house edge belongs to structure, and the rest is noise.

## References

- Shannon (1948), *A Mathematical Theory of Communication*, [Bell System Technical Journal 27](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x) ([part 2](https://doi.org/10.1002/j.1538-7305.1948.tb00917.x))
- Kelly (1956), *A New Interpretation of Information Rate*, [Bell System Technical Journal 35](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x)
- Poundstone (2005), *Fortune's Formula: The Untold Story of the Scientific Betting System That Beat the Casinos and Wall Street*, Hill & Wang (Shannon's lecture example, the wearable roulette computer, and Shannon's reported track record)
- Gatheral, Jaisson & Rosenbaum (2018), *Volatility is rough*, [Quantitative Finance](https://doi.org/10.1080/14697688.2017.1393551) (frame)
- Companion notes: [`multifractality.md`](multifractality.md), [`cramer-attention.md`](cramer-attention.md)
