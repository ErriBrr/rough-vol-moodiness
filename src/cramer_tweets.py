import os
import re, bz2, pickle
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
D = str(Path(__file__).resolve().parents[1])  # repo root

# ---------- tweets
TWEETS = os.environ.get("CRAMER_TWEETS", os.path.join(D, "data/external/tweets_cramer.pbz2"))
with bz2.open(TWEETS, "rb") as f:
    T = pickle.load(f)
tw = pd.DataFrame([(e[0], e[2]) for e in T], columns=["dt", "txt"])
tw = tw.drop_duplicates("txt")
tw["d"] = pd.to_datetime(tw.dt).dt.tz_localize(None)
tw = tw[(tw.d >= "2018-01-01") & (tw.d <= "2023-03-11")].set_index("d")
print("tweets:", len(tw), tw.index.min().date(), "->", tw.index.max().date())

# ---------- mini-VADER (polarite lexicale, gestion des negations)
POS = dict(zip("""great good best love win strong bull bullish buy buying long rally gain gains jump soar roaring
boom excellent fantastic amazing incredible opportunity opportunities cheap undervalued bargain""".split(), [1]*26))
NEG = dict(zip("""bad worst hate lose loss weak bear bearish sell selling short crash fall drop decline declined
terrible awful horrible disaster danger dangerous avoid worthless overvalued expensive fraud bankrupt""".split(), [-1]*26))
NEGATORS = {"not", "no", "never", "dont", "don't", "cant", "can't", "isn't", "isnt", "wasn't", "wasnt", "won't", "wont"}

def polarity(txt):
    toks = re.findall(r"[a-z']+", txt.lower())
    s, n = 0.0, 0
    for i, w in enumerate(toks):
        v = POS.get(w, 0) or NEG.get(w, 0)
        if v:
            if i > 0 and toks[i-1] in NEGATORS:
                v = -v
            s += v; n += 1
    return s / n if n else 0.0

tw["pol"] = tw.txt.map(polarity)

# ---------- dial directionnel explicite buy/sell
BUY = re.compile(r"\b(buy|buying|long|bullish)\b", re.I)
SELL = re.compile(r"\b(sell|selling|short|bearish|avoid)\b", re.I)
tw["buy"] = tw.txt.str.contains(BUY) & ~tw.txt.str.contains(SELL)
tw["sell"] = tw.txt.str.contains(SELL) & ~tw.txt.str.contains(BUY)

tw["wk"] = tw.index.to_period("W-SUN").start_time
g = tw.groupby("wk")
dial = pd.DataFrame({
    "mood": g.pol.mean(),
    "n": g.size(),
    "nbuy": g.buy.sum(),
    "nsell": g.sell.sum(),
})
dial["bull_share"] = dial.nbuy / (dial.nbuy + dial.nsell)
dial = dial[dial.n >= 5]
print("semaines (>=5 tweets):", len(dial))
print("mood moyen:", round(dial.mood.mean(), 4), "| bull_share moyen:", round(dial.bull_share.mean(), 3))

# ---------- VIX hebdo (meme convention que cramer_vol.py)
vix = []
for t in "abcdef":
    vix += re.findall(r"(\d{4}-\d{2}-\d{2}),(\d{1,3}\.\d{1,2})", open(f"{D}/data/vix_{t}.csv").read())
vix = pd.DataFrame(vix, columns=["d", "VIX"]).drop_duplicates("d")
vix["d"] = pd.to_datetime(vix.d); vix["VIX"] = vix.VIX.astype(float)
vix = vix.sort_values("d").set_index("d")["VIX"]
vw = vix.groupby(vix.index.to_period("W-SUN")).mean()
vw.index = vw.index.start_time

m = dial.join(vw.rename("vix")).dropna()
m["logvix"] = np.log(m.vix)
for h in [1, 2, 4, 8]:
    m[f"fwd{h}"] = np.log(m.vix.shift(-h)) - m.logvix
m["dlogvix0"] = m.logvix.diff()
print("semaines avec VIX:", len(m))

def corr(a, b):
    x, y = m[a].dropna(), m[b].dropna()
    xx, yy = x.align(y, join="inner")
    xx = xx - xx.mean(); yy = yy - yy.mean()
    return float((xx * yy).mean() / (xx.std() * yy.std()))

print("\ncorrelations (n = %d semaines):" % len(m))
for dial_col in ["mood", "bull_share"]:
    row = f"  {dial_col:10s}: VIX niveau {corr(dial_col, 'logvix'):+.3f} | dVIX sem {corr(dial_col, 'dlogvix0'):+.3f}"
    for h in [1, 2, 4, 8]:
        row += f" | +{h}s {corr(dial_col, f'fwd{h}'):+.3f}"
    print(row)
print("\nreverse (VIX predit le mood ?):")
for h in [1, 2, 4]:
    print(f"  dlogVIX sem -> mood +{h}s : {corr('dlogvix0', 'mood') if h == 0 else np.nan:+.3f}" if h == 0 else
          f"  dVIX -> mood +{h}s : {float((m['mood'].shift(-h) - m['mood']).corr(m['dlogvix0'])):+.3f}")

# event study : semaines de bul_share eleve vs bas (quartiles)
q_hi, q_lo = m.bull_share.quantile([0.75, 0.25])
H = 8
def path(mask):
    out = []
    for i in np.where(mask)[0]:
        base = m.logvix.iloc[i]
        p = [np.log(m.vix.iloc[i + h]) - base if i + h < len(m) else np.nan for h in range(H + 1)]
        out.append(p)
    return np.nanmean(out, axis=0)

p_hi = path(m.bull_share >= q_hi); p_lo = path(m.bull_share <= q_lo)
print("\nevent study bull_share (log VIX relatif S0) :")
for h in [1, 2, 4, 8]:
    print(f"  +{h}s : eleve {p_hi[h]:+.3f} | bas {p_lo[h]:+.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
fig.suptitle("Tweets de Cramer 2018-2023 : le ton (mood, bull share) predit-il le VIX ?", y=0.99)
ax = axes[0]
ax.plot(m.index, m.mood.rolling(8).mean(), color="#c0392b", lw=1.2, label="mood des tweets (MA 8 sem)")
ax2 = ax.twinx()
ax2.plot(m.index, m.vix, color="#2980b9", lw=1.1, alpha=0.85, label="VIX hebdo")
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("polarite moyenne", color="#c0392b"); ax2.set_ylabel("VIX", color="#2980b9")
ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
ax = axes[1]
ax.plot(m.index, m.bull_share.rolling(8).mean(), color="#27ae60", lw=1.2, label="bull share (MA 8 sem)")
ax2 = ax.twinx()
ax2.plot(m.index, m.vix, color="#2980b9", lw=1.1, alpha=0.85, label="VIX hebdo")
ax.set_ylabel("part de tweets acheteurs", color="#27ae60"); ax2.set_ylabel("VIX", color="#2980b9")
ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(f"{D}/figures/fig15_cramer_tweets.svg", dpi=110)
print("\nfig15_cramer_tweets.svg saved")
