"""2. korak: izbor modela za nepoznat algoritam, kalibracija vjerovatnoća i granice teksture -> podaci/kalibracija.json.

Izbor i kalibracija koriste SAMO validacijski skup. Testni skup služi da se izabrana kombinacija na kraju izmjeri.
Pokretanje: python razvoj/kalibracija.py <folder dataset> <folder sa međurezultatima>"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", message="Unknown solver options")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import steganaliza as s

dataset, med = Path(sys.argv[1]), Path(sys.argv[2])
pod = pd.read_csv(dataset / "BOSSbase_256_preprocesiran" / "podjela.csv")
pod = pod[pod.skup.isin(["val", "test"])].reset_index(drop=True)
V, TE = (np.flatnonzero(pod.skup == x) for x in ("val", "test"))
I = {v: np.load(med / f"izlaz_{v.replace(' ', '_')}.npz") for v in ["cover"] + s.POSTAVKE}
I = {v: {k: z[k] for k in z.files} for v, z in I.items()}
KLJ = [" | ".join(k) for k in s.FAJLOVI]
tacnost = lambda c, g: ((c < 0).mean() + (g >= 0).mean()) / 2

# 0) kontrola: test tačnosti moraju biti iste kao u LV8
lv8 = pd.read_csv(s.PODACI_DIR / "LV8_test_metrike.csv")
naj = 0
for r in lv8.itertuples():
    k = f"{r.model} | {r.postavka}"
    if k in KLJ:
        naj = max(naj, abs(tacnost(I["cover"][k][TE], I[r.postavka][k][TE]) - r.tačnost) * 100)
print(f"Najveće odstupanje od LV8 na testu: {naj:.3f} p.p.")

# 1) nagib po modelu (prag odluke ostaje isti kao u izvještaju)
modeli = {}
for k in KLJ:
    p = k.split(" | ")[1]
    z = np.r_[I["cover"][k][V], I[p][k][V]]
    y = np.r_[np.zeros(len(V)), np.ones(len(V))]
    gub = lambda la: np.mean(np.logaddexp(0, -(2 * y - 1) * np.exp(la) * z))
    modeli[k] = {"nagib": float(np.exp(minimize_scalar(gub, bounds=(-6, 4), method="bounded").x))}

# 2) kandidati za nepoznat algoritam: svaka postavka ima istu težinu, cover klasa 50 %
def skup(kljucevi, idx):
    X = np.concatenate([np.stack([I[v][k][idx] for k in kljucevi], 1) for v in ["cover"] + s.POSTAVKE])
    y = np.r_[np.zeros(len(idx)), np.ones(4 * len(idx))]
    w = np.r_[np.full(len(idx), 4.0), np.ones(4 * len(idx))]
    return X, y, w

def uci(kljucevi, idx):
    X, y, w = skup(kljucevi, idx)
    sd = X.std(0)
    m = LogisticRegression(C=1.0, max_iter=2000).fit(X / sd, y, sample_weight=w)
    return m.coef_[0] / sd, float(m.intercept_[0])

def ocijeni(t, b, kljucevi, idx):
    f = lambda v: b + sum(a * I[v][k][idx] for a, k in zip(t, kljucevi))
    c = f("cover")
    return {p: tacnost(c, f(p)) for p in s.POSTAVKE}

def unakrsno(kljucevi, n=5):
    dij = np.array_split(np.random.default_rng(42).permutation(V), n)
    rez = []
    for i in range(n):
        tr = np.concatenate([d for j, d in enumerate(dij) if j != i])
        rez.append(ocijeni(*uci(kljucevi, tr), kljucevi, dij[i]))
    return pd.DataFrame(rez).mean()          # po postavkama

S4, SS4, S2, SS2 = (f"SRM + SVM | {p}" for p in s.POSTAVKE)
Y4, YS4, Y2, YS2 = (f"Yedroudj-Net | {p}" for p in s.POSTAVKE)
kand = {k: [k] for k in KLJ}
kand |= {"Yedroudj WOW 0.4 + WOW 0.2": [Y4, Y2],
         "Yedroudj WOW 0.2 + SVM S-UNIWARD 0.2": [Y2, SS2],
         "Yedroudj WOW 0.4 + 0.2 + SVM S-UNIWARD 0.4 + 0.2": [Y4, Y2, SS4, SS2],
         "sve mreže + svi SVM": [Y4, YS4, Y2, YS2, S4, SS4, S2, SS2],
         "svih 12 modela": KLJ}
cv = {n: unakrsno(k) for n, k in kand.items()}
tab = pd.Series({n: v.mean() for n, v in cv.items()}).sort_values(ascending=False)
print("\nUnakrsna validacija (prosjek 4 postavke, %):\n", (tab * 100).round(2).to_string())
# najjednostavnija kombinacija koja je unutar 0,5 p.p. od najbolje (isti prag kao u poglavlju 5.7)
dobri = [n for n in tab.index if tab[n] >= tab.iloc[0] - 0.005]
izbor = min(dobri, key=lambda n: (len(kand[n]), -tab[n]))
t, b = uci(kand[izbor], V)
test = ocijeni(t, b, kand[izbor], TE)
f = lambda v, idx: b + sum(a * I[v][k][idx] for a, k in zip(t, kand[izbor]))
c = f("cover", TE)
print("\nIzabrano:", izbor, dict(zip(kand[izbor], t)), b)
print("Test:", {k: round(v * 100, 2) for k, v in test.items()}, "prosjek", round(np.mean(list(test.values())) * 100, 2))
print("Test specifičnost:", round((c < 0).mean() * 100, 2))
auto = {"naziv": izbor, "tezine": dict(zip(kand[izbor], map(float, t))), "pomak": b, "val_tacnost_cv": {k: float(v) for k, v in cv[izbor].items()},
        "test": {p: {"tačnost": float(test[p]), "odziv": float((f(p, TE) >= 0).mean()),
                     "ROC-AUC": float(roc_auc_score(np.r_[np.zeros(len(TE)), np.ones(len(TE))], np.r_[c, f(p, TE)]))}
                 for p in s.POSTAVKE}, "test_specifičnost": float((c < 0).mean())}

# pouzdanost kalibracije na testu
P = np.r_[np.repeat(s.sigmoid(c), 4), *[s.sigmoid(f(p, TE)) for p in s.POSTAVKE]]
y = np.r_[np.zeros(4 * len(TE)), np.ones(4 * len(TE))]
kor = np.digitize(P, np.linspace(0, 1, 11)[1:-1])
print("\nKalibracija auto (test): prosječna p / stvarni udio stego")
for i in range(10):
    if (kor == i).sum() > 50:
        print(f"  {P[kor == i].mean():.2f}  {y[kor == i].mean():.2f}  n={(kor == i).sum()}")

# 3) granice teksture: tercili energije KV reziduala na cover slikama 256x256
C = np.load(med / "slike_cover.npy")
e = np.array([np.abs(s.rezidual(x)).mean() for x in C])
g = [float(v) for v in np.quantile(e[V], [1 / 3, 2 / 3])]
gr = np.where(e <= g[0], "niska", np.where(e <= g[1], "srednja", "visoka"))
print("\nGranice teksture:", g, "slaganje sa podjela.csv:", round((gr == pod.tekstura).mean() * 100, 1), "%")
for t_ in ("niska", "srednja", "visoka"):
    i = TE[gr[TE] == t_]
    auto.setdefault("tekstura", {})[t_] = {p: float(tacnost(f("cover", i), f(p, i))) for p in s.POSTAVKE}
print("Val po postavkama:", cv[izbor].round(4).to_dict())
print("Auto po teksturi:", auto["tekstura"])
(s.PODACI_DIR / "kalibracija.json").write_text(
    json.dumps({"modeli": modeli, "auto": auto, "tekstura_granice": g,
                "kandidati_val": {n: float(v) for n, v in tab.items()}}, ensure_ascii=False, indent=1), encoding="utf-8")
