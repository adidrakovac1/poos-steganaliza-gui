"""Nasumičnih 40 slika iz testnog skupa (20 cover, 20 stego, po 5 za svaku postavku) -> primjeri/.
Slike se biraju samo po seedu, bez gledanja rezultata modela.
Pokretanje: python razvoj/napravi_primjere.py <folder dataset> <folder sa međurezultatima>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

dataset, med = Path(sys.argv[1]), Path(sys.argv[2])
cilj = Path(__file__).resolve().parents[1] / "primjeri"
pod = pd.read_csv(dataset / "BOSSbase_256_preprocesiran" / "podjela.csv")
pod = pod[pod.skup.isin(["val", "test"])].reset_index(drop=True)
rng = np.random.default_rng(42)
idx = rng.choice(np.flatnonzero(pod.skup == "test"), 40, replace=False)
vrste = rng.permutation(["cover"] * 20 + [p for p in ["WOW 0.4", "S-UNIWARD 0.4", "WOW 0.2", "S-UNIWARD 0.2"] for _ in range(5)])
slike = {v: np.load(med / f"slike_{v.replace(' ', '_')}.npy", mmap_mode="r") for v in set(vrste)}
red = []
for n, (i, v) in enumerate(zip(idx, vrste), 1):
    f = f"slika_{n:02d}.pgm"
    Image.fromarray(np.asarray(slike[v][i])).save(cilj / f)
    red.append({"fajl": f, "klasa": "cover" if v == "cover" else "stego", "postavka": "" if v == "cover" else v,
                "BOSSbase": pod.fajl[i]})
pd.DataFrame(red).to_csv(cilj / "odgovori.csv", index=False)
print(pd.DataFrame(red).klasa.value_counts().to_dict())
