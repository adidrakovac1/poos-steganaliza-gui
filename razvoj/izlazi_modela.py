"""1. korak: izlazi svih modela na validacijskim i testnim slikama jedne vrste (cover ili stego postavka).
Stego slike čita iz zip arhiva, a uz --generisi pravi ih iz cover slika kao u LV6 (conseal, seed = ID slike).
Pokretanje: python razvoj/izlazi_modela.py <folder dataset> <folder za međurezultate> <cover | "WOW 0.4" | ...>"""
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import steganaliza as s

dataset, izlaz, vrsta = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
izlaz.mkdir(parents=True, exist_ok=True)
pod = pd.read_csv(dataset / "BOSSbase_256_preprocesiran" / "podjela.csv")
pod = pod[pod.skup.isin(["val", "test"])]
dekod = lambda b: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
if vrsta == "cover":
    with ThreadPoolExecutor(16) as ex:
        slike = list(ex.map(lambda r: dekod((dataset / "BOSSbase_256_preprocesiran" / r.skup / r.fajl).read_bytes()), pod.itertuples()))
elif "--generisi" in sys.argv:
    from joblib import Parallel, delayed
    cover = np.load(izlaz / "slike_cover.npy")
    slike = Parallel(n_jobs=8)(delayed(s.ugradi)(c, vrsta, int(i)) for c, i in zip(cover, pod.id))
else:
    with zipfile.ZipFile(dataset / f"BOSSbase_256_{vrsta.replace(' ', '_')}.zip") as z:
        clan = {os.path.basename(n): n for n in z.namelist() if n.endswith(".pgm")}
        slike = [dekod(z.read(clan[f])) for f in pod.fajl]
ime = vrsta.replace(" ", "_")
np.save(izlaz / f"slike_{ime}.npy", np.stack(slike))
p = s.Predikcija(slike)
np.savez(izlaz / f"izlaz_{ime}.npz", **{" | ".join(k): p.izlaz(k) for k in s.FAJLOVI})
print(vrsta, len(slike), "slika")
