"""Šta se desi kada je poruka skrivena u slici 512x512, pa se slika pripremi za model (smanjivanje ili isječak)?
Pokretanje: python razvoj/test_velicine.py <folder dataset> [broj slika]"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import steganaliza as s

if __name__ == "__main__":
    dataset, n = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 200
    pod = pd.read_csv(dataset / "BOSSbase_256_preprocesiran" / "podjela.csv")
    pod = pod[pod.skup == "test"].sample(n, random_state=42)
    with ThreadPoolExecutor(16) as ex:
        B = list(ex.map(lambda f: (dataset / "BOSSbase_1.01" / f).read_bytes(), pod.fajl))
    import cv2
    C = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED) for b in B]
    kal = s.ucitaj_kalibraciju()
    for post in ("WOW 0.4", "S-UNIWARD 0.4"):
        S = Parallel(n_jobs=8)(delayed(s.ugradi)(c, post, int(i)) for c, i in zip(C, pod.id))
        for nacin in ("smanji", "isjecak"):
            p = s.Predikcija([s.pripremi(s.u_png(x), "x", nacin).slika for x in C + S])
            y = np.r_[np.zeros(n), np.ones(n)]
            for ime, v in (("auto", s.vjerovatnoca_auto(p, kal)), ("Yedroudj-Net", s.vjerovatnoca_modela(p, ("Yedroudj-Net", post), kal)),
                           ("SRM + SVM", s.vjerovatnoca_modela(p, ("SRM + SVM", post), kal))):
                m = s.metrike(y, v)
                print(f"{post:14s} {nacin:8s} {ime:13s} tačnost {m['tačnost']*100:5.1f}  odziv {m['odziv']*100:5.1f}  "
                      f"specifičnost {m['specifičnost']*100:5.1f}  AUC {m['ROC-AUC']:.3f}")
