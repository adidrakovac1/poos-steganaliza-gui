"""Jezgro aplikacije: priprema slike, modeli iz LV7/LV8, predikcija i metrike.

Definicije SRM karakteristika, mreže Yedroudj-Net i metrika preuzete su iz
notebooka LV8_evaluacija_tim_advokati.ipynb, bez izmjena u računanju.
"""
import io
import json
import os
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

KORIJEN = Path(__file__).resolve().parent
MODELI_DIR = KORIJEN / "modeli"
PODACI_DIR = KORIJEN / "podaci"
DIM = 256
EKSTENZIJE = ("pgm", "png", "bmp", "tif", "tiff", "jpg", "jpeg", "webp")
POSTAVKE = ["WOW 0.4", "S-UNIWARD 0.4", "WOW 0.2", "S-UNIWARD 0.2"]
Image.MAX_IMAGE_PIXELS = 120_000_000


def naziv_postavke(p):
    """'WOW 0.4' -> 'WOW 0,4 bpp'"""
    return p.replace(".", ",") + " bpp"


# ------------------------------------------------------------------ priprema slike
@dataclass
class Priprema:
    ime: str
    slika: np.ndarray                 # 256 x 256, uint8: ulaz u modele
    original: Image.Image             # umanjen original, samo za prikaz
    koraci: list = field(default_factory=list)       # (korak, opis, da li je slika promijenjena)
    upozorenja: list = field(default_factory=list)
    izmijenjena: bool = False         # pikseli nisu isti kao u uploadanom fajlu


def _u_8_bita(im):
    """16-bitne i float slike svodi na 8 bita."""
    a = np.asarray(im)
    if a.dtype == np.uint8:
        return im, False
    a = a.astype(np.float64)
    if a.max() <= 255 and a.min() >= 0:
        return Image.fromarray(np.round(a).astype(np.uint8)), False
    if a.min() >= 0 and a.max() <= 65535:
        a = a / 257.0
    else:
        a = (a - a.min()) / max(a.max() - a.min(), 1e-9) * 255
    return Image.fromarray(np.clip(np.round(a), 0, 255).astype(np.uint8)), True


def pripremi(podaci, ime, nacin="smanji"):
    """Bajtovi slike -> Priprema. Isti postupak kao u LV5: grayscale, pa 256x256 (Pillow BICUBIC).

    nacin='smanji'  : najveći centralni kvadrat se skalira na 256x256
    nacin='isjecak' : uzima se centralni dio 256x256 bez interpolacije
    Slika koja je već 256x256 grayscale ostaje potpuno ista.
    """
    try:
        im = Image.open(io.BytesIO(podaci))
        im.load()
    except Exception as e:
        raise ValueError(f"{ime}: fajl nije čitljiva slika") from e
    fmt = im.format or ""
    k, u, promjena = [], [], False
    im = ImageOps.exif_transpose(im)
    prikaz = im

    if fmt in ("JPEG", "MPO") or (fmt == "WEBP"):
        u.append("Slika je u formatu sa kompresijom (JPEG/WebP). U LV8 je JPEG kompresija spustila tačnost svih "
                 "modela na oko 50 %, pa rezultat nije pouzdan.")

    # 1) grayscale
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        rgba = im.convert("RGBA")
        if np.asarray(rgba)[..., 3].min() < 255:
            podloga = Image.new("RGBA", im.size, "white")
            im = Image.alpha_composite(podloga, rgba).convert("RGB")
            promjena = True
        else:
            im = rgba.convert("RGB")
    if im.mode in ("I", "F") or im.mode.startswith("I;16"):
        im, skal = _u_8_bita(im)
        prikaz = im
        promjena |= skal
        k.append(("Grayscale", "već jednokanalna" + (", svedena na 8 bita" if skal else ""), skal))
    elif im.mode == "L":
        k.append(("Grayscale", "slika je već grayscale, bez izmjene", False))
    else:
        rgb = np.asarray(im.convert("RGB"))
        isti = bool((rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all())
        im = Image.fromarray(rgb[..., 0].copy()) if isti else im.convert("RGB").convert("L")
        promjena |= not isti
        k.append(("Grayscale", "sva tri kanala su ista, uzet je jedan (bez gubitka)" if isti
                  else "slika u boji pretvorena u grayscale (0,299 R + 0,587 G + 0,114 B)", not isti))
        if not isti:
            u.append("Slika je bila u boji. Modeli su trenirani na grayscale slikama, a konverzija mijenja piksele.")

    # 2) 256 x 256
    w, h = im.size
    if (w, h) == (DIM, DIM):
        k.append(("Dimenzije", "slika je već 256×256, bez izmjene", False))
    elif nacin == "isjecak" and min(w, h) >= DIM:
        x, y = (w - DIM) // 2, (h - DIM) // 2
        im = im.crop((x, y, x + DIM, y + DIM))
        k.append(("Dimenzije", f"{w}×{h}, uzet centralni isječak 256×256, bez interpolacije", True))
        u.append("Analiziran je samo centralni dio slike. Modeli su trenirani na smanjenim slikama, pa je na isječcima "
                 "pune rezolucije tačnost manja nego u izvještaju (oko 61 do 68 % pri 0,4 bpp, na 200 slika 512×512).")
    else:
        s = min(w, h)
        if w != h:
            x, y = (w - s) // 2, (h - s) // 2
            im = im.crop((x, y, x + s, y + s))
        if s != DIM:
            im = im.resize((DIM, DIM), Image.BICUBIC)
            promjena = True
        opis = f"{w}×{h}, " + (f"uzet centralni kvadrat {s}×{s}, " if w != h else "")
        k.append(("Dimenzije", opis + ("smanjeno na 256×256 (bicubic)" if s > DIM else "uvećano na 256×256 (bicubic)" if s != DIM else "bez interpolacije"), True))
        if s > DIM:
            u.append("Slika je smanjena na 256×256. Ako je poruka bila skrivena prije smanjivanja, interpolacija je "
                     "uglavnom izbrisala njen trag: u našoj provjeri na 200 slika tačnost je tada pala na oko 50 %. Ako je "
                     "poruka skrivena u originalnoj veličini, u dodatnim postavkama izaberite centralni isječak.")
        elif s < DIM:
            u.append("Slika je manja od 256×256 pa je uvećana. Interpolacija mijenja šum na koji se modeli oslanjaju.")
    a = np.asarray(im, dtype=np.uint8)
    if a.std() < 1:
        u.append("Slika je gotovo jednobojna (σ < 1). Takve slike su u LV5 označene kao neispravne, pa rezultat nema značenje.")
    prikaz = prikaz.convert("L" if prikaz.mode in ("1", "L") else "RGB")
    prikaz.thumbnail((900, 900))
    return Priprema(ime, a.copy(), prikaz, k, u, promjena)


# ------------------------------------------------------------------ SRM (pristup 1)
KV = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
               [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12
SRM_FILTERI = {
    "1. red, horizontalni": np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], np.float32),
    "1. red, vertikalni": np.array([[0, 0, 0], [0, -1, 0], [0, 1, 0]], np.float32),
    "2. red, horizontalni": np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], np.float32) / 2,
    "2. red, vertikalni": np.array([[0, 1, 0], [0, -2, 0], [0, 1, 0]], np.float32) / 2,
    "SQUARE 3×3": np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], np.float32) / 4,
    "KV 5×5": KV,
}
Q, T = 1.0, 2


def rezidual(img, filter_="KV 5×5"):
    return cv2.filter2D(img.astype(np.float32), -1, SRM_FILTERI[filter_], borderType=cv2.BORDER_REFLECT)


def _ko_okurencija(R):
    B = 2 * T + 1
    Rs = R + T
    h = Rs[:, :-2] * B * B + Rs[:, 1:-1] * B + Rs[:, 2:]
    v = Rs[:-2, :] * B * B + Rs[1:-1, :] * B + Rs[2:, :]
    hist = np.bincount(h.ravel(), minlength=B ** 3) + np.bincount(v.ravel(), minlength=B ** 3)
    return hist / hist.sum()


def srm_karakteristike(img):
    dijelovi = []
    for ime in SRM_FILTERI:
        R = np.clip(np.round(rezidual(img, ime) / Q), -T, T).astype(np.int64)
        dijelovi.append(_ko_okurencija(R[2:-2, 2:-2]))
    return np.concatenate(dijelovi).astype(np.float32)


# ------------------------------------------------------------------ Yedroudj-Net (pristup 2)
class Abs(nn.Module):
    def forward(self, x):
        return x.abs()


def _blok(c_ul, c_iz, k, pool, abs_=False):
    sl = [nn.Conv2d(c_ul, c_iz, k, padding=k // 2, bias=False)]
    if abs_:
        sl.append(Abs())
    sl += [nn.BatchNorm2d(c_iz), nn.ReLU()]
    if pool == "avg":
        sl.append(nn.AvgPool2d(5, stride=2, padding=2))
    if pool == "global":
        sl.append(nn.AdaptiveAvgPool2d(1))
    return nn.Sequential(*sl)


class YedroudjNet(nn.Module):
    """Konačna konfiguracija iz LV7: ReLU, jedan FC sloj, ulaz u rasponu [-1, 1].
    Težine 30 SRM filtera učitavaju se iz checkpointa zajedno sa ostalim."""

    def __init__(self):
        super().__init__()
        self.srm = nn.Conv2d(1, 30, 5, padding=2, bias=False)
        self.blok1 = _blok(30, 30, 5, None, abs_=True)
        self.blok2 = _blok(30, 30, 5, "avg")
        self.blok3 = _blok(30, 32, 3, "avg")
        self.blok4 = _blok(32, 64, 3, "avg")
        self.blok5 = _blok(64, 128, 3, "global")
        self.fc3 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.blok3(self.blok2(self.blok1(self.srm(x))))
        return self.fc3(self.blok5(self.blok4(x)).flatten(1))


def uredjaj():
    d = os.environ.get("STEGO_UREDJAJ")
    if d:
        return d
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


# ------------------------------------------------------------------ modeli
FAJLOVI = {("Yedroudj-Net", "WOW 0.4"): "Y20_kombinacija.pt"}
for _p in POSTAVKE:
    FAJLOVI.setdefault(("Yedroudj-Net", _p), f"YF_{_p.replace(' ', '_')}.pt")
    FAJLOVI[("SRM + SVM", _p)] = f"SVM_{_p.replace(' ', '_')}.joblib"
    FAJLOVI[("SRM + RF", _p)] = f"RF_{_p.replace(' ', '_')}.joblib"
VRSTE = ["Yedroudj-Net", "SRM + SVM", "SRM + RF"]

_ucitani = {}


def ucitaj_model(kljuc):
    if kljuc not in _ucitani:
        put = MODELI_DIR / FAJLOVI[kljuc]
        if not put.exists():
            raise FileNotFoundError(f"Nedostaje fajl modela: {put}")
        if put.suffix == ".pt":
            m = YedroudjNet()
            m.load_state_dict(torch.load(put, map_location="cpu", weights_only=True))
            m = m.to(uredjaj()).eval()
        else:
            m = joblib.load(put)
            if kljuc[0] == "SRM + RF":
                m.set_params(n_jobs=1)
        _ucitani[kljuc] = m
    return _ucitani[kljuc]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Predikcija:
    """Računa sirove izlaze modela za niz slika; SRM karakteristike računa samo jednom.

    Sirovi izlaz je: logit vjerovatnoće (mreža, RF), odnosno decision_function (SVM).
    U sva tri slučaja prag odluke iz izvještaja je 0.
    """

    def __init__(self, slike):
        self.slike = np.stack(slike)
        self._kar = None
        self._izlaz = {}

    @property
    def kar(self):
        if self._kar is None:
            self._kar = np.stack([srm_karakteristike(s) for s in self.slike])
        return self._kar

    def spreman(self, kljucevi):
        return all(k in self._izlaz for k in kljucevi)

    @torch.inference_mode()
    def _mreza(self, m, napredak):
        izl, d, n = [], uredjaj(), len(self.slike)
        batch = 8 if d == "cpu" else 32
        for i in range(0, n, batch):
            x = torch.from_numpy(self.slike[i:i + batch]).float()[:, None] / 127.5 - 1.0
            z = m(x.to(d)).float().cpu().numpy()
            izl.append(z[:, 1] - z[:, 0])
            napredak(min(i + batch, n) / n)
        return np.concatenate(izl)

    def izlaz(self, kljuc, napredak=lambda f: None):
        if kljuc not in self._izlaz:
            m = ucitaj_model(kljuc)
            if kljuc[0] == "Yedroudj-Net":
                r = self._mreza(m, napredak)
            else:
                X, r = self.kar, []
                for i in range(0, len(X), 128):
                    d = X[i:i + 128]
                    r.append(m.decision_function(d) if kljuc[0] == "SRM + SVM" else _logit(m.predict_proba(d)[:, 1]))
                    napredak(min(i + 128, len(X)) / len(X))
                r = np.concatenate(r)
            self._izlaz[kljuc] = np.asarray(r, float)
        return self._izlaz[kljuc]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def ucitaj_kalibraciju():
    with open(PODACI_DIR / "kalibracija.json", encoding="utf-8") as f:
        return json.load(f)


def vjerovatnoca_modela(pred, kljuc, kal):
    """Kalibrisana vjerovatnoća; prag 0,5 daje iste odluke kao prag iz izvještaja."""
    return sigmoid(kal["modeli"][" | ".join(kljuc)]["nagib"] * pred.izlaz(kljuc))


def vjerovatnoca_auto(pred, kal):
    """Nepoznat algoritam: logistička kombinacija modela izabrana na validacijskom skupu."""
    a = kal["auto"]
    z = a["pomak"] + sum(t * pred.izlaz(tuple(k.split(" | "))) for k, t in a["tezine"].items())
    return sigmoid(np.asarray(z))


# ------------------------------------------------------------------ tekstura
def tekstura(img, kal):
    e = float(np.abs(rezidual(img)).mean())
    g1, g2 = kal["tekstura_granice"]
    return e, "niska" if e <= g1 else "srednja" if e <= g2 else "visoka"


# ------------------------------------------------------------------ metrike
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def metrike(y, p, prag=0.5):
    """Metrike iz Tabele 22. Vrijednosti koje se ne mogu izračunati (samo jedna klasa) su None."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, p >= prag, labels=[0, 1]).ravel())
    dio = lambda a, b: a / b if b else None
    r = {"n": len(y), "TP": tp, "FP": fp, "TN": tn, "FN": fn, "tačnost": (tp + tn) / len(y),
         "CI": wilson(tp + tn, len(y)), "preciznost": dio(tp, tp + fp), "odziv": dio(tp, tp + fn),
         "specifičnost": dio(tn, tn + fp), "F1": dio(2 * tp, 2 * tp + fp + fn), "P_E": None, "ROC-AUC": None, "roc": None}
    if 0 < y.sum() < len(y):
        fpr, tpr, _ = roc_curve(y, p)
        r.update({"P_E": float(np.min((fpr + 1 - tpr) / 2)), "ROC-AUC": float(roc_auc_score(y, p)), "roc": (fpr, tpr)})
    return r


# ------------------------------------------------------------------ tačni odgovori (CSV i sl.)
_STEGO = {"stego", "1", "1.0", "da", "yes", "true", "skrivena", "ima", "ima poruku", "poruka", "steg", "modified", "positive"}
_COVER = {"cover", "0", "0.0", "ne", "no", "false", "cista", "čista", "nema", "nema poruku", "original", "clean", "negative"}
_KOL_IME = ("fajl", "file", "filename", "naziv", "ime", "slika", "image", "name", "path", "putanja", "id")
_KOL_KLASA = ("klasa", "oznaka", "label", "class", "odgovor", "tacno", "tačno", "stvarno", "stego", "target", "y", "tip")


def u_klasu(v):
    """Tekst oznake -> 1 (stego), 0 (cover) ili None."""
    s = str(v).strip().strip("\"'").lower()
    if s in _STEGO:
        return 1
    if s in _COVER:
        return 0
    if re.match(r"^(wow|s-?uniward|suniward|hugo)\b", s):
        return 1
    return None


def _normalizuj_put(s):
    return re.sub(r"^\./", "", str(s).strip().replace("\\", "/")).lower()


def procitaj_odgovore(podaci, ime):
    """CSV/TSV/TXT/XLSX -> (DataFrame[ime, klasa], poruke). Sam prepoznaje separator, kolone i zapis oznaka."""
    poruke = []
    if ime.lower().endswith(("xlsx", "xls")):
        df = pd.read_excel(io.BytesIO(podaci), header=None, dtype=str)
    else:
        for enc in ("utf-8-sig", "cp1250", "latin-1"):
            try:
                tekst = podaci.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        redovi = [r for r in tekst.splitlines() if r.strip()]
        if not redovi:
            raise ValueError("Fajl sa odgovorima je prazan.")
        sep = max([",", ";", "\t", "|"], key=lambda s: sum(s in r for r in redovi))
        if not any(sep in r for r in redovi):
            sep = r"\s+"
        df = pd.read_csv(io.StringIO("\n".join(redovi)), sep=sep, header=None, dtype=str, engine="python",
                         skipinitialspace=True)
    df = df.dropna(how="all").reset_index(drop=True)
    if df.shape[1] < 2 or df.empty:
        raise ValueError("Potrebne su bar dvije kolone: naziv slike i oznaka (cover/stego ili 0/1).")

    # da li je prvi red zaglavlje
    prvi = [str(v).strip().lower() for v in df.iloc[0]]
    ima_zaglavlje = any(v in _KOL_IME for v in prvi) or (
        any(v in _KOL_KLASA and u_klasu(v) is None for v in prvi))
    kol_ime = kol_klasa = None
    tijelo = df
    if ima_zaglavlje:
        tijelo = df.iloc[1:].reset_index(drop=True)
        kol_ime = next((prvi.index(n) for n in _KOL_IME if n in prvi), None)
        kol_klasa = next((prvi.index(n) for n in _KOL_KLASA if n in prvi and prvi.index(n) != kol_ime), None)
    if tijelo.empty:
        raise ValueError("Fajl sa odgovorima ima samo zaglavlje.")
    udio = [tijelo[c].map(lambda v: u_klasu(v) is not None).mean() for c in tijelo.columns]
    if kol_klasa is None or udio[kol_klasa] == 0:
        kand = [c for c in range(tijelo.shape[1]) if c != kol_ime]
        # kod istog udjela prednost ima kolona sa tekstualnim oznakama i ona dalje desno
        kol_klasa = max(kand, key=lambda c: (udio[c], c))
    if udio[kol_klasa] == 0:
        raise ValueError("Nijedna kolona ne sadrži prepoznatljive oznake. Dozvoljeno: cover/stego, 0/1, ne/da.")
    if kol_ime is None:
        ekst = re.compile(r"\.(?:" + "|".join(EKSTENZIJE) + r")$", re.I)
        kol_ime = max((c for c in range(tijelo.shape[1]) if c != kol_klasa),
                      key=lambda c: (tijelo[c].astype(str).str.contains(ekst).mean(), -c))
    out = pd.DataFrame({"ime": tijelo[kol_ime].map(_normalizuj_put), "klasa": tijelo[kol_klasa].map(u_klasu)})
    lose = int(out.klasa.isna().sum())
    if lose:
        poruke.append(f"Preskočeno redova sa neprepoznatom oznakom: {lose}.")
    out = out.dropna()
    sukob = out.groupby("ime").klasa.nunique()
    sukob = set(sukob[sukob > 1].index)
    if sukob:
        poruke.append(f"Izostavljeno slika koje u fajlu imaju dvije različite oznake: {len(sukob)}.")
        out = out[~out.ime.isin(sukob)]
    out = out.drop_duplicates("ime").reset_index(drop=True)
    out["klasa"] = out.klasa.astype(int)
    return out, poruke


def spoji_odgovore(imena, odgovori):
    """Za svaku sliku traži oznaku: puna putanja, pa ime fajla, pa ime bez ekstenzije. Dvosmislena imena se ne spajaju."""
    mapa = dict(zip(odgovori.ime, odgovori.klasa))
    norm = [_normalizuj_put(i) for i in imena]
    rez, iskoristeno = [None] * len(imena), set()
    bez = lambda s: re.sub(r"\.(" + "|".join(EKSTENZIJE) + r")$", "", s)
    for f in (lambda s: s, lambda s: s.rsplit("/", 1)[-1], lambda s: bez(s.rsplit("/", 1)[-1])):
        po_kljucu = {}
        for k in mapa:
            po_kljucu.setdefault(f(k), []).append(k)
        broj = pd.Series([f(n) for n in norm]).value_counts()
        for i, n in enumerate(norm):
            kand = po_kljucu.get(f(n), [])
            if rez[i] is None and len(kand) == 1 and broj[f(n)] == 1:
                rez[i] = mapa[kand[0]]
                iskoristeno.add(kand[0])
    return rez, len(mapa) - len(iskoristeno)


def klasa_iz_putanje(put):
    """cover/1.pgm -> 0, stego/1.pgm -> 1 (gleda samo nazive foldera)."""
    for d in reversed(_normalizuj_put(put).split("/")[:-1]):
        if d in ("cover", "covers"):
            return 0
        if d == "stego" or d.startswith(("stego_", "wow", "s-uniward", "suniward")):
            return 1
    return None


def procitaj_zip(podaci, max_slika=5000, max_bajtova=2_000_000_000):
    """Vraća (lista (put, bajtovi) slika, lista (ime, bajtovi) tabela)."""
    slike, tabele, ukupno = [], [], 0
    with zipfile.ZipFile(io.BytesIO(podaci)) as z:
        for i in z.infolist():
            ime = i.filename
            if i.is_dir() or ime.startswith("__MACOSX") or ime.rsplit("/", 1)[-1].startswith("."):
                continue
            ext = ime.lower().rsplit(".", 1)[-1]
            if ext not in EKSTENZIJE and ext not in ("csv", "tsv", "txt", "xlsx"):
                continue
            ukupno += i.file_size
            if ukupno > max_bajtova or len(slike) >= max_slika:
                raise ValueError(f"ZIP je prevelik (najviše {max_slika} slika).")
            (slike if ext in EKSTENZIJE else tabele).append((ime, z.read(i)))
    return slike, tabele


# ------------------------------------------------------------------ ugradnja za demonstraciju
def ugradi(img, postavka, seed=1):
    """Simulirana ugradnja nasumične poruke, isto kao pri pravljenju skupa u LV6 (biblioteka conseal)."""
    import conseal
    alg, bpp = postavka.split()
    modul = conseal.wow if alg == "WOW" else conseal.suniward
    return modul.simulate_single_channel(x0=img, alpha=float(bpp), seed=seed).astype(np.uint8)


def obradi(img, vrsta, seed=1):
    """Naknadna obrada iz testa robusnosti (LV8, poglavlje 7.5)."""
    if vrsta.startswith("JPEG"):
        _, b = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(vrsta.split()[1])])
        return cv2.imdecode(b, cv2.IMREAD_GRAYSCALE)
    if vrsta.startswith("Gauss"):
        s = np.random.default_rng(seed).normal(0, 1, img.shape)
        return np.clip(np.round(img.astype(np.float32) + s), 0, 255).astype(np.uint8)
    return img


def u_png(img):
    b = io.BytesIO()
    Image.fromarray(img).save(b, "PNG")
    return b.getvalue()
