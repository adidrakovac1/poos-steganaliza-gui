"""Provjera pripreme slika, čitanja odgovora i metrika. Pokretanje: python razvoj/testovi.py"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import steganaliza as s

rng = np.random.default_rng(0)
G = rng.integers(0, 256, (256, 256), dtype=np.uint8)


def fajl(im, fmt="PNG", **k):
    b = io.BytesIO()
    im.save(b, fmt, **k)
    return b.getvalue()


# --- priprema: 256x256 grayscale mora ostati potpuno ista
for b, ime in [(fajl(Image.fromarray(G)), "a.png"), (fajl(Image.fromarray(G), "PPM"), "a.pgm"), (fajl(Image.fromarray(G), "BMP"), "a.bmp"),
               (fajl(Image.fromarray(np.dstack([G] * 3))), "rgb.png"), (fajl(Image.fromarray(np.dstack([G] * 3 + [np.full_like(G, 255)]))), "rgba.png"),
               (fajl(Image.fromarray(G.astype(np.uint16) * 257)), "16bit.png")]:
    p = s.pripremi(b, ime)
    assert (p.slika == G).all(), ime
    assert p.upozorenja == [], (ime, p.upozorenja)
velika = rng.integers(0, 256, (512, 512), dtype=np.uint8)
p = s.pripremi(fajl(Image.fromarray(velika)), "v.png")
assert (p.slika == np.asarray(Image.fromarray(velika).resize((256, 256), Image.BICUBIC))).all() and p.izmijenjena and p.upozorenja   # kao u LV5
p = s.pripremi(fajl(Image.fromarray(velika)), "v.png", "isjecak")
assert (p.slika == velika[128:384, 128:384]).all() and p.upozorenja
for im, fmt in [(Image.fromarray(rng.integers(0, 256, (300, 900, 3), dtype=np.uint8)), "JPEG"), (Image.fromarray(G[:50, :90]), "PNG"),
                (Image.fromarray(G).convert("P"), "GIF"), (Image.fromarray(G > 127), "PNG"), (Image.new("RGBA", (300, 300), (9, 9, 9, 90)), "PNG"),
                (Image.fromarray(G).convert("CMYK"), "TIFF"), (Image.fromarray(velika.astype(np.float32) / 255), "TIFF")]:
    p = s.pripremi(fajl(im, fmt), "x")
    assert p.slika.shape == (256, 256) and p.slika.dtype == np.uint8, (im.mode, fmt)
try:
    s.pripremi(b"nije slika", "x.png"); raise SystemExit("trebalo je javiti grešku")
except ValueError:
    pass

# --- tačni odgovori u raznim oblicima
def odg(t, ime="o.csv"):
    d, por = s.procitaj_odgovore(t.encode("utf-8"), ime)
    return dict(zip(d.ime, d.klasa)), por

ocek = {"1.pgm": 0, "2.pgm": 1}
for t in ["fajl,klasa\n1.pgm,cover\n2.pgm,stego", "1.pgm;0\n2.pgm;1", "label\tfilename\n0\t1.pgm\n1\t2.pgm", "1.pgm cover\n2.pgm stego\n",
          "\ufefffajl;odgovor\n1.pgm;NE\n2.pgm;DA", "cover,1.pgm\nstego,2.pgm", "id,slika,stego\n7,1.pgm,0\n8,2.pgm,1",
          "fajl,klasa\n1.pgm,cover\n2.pgm,WOW 0.4", "file,width,label\n1.pgm,256,cover\n2.pgm,256,stego"]:
    assert odg(t)[0] == ocek, (t, odg(t))
assert odg("fajl,klasa\n1.pgm,cover\n2.pgm,stego\n3.pgm,mozda\n4.pgm,0\n4.pgm,1")[0] == ocek
for t in ["", "samo_jedna\n", "a,b\n1.pgm,x\n"]:
    try:
        odg(t); raise SystemExit(f"trebalo je javiti grešku: {t!r}")
    except ValueError:
        pass
d, _ = s.procitaj_odgovore(b"fajl,klasa\n1,cover\n2.pgm,stego\ncover/3.pgm,0\nstego/3.pgm,1\n9.pgm,1", "o.csv")
y, visak = s.spoji_odgovore(["1.pgm", "2.png", "cover/3.pgm", "stego/3.pgm", "5.pgm"], d)
assert y == [0, 1, 0, 1, None] and visak == 1, (y, visak)
assert s.spoji_odgovore(["a/3.pgm", "b/3.pgm"], d)[0] == [None, None]      # dvosmisleno se ne pogađa
assert [s.klasa_iz_putanje(x) for x in ["x/cover/1.pgm", "stego/1.pgm", "1.pgm", "WOW_0.4/1.pgm"]] == [0, 1, None, 1]

b = io.BytesIO()
with zipfile.ZipFile(b, "w") as z:
    z.writestr("cover/1.pgm", fajl(Image.fromarray(G), "PPM")); z.writestr("o.csv", "1.pgm,0"); z.writestr("__MACOSX/x.png", "x")
a, c = s.procitaj_zip(b.getvalue())
assert len(a) == 1 and len(c) == 1

# --- metrike
m = s.metrike([0, 0, 1, 1], [.1, .6, .7, .4])
assert (m["TP"], m["FP"], m["TN"], m["FN"]) == (1, 1, 1, 1) and m["tačnost"] == .5 and m["ROC-AUC"] == .75
assert s.metrike([1, 1], [.9, .2])["ROC-AUC"] is None
print("Svi testovi su prošli.")
