"""PDF izvještaj o provjeri jedne ili više slika."""
import io
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image as PImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

COVER, STEGO, TAMNA = "#257de0", "#f47230", "#2b2175"
_F = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", _F / "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", _F / "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")
P = ParagraphStyle("p", fontName="DV", fontSize=9, leading=13)
MALI = ParagraphStyle("m", P, fontSize=7.5, leading=10.5, textColor=colors.HexColor("#55546b"))
CELIJA = ParagraphStyle("c", P, fontSize=7.5, leading=9.5, splitLongWords=1)
H2 = ParagraphStyle("h2", P, fontName="DVB", fontSize=11.5, leading=15, textColor=colors.HexColor(TAMNA), spaceBefore=9, spaceAfter=4)
SIRINA = A4[0] - 36 * mm


def pct(x, d=1):
    return "-" if x is None or x != x else f"{x * 100:.{d}f} %".replace(".", ",")


def _slika(a, sirina):
    im = a if isinstance(a, PImage.Image) else PImage.fromarray(a)
    b = io.BytesIO()
    im.save(b, "PNG")
    b.seek(0)
    return Image(b, sirina, sirina * im.height / im.width)


def _graf(crtaj, sirina, omjer=0.95):
    f = Figure(figsize=(3.3, 3.3 * omjer), dpi=220, layout="constrained")
    FigureCanvasAgg(f)
    ax = f.subplots()
    ax.tick_params(labelsize=8)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    crtaj(ax)
    b = io.BytesIO()
    f.savefig(b, format="png")
    b.seek(0)
    return Image(b, sirina, sirina * omjer)


def _tabela(red, sirine, zaglavlje=True, stil=()):
    t = Table(red, colWidths=sirine, repeatRows=int(zaglavlje))
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "DV", 8), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("LINEBELOW", (0, 0), (-1, -1), .4, colors.HexColor("#d9daf0")), ("TOPPADDING", (0, 0), (-1, -1), 3),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4)] +
                          ([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9e8fb")), ("FONT", (0, 0), (-1, 0), "DVB", 8)] if zaglavlje else []) +
                          list(stil)))
    return t


def _sastavi(dijelovi, podnaslov):
    sada = datetime.now().strftime("%d.%m.%Y. %H:%M")

    def strana(c, d):
        c.saveState()
        if d.page == 1:
            c.setFillColor(colors.HexColor(TAMNA))
            c.rect(0, A4[1] - 30 * mm, A4[0], 30 * mm, stroke=0, fill=1)
            c.setFillColor(colors.white)
            c.setFont("DVB", 15)
            c.drawString(18 * mm, A4[1] - 15 * mm, "Detekcija skrivenih poruka u slikama")
            c.setFont("DV", 9)
            c.drawString(18 * mm, A4[1] - 22 * mm, f"{podnaslov}, {sada}")
        c.setFillColor(colors.HexColor("#55546b"))
        c.setFont("DV", 7.5)
        c.drawString(18 * mm, 10 * mm, "Tim Advokati, Prepoznavanje oblika i obrada slike")
        c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Strana {d.page}")
        c.restoreState()

    b = io.BytesIO()
    doc = SimpleDocTemplate(b, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
                            title="Izvještaj o provjeri slika", author="Tim Advokati")
    doc.build([Spacer(1, 17 * mm), *dijelovi], onFirstPage=strana, onLaterPages=strana)
    return b.getvalue()


def _napomena():
    return Paragraph("Rezultat je procjena modela, a ne dokaz. Modeli su trenirani na nekompresovanim grayscale slikama 256×256 iz baze "
                     "BOSSbase i algoritmima WOW i S-UNIWARD. Ne čitaju poruku i ne procjenjuju njenu dužinu.", MALI)


def jedna_slika(pr, rezidual, filter_, p, prag, sigurnost, model, tacnost, tekstura, stvarno=None):
    """pr: Priprema; rezidual: RGB slika; stvarno: 0, 1 ili None."""
    stego = p >= prag
    boja = colors.HexColor(STEGO if stego else COVER)
    naslov = "Vjerovatno sadrži skrivenu poruku" if stego else "Nije pronađen trag skrivene poruke"
    veliki = ParagraphStyle("v", P, fontName="DVB", fontSize=21, leading=26, alignment=1)
    red = [[Paragraph(pct(p), veliki), [Paragraph(f"<b>{naslov}</b>", ParagraphStyle("n", P, fontSize=12, leading=16)),
                                       Paragraph(f"Klasa: <b>{'stego' if stego else 'cover'}</b>, sigurnost odluke: {sigurnost}, "
                                                 f"prag odluke: {pct(prag, 0)}", P)]]]
    okvir = Table(red, colWidths=[42 * mm, SIRINA - 42 * mm])
    okvir.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff0e7" if stego else "#e8f2fe")),
                               ("LINEBEFORE", (0, 0), (0, -1), 5, boja), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 11)]))
    d = [Paragraph(escape(pr.ime), H2), okvir]
    if stvarno is not None:
        d += [Spacer(1, 4), Paragraph(f"Tačan odgovor je <b>{'stego' if stvarno else 'cover'}</b>, pa je odluka "
                                      f"<b>{'tačna' if stego == bool(stvarno) else 'netačna'}</b>.", P)]
    if pr.upozorenja:
        d += [Paragraph("Upozorenja", H2)] + [Paragraph("- " + escape(u), P) for u in pr.upozorenja]
    s = SIRINA / 3 - 3 * mm
    orig = pr.original.copy()
    orig_s = _slika(orig, s if orig.width >= orig.height else s * orig.width / orig.height)
    t = Table([[orig_s, _slika(pr.slika, s), _slika(rezidual, s)],
               [Paragraph(x, MALI) for x in ("Učitana slika", "Ulaz u model: grayscale, 256×256", f"SRM rezidual, filter {filter_}")]],
              colWidths=[SIRINA / 3] * 3)
    t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, 0), "BOTTOM")]))
    d += [Paragraph("Prikaz slike", H2), t, Paragraph("Podaci o provjeri", H2)]
    podaci = [[k, v] for k, v, _ in pr.koraci] + [["Tekstura", tekstura], ["Model", model], ["Tačnost na testnom skupu", tacnost]]
    d += [_tabela([[Paragraph(f"<b>{a}</b>", CELIJA), Paragraph(escape(b), CELIJA)] for a, b in podaci], [48 * mm, SIRINA - 48 * mm], False),
          Spacer(1, 8), _napomena()]
    return _sastavi(d, "Izvještaj o provjeri slike")


def _matrica(m):
    def f(ax):
        M = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        U = M / np.maximum(M.sum(1, keepdims=True), 1)
        ax.imshow(U, cmap="Blues", vmin=0, vmax=1.15, aspect="auto")
        for (i, j), n in np.ndenumerate(M):
            ax.text(j, i, f"{n}\n({pct(U[i, j], 0)})", ha="center", va="center", fontsize=10, color="white" if U[i, j] > .6 else "black")
        ax.set_xticks([0, 1], ["cover", "stego"])
        ax.set_yticks([0, 1], ["cover", "stego"])
        ax.set_xlabel("predviđeno", fontsize=8)
        ax.set_ylabel("stvarno", fontsize=8)
        ax.set_title("Matrica konfuzije", fontsize=9)
    return f


def _roc(m):
    def f(ax):
        ax.plot([0, 100], [0, 100], "--", c="#b5b5b5", lw=1)
        ax.plot(m["roc"][0] * 100, m["roc"][1] * 100, c="#6a4ce2", lw=1.8)
        ax.plot((1 - m["specifičnost"]) * 100, m["odziv"] * 100, "o", c="#191919", ms=5)
        ax.set_xlabel("lažni alarmi (%)", fontsize=8)
        ax.set_ylabel("otkrivene stego (%)", fontsize=8)
        ax.set_title("ROC kriva (tačka: trenutni prag)", fontsize=9)
    return f


def _hist(p, y, prag):
    def f(ax):
        iv = np.linspace(0, 100, 21)
        if y is None:
            ax.hist(p * 100, iv, color="#6a4ce2", rwidth=.92)
        else:
            ax.hist(p[y == 0] * 100, iv, color=COVER, alpha=.6, label="cover")
            ax.hist(p[y == 1] * 100, iv, color=STEGO, alpha=.6, label="stego")
            ax.legend(fontsize=7, frameon=False)
        ax.axvline(prag * 100, c="#191919", ls="--", lw=1)
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.set_xlabel("vjerovatnoća stego (%)", fontsize=8)
        ax.set_ylabel("broj slika", fontsize=8)
        ax.set_title("Raspodjela vjerovatnoća", fontsize=9)
    return f


def vise_slika(t, p, y, prag, m, model):
    """t: tabela po slici iz aplikacije; y: lista oznaka (0, 1, None) ili None; m: metrike ili None."""
    d = [Paragraph("Sažetak", H2), Paragraph(f"Provjereno slika: <b>{len(t)}</b>, od toga stego: <b>{int((p >= prag).sum())}</b>, cover: "
                                            f"<b>{int((p < prag).sum())}</b>. Prag odluke: {pct(prag, 0)}.<br/>Model: {escape(model)}.", P)]
    n_up = int((t.sigurnost == "nepouzdano").sum())
    if n_up:
        d.append(Paragraph(f"Slika sa nepouzdanim rezultatom (kompresija, boja ili promjena dimenzija): <b>{n_up}</b>.", P))
    s = SIRINA / 3 - 2 * mm
    if m:
        ima = np.array([v is not None for v in y])
        yy = np.array([v for v in y if v is not None])
        naz = ["Tačnost", "Preciznost", "Odziv", "Specifičnost", "F1-mjera", "ROC-AUC", "P_E"]
        dec = lambda v: "-" if v is None else f"{v:.3f}".replace(".", ",")
        vr = [pct(m["tačnost"]), pct(m["preciznost"]), pct(m["odziv"]), pct(m["specifičnost"]), pct(m["F1"]), dec(m["ROC-AUC"]), dec(m["P_E"])]
        grafovi = [_graf(_matrica(m), s)] + ([_graf(_roc(m), s)] if m["roc"] else []) + [_graf(_hist(p[ima], yy, prag), s)]
        tekst = f"95 % interval pouzdanosti za tačnost: {pct(m['CI'][0])} do {pct(m['CI'][1])}."
        if m["n"] < 100:
            tekst += " Uzorak je mali, pa su vrijednosti okvirne."
        d += [Paragraph(f"Tačnost na {m['n']} slika sa poznatim odgovorom", H2),
              _tabela([naz, vr], [SIRINA / 7] * 7, stil=[("ALIGN", (0, 0), (-1, -1), "CENTER"), ("FONT", (0, 1), (-1, 1), "DVB", 10)]),
              Spacer(1, 4), Paragraph(tekst, MALI)]
    else:
        grafovi = [_graf(_hist(p, None, prag), SIRINA * .55, .6)]
    d += [Spacer(1, 6), KeepTogether(Table([grafovi], colWidths=[SIRINA / len(grafovi)] * len(grafovi)))]
    kol = ["slika", "vjerovatnoća stego (%)", "rezultat"] + (["tačan odgovor", "ocjena"] if y else []) + ["sigurnost", "tekstura"]
    naz = {"vjerovatnoća stego (%)": "stego (%)", "tačan odgovor": "odgovor"}
    red = [[naz.get(k, k) for k in kol]]
    stil = []
    for i, r in enumerate(t[kol].to_dict("records"), 1):
        red.append([Paragraph(escape(str(r[k])), CELIJA) if k == "slika" else
                    f"{r[k]:.1f}".replace(".", ",") if k.startswith("vjer") else r[k] for k in kol])
        if r.get("ocjena") == "netačno":
            stil.append(("BACKGROUND", (kol.index("ocjena"), i), (kol.index("ocjena"), i), colors.HexColor("#fbdcdc")))
    ost = (SIRINA - 52 * mm) / (len(kol) - 1)
    d += [Paragraph("Rezultat po slici", H2), _tabela(red, [52 * mm] + [ost] * (len(kol) - 1), stil=stil), Spacer(1, 8), _napomena()]
    return _sastavi(d, "Izvještaj o provjeri više slika")
