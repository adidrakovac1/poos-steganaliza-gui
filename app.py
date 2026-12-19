"""Detekcija skrivenih poruka u slikama: grafički interfejs (LV9, tim Advokati).
Pokretanje: streamlit run app.py"""

from urllib.parse import quote

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import izvjestaj
import steganaliza as s

st.set_page_config(page_title="Detekcija skrivenih poruka u slikama", page_icon=":material/search:", layout="wide")
COVER, STEGO = "#257de0", "#f47230"
BOJE_MODELA = {"Yedroudj-Net": "#6a4ce2", "SRM + SVM": "#00b894", "SRM + RF": "#f2a600", "EfficientNet-B0": "#8a8a8a"}
PROZIRNO = dict(strokeWidth=0)
st.html("""<style>
[data-testid=stMainBlockContainer]{padding-top:4.6rem;padding-bottom:3rem}
[data-testid=stHeader]{background:#ffffff;border-bottom:1px solid #d9daf0}
.zaglavlje{color:#fff;border-radius:16px;
  padding:26px 32px;position:relative;overflow:hidden}
.zaglavlje h1{color:#fff;font-size:2.1rem;margin:0;padding:0}
.zaglavlje p{color:#e7e6ff;margin:6px 0 0;max-width:72%;font-size:1.02rem}
[class*=st-key-kartica]{background:#fff;border:1px solid #d9daf0;border-radius:14px;padding:18px 20px;
  box-shadow:0 2px 10px rgba(43,33,117,.06)}
[data-testid=stMetric]{background:#fff;border:1px solid #d9daf0;border-top:4px solid #4b3bc4;border-radius:12px;padding:12px 16px;
  box-shadow:0 2px 10px rgba(43,33,117,.06)}
[data-testid=stMetricValue]{color:#2b2175;font-weight:650;font-size:1.8rem}
[data-testid=stFileUploaderDropzone]{background:#f0effd;border:2px dashed #8e83e0}
[data-testid=stMainBlockContainer] h2,[data-testid=stMainBlockContainer] h3{color:#2b2175}
[data-testid=stImage] img{border:1px solid #d9daf0}
.korak{background:#fff;border:1px solid #d9daf0;border-radius:14px;padding:18px 20px;height:100%}
.korak b{color:#2b2175;font-size:1.05rem}
.korak span{display:inline-block;width:32px;height:32px;line-height:32px;text-align:center;border-radius:50%;color:#fff;
  font-weight:700;margin-bottom:10px}
</style>""")


# ------------------------------------------------------------------ pomoćne funkcije
def zaglavlje(naslov, opis):
    """Obojeno zaglavlje stranice; kvadratići podsjećaju na mapu promijenjenih piksela."""
    g = np.random.default_rng(3)
    kv = "".join(f'<rect x="{x * 14}" y="{y * 14}" width="12" height="12" rx="2" fill="{b}" opacity="{o:.2f}"/>'
                 for x in range(24) for y in range(12) if g.random() < x / 34
                 for b, o in [(g.choice(["#ffffff", "#f47230", "#8fc1ff"], p=[.4, .25, .35]), g.uniform(.15, .6))])
    svg = quote(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 336 168">{kv}</svg>')
    st.html(f'<style>.zaglavlje{{background:url("data:image/svg+xml,{svg}") right center/auto 100% no-repeat,'
            'linear-gradient(110deg,#2b2175 0%,#4b3bc4 50%,#257de0 100%)}</style>'
            f'<div class="zaglavlje"><h1>{naslov}</h1><p>{opis}</p></div>')


def pct(x, d=1):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f} %".replace(".", ",")


def dec(x, d=3):
    return "-" if x is None else f"{x:.{d}f}".replace(".", ",")


@st.cache_data
def tabela(ime):
    return pd.read_csv(s.PODACI_DIR / f"LV8_{ime}.csv")


@st.cache_data
def kalibracija():
    return s.ucitaj_kalibraciju()


KAL = kalibracija()
AUTO_KLJUCEVI = [tuple(k.split(" | ")) for k in KAL["auto"]["tezine"]]


def najbolji_izbor(postavka):
    """Ono što na validacijskom skupu ima najveću tačnost za postavku: pojedinačni model ili kombinacija ('auto')."""
    t = tabela("test_metrike")
    t = t[(t.postavka == postavka) & t.model.isin(s.VRSTE)]
    naj = t.loc[t["val_tačnost"].idxmax()]
    return "auto" if KAL["auto"]["val_tacnost_cv"][postavka] > naj["val_tačnost"] else (naj.model, postavka)


def naziv_izbora(izbor, postavka=True):
    if izbor == "auto":
        return "kombinacija " + " + ".join(m for m, _ in AUTO_KLJUCEVI)
    return f"{izbor[0]} ({s.naziv_postavke(izbor[1])})" if postavka else izbor[0]


def tacnost_izbora(izbor, postavka=None, grupa=None):
    """Testna tačnost izbora; postavka=None znači da je algoritam nepoznat (prosjek sve četiri)."""
    if izbor == "auto":
        a = KAL["auto"]
        v = a["tekstura"][grupa] if grupa else {p: x["tačnost"] for p, x in a["test"].items()}
        return v[postavka] if postavka else float(np.mean(list(v.values())))
    return test_tacnost(izbor, grupa)


def test_tacnost(kljuc, grupa=None):
    if grupa:
        t = tabela("tacnost_po_teksturi")
        return float(t[(t.model == kljuc[0]) & (t.postavka == kljuc[1]) & (t.tekstura == grupa)]["tačnost"].iloc[0])
    t = tabela("test_metrike")
    return float(t[(t.model == kljuc[0]) & (t.postavka == kljuc[1])]["tačnost"].iloc[0])


def vjerovatnoce(pred, izbor):
    """izbor: 'auto' ili (model, postavka)"""
    kljucevi = AUTO_KLJUCEVI if izbor == "auto" else [izbor]
    if not pred.spreman(kljucevi):
        traka = st.progress(0.0, "Analiziram slike...")
        for i, k in enumerate(kljucevi):
            pred.izlaz(k, lambda f, i=i: traka.progress((i + f) / len(kljucevi), "Analiziram slike..."))
        traka.empty()
    return s.vjerovatnoca_auto(pred, KAL) if izbor == "auto" else s.vjerovatnoca_modela(pred, izbor, KAL)


def oboji_ocjenu(v):
    v = str(v)
    return ("background-color:#fbdcdc;color:#8f1d1d" if v.endswith("netačno") else
            "background-color:#dcf3e4;color:#14603a" if v.endswith("tačno") else "")


def jacina(p, prag):
    d = abs(p - prag) / (1 - prag if p >= prag else prag)
    return "jaka" if d >= 0.7 else "umjerena" if d >= 0.3 else "slaba"


def os_x(**k):
    return alt.Axis(grid=False, labelColor="#666666", titleColor="#666666", **k)


def os_y(**k):
    return alt.Axis(gridColor="#ececec", domain=False, ticks=False, labelColor="#666666", titleColor="#666666", **k)


def graf(c, visina=280):
    st.altair_chart(c.properties(height=visina).configure_view(**PROZIRNO).configure(background="transparent"), width="stretch")


KLASA_BOJA = alt.Color("klasa:N", title=None, scale=alt.Scale(domain=["cover", "stego"], range=[COVER, STEGO]),
                       legend=alt.Legend(orient="top"))


# ------------------------------------------------------------------ izbor modela
def izbor_modela(kljuc):
    """Kontrole za način provjere. Vraća (izbor, poznata postavka ili None); izbor je 'auto' ili (model, postavka)."""
    nacin = st.radio("Šta znate o slikama?",
                     ["Ne znam algoritam", "Znam algoritam i kapacitet", "Sam biram model"],
                     horizontal=True, key=f"{kljuc}_nacin")
    if nacin == "Ne znam algoritam":
        opis = " i ".join(f"{m} ({s.naziv_postavke(p)})" for m, p in AUTO_KLJUCEVI)
        st.caption(f"Koristi se: {opis}. Prosječna tačnost na testnom skupu za sva četiri načina skrivanja: "
                   f"**{pct(tacnost_izbora("auto"))}**.")
        return "auto", None
    k1, k2, k3 = st.columns(3)
    alg = k1.selectbox("Algoritam", ["WOW", "S-UNIWARD"], key=f"{kljuc}_alg")
    bpp = k2.selectbox("Kapacitet ugradnje", ["0.4", "0.2"], format_func=lambda v: v.replace(".", ",") + " bpp",
                       key=f"{kljuc}_bpp")
    post = f"{alg} {bpp}"
    if nacin == "Sam biram model":
        izbor = (k3.selectbox("Model", s.VRSTE, key=f"{kljuc}_model"), post)
    else:
        izbor = najbolji_izbor(post)
    naj = najbolji_izbor(post)
    st.caption(f"Koristi se: {naziv_izbora(izbor)}. Tačnost na testnom skupu za {s.naziv_postavke(post)}: "
               f"**{pct(tacnost_izbora(izbor, post))}**" +
               (f". Za ovu postavku bolja opcija je {naziv_izbora(naj)}." if izbor != naj else ", najbolje što imamo za ovu postavku."))
    return izbor, post


# ------------------------------------------------------------------ prikaz jedne slike
def presuda(p, prag, pouzdano=True):
    stego = p >= prag
    boja, tamna, pozadina = (STEGO, "#a83f0b", "#fff0e7") if stego else (COVER, "#1558a8", "#e8f2fe")
    naslov = "Vjerovatno sadrži skrivenu poruku" if stego else "Nije pronađen trag skrivene poruke"
    st.html(f"""<div style="border:1px solid {boja};border-left:8px solid {boja};background:{pozadina};padding:18px 24px;
      border-radius:14px;display:flex;gap:28px;align-items:center">
      <div style="text-align:center;min-width:130px"><div style="font-size:2.5rem;font-weight:700;color:{tamna};line-height:1.1">
        {pct(p)}</div><div style="font-size:.82rem;color:#55546b">vjerovatnoća poruke</div></div>
      <div style="flex:1"><div style="font-size:1.4rem;font-weight:650;color:{tamna}">{naslov}</div>
      <div style="margin-top:4px">Klasa: <b>{'stego' if stego else 'cover'}</b>, sigurnost odluke:
      <b>{jacina(p, prag) if pouzdano else 'nepouzdano, vidi upozorenja'}</b></div>
      <div style="position:relative;background:#fff;border:1px solid #d9daf0;height:12px;border-radius:6px;margin-top:12px">
        <div style="width:{p * 100:.1f}%;background:{boja};height:10px;border-radius:5px"></div>
        <div style="position:absolute;left:{prag * 100:.0f}%;top:-5px;width:2px;height:20px;background:#1c1a3a"></div>
      </div><div style="font-size:.8rem;color:#55546b;margin-top:8px">Crta označava prag odluke ({pct(prag, 0)}).</div></div></div>""")


def rezidual_slika(img, filter_):
    r = np.abs(s.rezidual(img, filter_))
    r = (np.clip(r / max(np.percentile(r, 99), 1e-6), 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(r, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def opis_modela(izbor):
    if izbor == "auto":
        return " + ".join(f"{m} ({s.naziv_postavke(p)})" for m, p in AUTO_KLJUCEVI)
    return naziv_izbora(izbor)


def detalji(pr, p, prag, izbor, post, kljuc, stvarno=None):
    presuda(p, prag, not pr.upozorenja)
    for u in pr.upozorenja:
        st.warning(u)
    e, grupa = s.tekstura(pr.slika, KAL)
    t = tacnost_izbora(izbor, post, grupa)
    if not pr.izmijenjena and not pr.upozorenja:
        st.info(f"Slika ima **{grupa[:-1]}u teksturu**. Na testnim slikama sa takvom teksturom ovaj izbor modela bio je "
                f"tačan u **{pct(t)}** slučajeva." + (" To je blizu pogađanja, pa rezultat uzmite sa rezervom."
                                                     if t < 0.6 else ""))
    osnova = pr.ime.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    k1, k2, k3 = st.columns(3)
    k1.image(pr.original, "Učitana slika", width="stretch")
    k2.image(pr.slika, "Ulaz u model: grayscale, 256×256", width="stretch")
    f = st.session_state.get(f"{kljuc}_filter", "KV 5×5")
    k3.image(rezidual_slika(pr.slika, f), f"SRM rezidual, filter {f} (svjetlije = veći rezidual)", width="stretch")
    k3.selectbox("SRM filter", list(s.SRM_FILTERI)[::-1], key=f"{kljuc}_filter")
    with k1:
        st.markdown("**Priprema slike**")
        for korak, opis, _ in pr.koraci:
            st.markdown(f"- {korak}: {opis}")
        st.markdown(f"- Energija reziduala: {dec(e, 2)} ({grupa} tekstura)")
    with k2:
        st.download_button("Preuzmi pripremljenu sliku (PNG)", s.u_png(pr.slika),
                           f"{osnova}_256.png", key=f"{kljuc}_dl")
        st.download_button("Preuzmi izvještaj (PDF)", lambda: izvjestaj.jedna_slika(
            pr, rezidual_slika(pr.slika, f), f, p, prag, "nepouzdano, vidi upozorenja" if pr.upozorenja else jacina(p, prag), opis_modela(izbor),
            f"{pct(t)} na slikama sa istom teksturom" + (" (ne važi za ovu sliku, vidi upozorenja)" if pr.upozorenja else ""),
            f"{grupa} (energija reziduala {dec(e, 2)})", stvarno),
            f"izvjestaj_{osnova}.pdf", "application/pdf", type="primary", on_click="ignore", key=f"{kljuc}_pdf")
    if st.toggle("Uporedi svih 12 modela na ovoj slici", key=f"{kljuc}_svi"):
        svi_modeli(s.Predikcija([pr.slika]))


def svi_modeli(pred1):
    with st.spinner("Pokrećem sve modele..."):
        red = [{"model": m, **{s.naziv_postavke(p): float(s.vjerovatnoca_modela(pred1, (m, p), KAL)[0]) * 100
                               for p in s.POSTAVKE}} for m in s.VRSTE]
    t = pd.DataFrame(red)
    kol = list(t.columns[1:])
    za = int((t[kol] >= 50).sum().sum())
    st.markdown(f"**{za} od 12 modela** kaže stego. Vrijednosti su vjerovatnoće skrivene poruke (%); kolona je postavka "
                "na kojoj je model treniran.")
    st.dataframe(t.style.format({k: lambda v: f"{v:.1f}".replace(".", ",") for k in kol})
                 .map(lambda v: f"background-color:{'#fde3d5' if v >= 50 else '#dceafb'};color:#191919", subset=kol),
                 hide_index=True, width="stretch")
    st.caption("Narandžasto: stego, plavo: cover. Modeli za 0,4 bpp često ne primijete poruku od 0,2 bpp, pa neslaganje "
               "između kolona ne znači grešku.")


# ------------------------------------------------------------------ stranica 1: provjera slika
def skupi_ulaz(fajlovi):
    """Razvrstava uploadane fajlove na slike i tabele sa odgovorima; otvara ZIP arhive."""
    slike, tabele, greske = [], [], []
    for f in fajlovi:
        ime, b = f.name, f.getvalue()
        ext = ime.lower().rsplit(".", 1)[-1]
        if ext == "zip":
            try:
                a, c = s.procitaj_zip(b)
                slike += a
                tabele += c
            except Exception as e:
                greske.append(f"{ime}: {e}")
        elif ext in s.EKSTENZIJE:
            slike.append((ime, b))
        else:
            tabele.append((ime, b))
    return slike, tabele, greske


def primjeri():
    d = s.KORIJEN / "primjeri"
    return [(p.name, p.read_bytes()) for p in sorted(d.glob("*.pgm"))], [("odgovori.csv", (d / "odgovori.csv").read_bytes())], []


def pripremi_sve(potpis, ulaz, nacin):
    """Priprema se radi jednom po skupu fajlova; rezultat ostaje u sesiji."""
    if st.session_state.get("potpis") == potpis:
        return
    slike, tabele, greske = ulaz()
    pr, traka = [], st.progress(0.0, "Pripremam slike...")
    for i, (ime, b) in enumerate(slike):
        try:
            pr.append(s.pripremi(b, ime, nacin))
        except ValueError as e:
            greske.append(str(e))
        traka.progress((i + 1) / len(slike), "Pripremam slike...")
    traka.empty()
    st.session_state.update(potpis=potpis, pr=pr, tabele=tabele, greske=greske,
                            pred=s.Predikcija([x.slika for x in pr]) if pr else None)


def oznake(pr, tabele):
    """Tačni odgovori iz tabele, a ako je nema, iz naziva foldera u ZIP-u."""
    imena = [x.ime for x in pr]
    for ime, b in tabele:
        try:
            odg, poruke = s.procitaj_odgovore(b, ime)
        except Exception as e:
            st.error(f"{ime}: {e}")
            continue
        for p in poruke:
            st.warning(f"{ime}: {p}")
        y, visak = s.spoji_odgovore(imena, odg)
        n = sum(v is not None for v in y)
        if n == 0:
            st.error(f"{ime}: nijedan naziv se ne poklapa sa učitanim slikama.")
            continue
        st.success(f"Tačni odgovori iz fajla {ime} prepoznati za {n} od {len(imena)} slika" +
                   (f" ({visak} redova nema odgovarajuću sliku)." if visak else "."))
        return y
    y = [s.klasa_iz_putanje(i) for i in imena]
    if any(v is not None for v in y):
        st.success(f"Tačni odgovori pročitani iz naziva foldera (cover / stego) za {sum(v is not None for v in y)} slika.")
        return y
    return None


def koraci():
    for k, (n, boja, naslov, opis) in zip(st.columns(3), [
            (1, "#4b3bc4", "Učitajte slike", "Jedna slika, više slika ili ZIP. Po želji dodajte CSV sa tačnim odgovorima."),
            (2, "#257de0", "Priprema je automatska", "Slike u boji se pretvaraju u grayscale, a veće se smanjuju na 256×256."),
            (3, "#c94f12", "Pogledajte rezultat", "Odluka, vjerovatnoća i SRM rezidual za sliku, a uz odgovore i tačnost sa grafovima.")]):
        k.html(f'<div class="korak"><span style="background:{boja}">{n}</span><br><b>{naslov}</b><br>{opis}</div>')


def stranica_provjera():
    zaglavlje("Provjera slika", "Učitajte jednu ili više slika i provjerite da li sadrže skrivenu poruku. Uz slike možete dodati i tabelu sa "
             "tačnim odgovorima, pa aplikacija sama računa tačnost.")
    k1, k2 = st.columns([3, 2], gap="medium")
    with k1.container(key="kartica_ulaz", height="stretch"):
        fajlovi = st.file_uploader("Slike, ZIP arhiva i (po želji) CSV/XLSX sa odgovorima", accept_multiple_files=True,
                                   type=[*s.EKSTENZIJE, "zip", "csv", "tsv", "txt", "xlsx"])
        if not fajlovi:
            if st.button("Isprobaj na 40 primjera iz testnog skupa", type="primary"):
                st.session_state["primjeri"] = True
        else:
            st.session_state["primjeri"] = False
    with k2.container(key="kartica_izbor", height="stretch"):
        izbor, post = izbor_modela("provjera")
        with st.expander("Dodatne postavke"):
            nacin = st.radio("Slike veće od 256×256", ["smanji", "isjecak"],
                             format_func={"smanji": "Smanji na 256×256 (kao u projektu)",
                                          "isjecak": "Uzmi centralni isječak 256×256"}.get)
            prag = st.slider("Prag odluke (%)", 5, 95, 50, 5,
                             help="Veći prag daje manje lažnih alarma, ali i više propuštenih stego slika.") / 100
        with st.expander("Kako treba izgledati tabela sa odgovorima?"):
            st.markdown("Dvije kolone: **naziv slike** i **oznaka**. Oznaka može biti cover/stego, 0/1 ili ne/da. Separator "
                        "i redoslijed kolona prepoznaju se sami. Umjesto tabele može se učitati ZIP sa folderima "
                        "`cover` i `stego`.")
            st.code("fajl,klasa\n1.pgm,cover\n2.pgm,stego", language=None)
    if fajlovi:
        potpis = (nacin, *(f.file_id for f in fajlovi))
        pripremi_sve(potpis, lambda: skupi_ulaz(fajlovi), nacin)
    elif st.session_state.get("primjeri"):
        pripremi_sve((nacin, "primjeri"), primjeri, nacin)
    else:
        koraci()
        return
    ss = st.session_state
    for g in ss.greske:
        st.error(g)
    if not ss.pr:
        st.info("Nema učitanih slika. Tabela sa odgovorima koristi se zajedno sa slikama.")
        return
    p = vjerovatnoce(ss.pred, izbor)
    y = oznake(ss.pr, ss.tabele)
    if len(ss.pr) == 1:
        if y and y[0] is not None:
            tacno = (p[0] >= prag) == bool(y[0])
            st.write(f"Tačan odgovor: **{'stego' if y[0] else 'cover'}**, model je {'pogodio' if tacno else 'pogriješio'}.")
        detalji(ss.pr[0], float(p[0]), prag, izbor, post, "jedna", y[0] if y else None)
        return
    vise_slika(ss.pr, p, y, prag, izbor, post)


def vise_slika(pr, p, y, prag, izbor, post):
    t = pd.DataFrame({"slika": [x.ime for x in pr], "vjerovatnoća stego (%)": np.round(p * 100, 1),
                      "rezultat": np.where(p >= prag, "stego", "cover"),
                      "sigurnost": ["nepouzdano" if x.upozorenja else jacina(v, prag) for x, v in zip(pr, p)],
                      "tekstura": [s.tekstura(x.slika, KAL)[1] for x in pr],
                      "napomena": ["; ".join(o for o, u in [("izmijenjena pri pripremi", x.izmijenjena),
                                                            ("vidi upozorenja", bool(x.upozorenja))] if u) for x in pr]})
    if y:
        t.insert(3, "tačan odgovor", [{1: "stego", 0: "cover"}.get(v, "") for v in y])
        t.insert(4, "ocjena", ["" if v is None else "tačno" if (q >= prag) == bool(v) else "netačno" for v, q in zip(y, p)])
    n_up = sum(bool(x.upozorenja) for x in pr)
    if n_up:
        st.warning(f"{n_up} od {len(pr)} slika ima upozorenje (kompresija, boja ili promjena dimenzija), pa je njihov "
                   "rezultat manje pouzdan. Razlog je naveden u detaljima slike.")
    if y:
        ima = np.array([v is not None for v in y])
        evaluacija(np.array([v for v in y if v is not None]), p[ima], prag, t[ima])
    else:
        a, b, c = st.columns(3)
        a.metric("Slika", len(pr))
        b.metric("Stego", int((p >= prag).sum()))
        c.metric("Cover", int((p < prag).sum()))
        st.markdown("**Raspodjela vjerovatnoća**")
        histogram(p, None, prag)
    st.subheader("Rezultat po slici")
    st.caption("Kliknite na red da vidite detalje slike.")
    odabir = st.dataframe(t.style.map(oboji_ocjenu, subset=["ocjena"]) if y else t, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                          column_config={"vjerovatnoća stego (%)": st.column_config.ProgressColumn(
                              min_value=0, max_value=100, format="%.1f")}, key="tabela")
    with st.container(horizontal=True):
        st.download_button("Preuzmi izvještaj (PDF)", lambda: izvjestaj.vise_slika(
            t, p, y, prag, s.metrike([v for v in y if v is not None], p[[v is not None for v in y]], prag) if y else None, opis_modela(izbor)),
            "izvjestaj.pdf", "application/pdf", type="primary", on_click="ignore")
        st.download_button("Preuzmi rezultate (CSV)", t.to_csv(index=False).encode("utf-8-sig"), "rezultati.csv", "text/csv", on_click="ignore")
    red = odabir.selection.rows
    if red and red[0] < len(pr):
        i = red[0]
        st.subheader(pr[i].ime)
        detalji(pr[i], float(p[i]), prag, izbor, post, "vise", y[i] if y else None)


def histogram(p, y, prag):
    ivice = np.linspace(0, 1, 21)
    red = []
    for klasa, v in ([("sve", p)] if y is None else [("cover", p[y == 0]), ("stego", p[y == 1])]):
        for a, n in zip(ivice[:-1], np.histogram(v, ivice)[0]):
            red.append({"klasa": klasa, "od": a * 100, "do": (a + .05) * 100, "broj slika": int(n)})
    d = pd.DataFrame(red)
    x = alt.X("od:Q", title="vjerovatnoća stego (%)", scale=alt.Scale(domain=[0, 100]), axis=os_x())
    opis = [alt.Tooltip("od:Q", title="od (%)", format=".0f"), alt.Tooltip("do:Q", title="do (%)", format=".0f"), "broj slika:Q"]
    b = alt.Chart(d)
    if y is None:
        st_ = b.mark_bar(color="#6a4ce2", binSpacing=2).encode(x=x, x2="do:Q", y2=alt.datum(0), y=alt.Y("broj slika:Q", axis=os_y(tickMinStep=1)), tooltip=opis)
    else:
        st_ = b.mark_bar(opacity=.6, binSpacing=2).encode(x=x, x2="do:Q", y2=alt.datum(0), y=alt.Y("broj slika:Q", stack=None, axis=os_y(tickMinStep=1)),
                                                         color=KLASA_BOJA, tooltip=["klasa:N", *opis])
    crta = alt.Chart(pd.DataFrame({"x": [prag * 100]})).mark_rule(color="#191919", strokeDash=[4, 4]).encode(x="x:Q")
    graf(st_ + crta)


def evaluacija(y, p, prag, t):
    m = s.metrike(y, p, prag)
    st.subheader(f"Tačnost na {m['n']} slika sa poznatim odgovorom")
    k = st.columns(6)
    k[0].metric("Tačnost", pct(m["tačnost"]), help="Udio tačno klasifikovanih slika")
    k[1].metric("Preciznost", pct(m["preciznost"]), help="Koliko označenih slika zaista sadrži poruku")
    k[2].metric("Odziv", pct(m["odziv"]), help="Koliko stego slika je otkriveno")
    k[3].metric("Specifičnost", pct(m["specifičnost"]), help="Koliko čistih slika je ispravno prepoznato")
    k[4].metric("F1-mjera", pct(m["F1"]))
    k[5].metric("ROC-AUC", dec(m["ROC-AUC"]), help="0,5 je pogađanje, 1 je savršeno razdvajanje")
    lo, hi = m["CI"]
    tekst = f"95 % interval pouzdanosti za tačnost: {pct(lo)} do {pct(hi)}."
    if m["P_E"] is not None:
        tekst += f" Vjerovatnoća greške P_E: {dec(m['P_E'])}."
    else:
        tekst += " Sve slike su iste klase, pa se ROC-AUC i P_E ne mogu izračunati."
    if m["n"] < 100:
        tekst += " Uzorak je mali, pa su vrijednosti okvirne."
    st.caption(tekst)

    a, b, c = st.columns(3, gap="small")
    with a.container(key="kartica_matrica", height="stretch"):
        st.markdown("**Matrica konfuzije**")
        d = pd.DataFrame([("cover", "cover", m["TN"]), ("cover", "stego", m["FP"]),
                          ("stego", "cover", m["FN"]), ("stego", "stego", m["TP"])], columns=["stvarno", "predviđeno", "broj"])
        d["udio"] = d.broj / d.groupby("stvarno").broj.transform("sum").clip(lower=1)
        d["tekst"] = [f"{n} ({pct(u, 0)})" for n, u in zip(d.broj, d.udio)]
        o = alt.Chart(d).encode(x=alt.X("predviđeno:N", axis=os_x(orient="top", labelAngle=0, domain=False, ticks=False)),
                                y=alt.Y("stvarno:N", axis=os_y()))
        graf(o.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.Color("udio:Q", scale=alt.Scale(domain=[0, 1], range=["#eef5fd", "#1a5fb0"]), legend=None),
            tooltip=["stvarno", "predviđeno", "broj", alt.Tooltip("udio:Q", format=".1%")]) +
            o.mark_text(fontSize=16).encode(text="tekst:N", color=alt.condition("datum.udio > 0.55", alt.value("white"), alt.value("#191919"))))
    with b.container(key="kartica_roc", height="stretch"):
        st.markdown("**ROC kriva**")
        if m["roc"]:
            f, r = m["roc"]
            d = pd.DataFrame({"lažni alarmi (%)": f * 100, "otkrivene stego (%)": r * 100, "i": range(len(f))})
            osn = alt.Chart(d).encode(x=alt.X("lažni alarmi (%):Q", axis=os_x()), y=alt.Y("otkrivene stego (%):Q", axis=os_y()), order="i:Q")
            tacka = pd.DataFrame({"lažni alarmi (%)": [(1 - m["specifičnost"]) * 100], "otkrivene stego (%)": [m["odziv"] * 100], "opis": ["trenutni prag"]})
            graf(alt.Chart(pd.DataFrame({"x": [0, 100], "y": [0, 100]})).mark_line(color="#b5b5b5", strokeDash=[4, 4]).encode(x=alt.X("x:Q", title="lažni alarmi (%)"), y=alt.Y("y:Q", title="otkrivene stego (%)")) +
                 osn.mark_line(color="#6a4ce2", strokeWidth=2) +
                 osn.mark_point(size=120, opacity=0).encode(tooltip=[alt.Tooltip("lažni alarmi (%):Q", format=".1f"), alt.Tooltip("otkrivene stego (%):Q", format=".1f")]) +
                 alt.Chart(tacka).mark_point(size=90, filled=True, color="#191919").encode(
                     x="lažni alarmi (%):Q", y="otkrivene stego (%):Q",
                     tooltip=["opis", alt.Tooltip("lažni alarmi (%):Q", format=".1f"), alt.Tooltip("otkrivene stego (%):Q", format=".1f")]))
            st.caption("Crna tačka je trenutni prag, isprekidana linija je pogađanje.")
        else:
            st.info("Za ROC krivu potrebne su i cover i stego slike.")
    with c.container(key="kartica_hist", height="stretch"):
        st.markdown("**Vjerovatnoće po klasi**")
        histogram(p, y, prag)
        st.caption("Što se boje manje preklapaju, model bolje razdvaja klase.")
    g = t.assign(ok=t.ocjena == "tačno").groupby("tekstura").ok.agg(["mean", "size"]).reindex(["niska", "srednja", "visoka"]).dropna()
    st.markdown("**Tačnost po teksturi slike:** " + ", ".join(f"{i} {pct(r['mean'])} ({int(r['size'])} slika)" for i, r in g.iterrows()))

    if st.toggle("Uporedi sve modele na ovim slikama", key="poredi_batch"):
        pred, ima = st.session_state.pred, t.index.values
        red = [{"model": "Kombinacija (nepoznat algoritam)", "treniran na": "-", **_red(y, vjerovatnoce(pred, "auto")[ima])}]
        traka = st.progress(0.0, "Pokrećem sve modele...")
        for i, kk in enumerate(s.FAJLOVI):
            red.append({"model": kk[0], "treniran na": s.naziv_postavke(kk[1]), **_red(y, s.vjerovatnoca_modela(pred, kk, KAL)[ima])})
            traka.progress((i + 1) / len(s.FAJLOVI), "Pokrećem sve modele...")
        traka.empty()
        st.dataframe(pd.DataFrame(red).sort_values("tačnost (%)", ascending=False), hide_index=True, width="stretch", height="content")
        st.caption("Prag je 50 % za sve modele. Na malom broju slika razlika od nekoliko procenata nije značajna.")


def _red(y, p):
    m = s.metrike(y, p)
    f = lambda v: None if v is None else round(v * 100, 1)
    return {"tačnost (%)": f(m["tačnost"]), "odziv (%)": f(m["odziv"]), "specifičnost (%)": f(m["specifičnost"]),
            "ROC-AUC": None if m["ROC-AUC"] is None else round(m["ROC-AUC"], 3)}


# ------------------------------------------------------------------ stranica 2: demonstracija
@st.cache_data(show_spinner="Ugrađujem poruku...")
def ugradi(img, post, seed):
    return s.ugradi(img, post, seed)


def stranica_demo():
    zaglavlje("Demonstracija", "U čistu sliku sakrijte nasumičnu poruku istim algoritmom kojim je pravljen naš skup, pa pogledajte šta se "
             "promijenilo i da li modeli to otkrivaju.")
    k1, k2 = st.columns([2, 3], gap="medium")
    with k1.container(key="kartica_demo1", height="stretch"):
        odg = pd.read_csv(s.KORIJEN / "primjeri" / "odgovori.csv")
        f = st.file_uploader("Vaša slika (ili izaberite primjer ispod)", type=list(s.EKSTENZIJE))
        ime = st.selectbox("Primjer iz testnog skupa", odg[odg.klasa == "cover"].fajl, disabled=f is not None)
    with k2.container(key="kartica_demo2", height="stretch"):
        a, b, c = st.columns(3)
        alg = a.selectbox("Algoritam", ["WOW", "S-UNIWARD"])
        bpp = b.selectbox("Kapacitet ugradnje", ["0.4", "0.2"], format_func=lambda v: v.replace(".", ",") + " bpp")
        obr = c.selectbox("Obrada nakon skrivanja", ["bez obrade", "JPEG 95", "JPEG 75", "Gaussov šum σ=1"])
        seed = st.number_input("Seed (druga vrijednost daje drugu poruku)", 1, 10_000, 1)
    post = f"{alg} {bpp}"
    try:
        pr = s.pripremi(f.getvalue() if f else (s.KORIJEN / "primjeri" / ime).read_bytes(), f.name if f else ime)
    except ValueError as e:
        st.error(str(e))
        return
    try:
        stego = ugradi(pr.slika, post, int(seed))
    except ImportError:
        st.error("Za ovu stranicu potrebna je biblioteka conseal: pip install conseal")
        return
    razl = stego.astype(int) - pr.slika
    mapa = np.full((*razl.shape, 3), 255, np.uint8)
    mapa[razl > 0], mapa[razl < 0] = (244, 114, 48), (37, 125, 224)
    k = st.columns(3)
    k[0].image(pr.slika, "Čista slika (cover)", width="stretch")
    k[1].image(stego, f"Slika sa porukom (stego, {s.naziv_postavke(post)})", width="stretch")
    k[2].image(mapa, "Promijenjeni pikseli (narandžasto +1, plavo -1)", width="stretch")
    k[1].download_button("Preuzmi stego sliku (PNG)", s.u_png(stego), "stego.png")
    k[0].download_button("Preuzmi čistu sliku (PNG)", s.u_png(pr.slika), "cover.png")
    k[2].markdown(f"Promijenjeno je **{pct((razl != 0).mean())}** piksela, svaki za najviše 1 od 255 nivoa. Promjene su "
                  "uglavnom u teksturi i na rubovima, gdje ih je najteže primijetiti.")
    st.subheader("Šta kažu modeli?")
    pred = s.Predikcija([s.obradi(pr.slika, obr, 1), s.obradi(stego, obr, 2)])
    red = []
    for n, izb in [(naziv_izbora("auto").capitalize().replace("yedroudj-net", "Yedroudj-Net").replace("srm + svm", "SRM + SVM"), "auto")] + \
                  [(naziv_izbora((m, post)), (m, post)) for m in s.VRSTE]:
        q = vjerovatnoce(pred, izb)
        znak = lambda v, kl: f"{'stego' if v >= .5 else 'cover'} ({pct(v)}), {'tačno' if (v >= .5) == kl else 'netačno'}"
        red.append({"model": n, "čista slika": znak(q[0], False), "slika sa porukom": znak(q[1], True),
                    "testna tačnost modela": pct(tacnost_izbora(izb, post))})
    st.dataframe(pd.DataFrame(red).style.map(oboji_ocjenu), hide_index=True, width="stretch")
    st.caption("U zagradi je vjerovatnoća skrivene poruke.")
    if obr != "bez obrade":
        st.warning("Obrada se primjenjuje na obje slike. U LV8 su nakon ove obrade svi modeli pali na oko 50 %: i JPEG i šum "
                   "prekriju promjene od ±1, pa odluka više ne zavisi od poruke.")
    _, grupa = s.tekstura(pr.slika, KAL)
    st.caption(f"Slika ima {grupa[:-1]}u teksturu. Na takvim testnim slikama najbolja opcija ima tačnost {pct(tacnost_izbora(najbolji_izbor(post), post, grupa))}. "
               "Ugradnja je simulirana (biblioteka conseal) i ne sadrži čitljivu poruku.")


# ------------------------------------------------------------------ stranica 3: rezultati modela
def stranica_rezultati():
    zaglavlje("Rezultati modela", "Rezultati iz LV8 na testnom skupu: 1.999 cover i 1.999 stego slika po postavci, koje modeli nisu vidjeli pri "
             "treniranju.")
    t = tabela("test_metrike")
    t = t[t.model.isin(BOJE_MODELA)].copy()
    t["postavka"] = t.postavka.map(s.naziv_postavke)
    red = [s.naziv_postavke(p) for p in s.POSTAVKE]
    for c in ("tačnost", "CI95_od", "CI95_do"):
        t[c] = t[c] * 100
    kart = st.container(key="kartica_tacnost")
    kart.subheader("Tačnost po postavci")
    boja = alt.Color("model:N", title=None, scale=alt.Scale(domain=list(BOJE_MODELA), range=list(BOJE_MODELA.values())), legend=alt.Legend(orient="top"))
    o = alt.Chart(t).encode(x=alt.X("postavka:N", sort=red, title=None, axis=os_x(labelAngle=0)), xOffset=alt.XOffset("model:N", sort=list(BOJE_MODELA)))
    t["oznaka"] = [f"{v:.1f}".replace(".", ",") for v in t["tačnost"]]
    with kart:
      graf(o.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        y=alt.Y("tačnost:Q", title="tačnost (%)", scale=alt.Scale(domain=[0, 100]), axis=os_y()), color=boja,
        tooltip=["model", "postavka", alt.Tooltip("tačnost:Q", format=".2f"), alt.Tooltip("CI95_od:Q", title="95 % od", format=".1f"), alt.Tooltip("CI95_do:Q", title="95 % do", format=".1f")]) +
        o.mark_text(dy=-7, color="#191919", fontSize=11).encode(y="tačnost:Q", text="oznaka:N") +
        alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(color="#191919", strokeDash=[4, 4]).encode(y="y:Q"), 320)
    st.caption("Isprekidana linija je pogađanje (50 %). EfficientNet-B0 nije naučio zadatak, pa se u aplikaciji ne koristi za provjeru.")

    st.subheader("Koji model se kada koristi")
    u = [{"situacija": f"Poznato: {s.naziv_postavke(p)}", "model": naziv_izbora(najbolji_izbor(p)), "testna tačnost": pct(tacnost_izbora(najbolji_izbor(p), p), 2)} for p in s.POSTAVKE]
    u.append({"situacija": "Algoritam nepoznat", "model": " + ".join(f"{m} ({s.naziv_postavke(p)})" for m, p in AUTO_KLJUCEVI),
              "testna tačnost": f"{pct(tacnost_izbora("auto"), 2)} (prosjek 4 postavke)"})
    st.dataframe(pd.DataFrame(u), hide_index=True, width="stretch")
    st.caption("Izbor je napravljen po tačnosti na validacijskom skupu. Kombinacija je nova u odnosu na LV8: sabira izlaze oba modela, a "
               "težine su naučene na validacijskom skupu. Njena testna tačnost po postavkama: " +
               ", ".join(f"{s.naziv_postavke(p)} {pct(v['tačnost'])}" for p, v in KAL["auto"]["test"].items()) + ".")

    a, b = st.columns(2, gap="small")
    with a.container(key="kartica_prenos", height="stretch"):
        st.subheader("Prenos na drugu postavku")
        g = tabela("generalizacija")
        m = st.selectbox("Model", s.VRSTE)
        g = g[g.model == m].copy()
        g["tačnost (%)"] = g["tačnost"] * 100
        g["oznaka"] = [f"{v:.1f}".replace(".", ",") for v in g["tačnost (%)"]]
        for c in ("trenirano_na", "testirano_na"):
            g[c] = g[c].map(s.naziv_postavke)
        o = alt.Chart(g).encode(x=alt.X("testirano_na:N", sort=red, title="testirano na", axis=os_x(labelAngle=0, labelOverlap=False, labelFontSize=9, domain=False, ticks=False)),
                                y=alt.Y("trenirano_na:N", sort=red, title="trenirano na", axis=os_y()))
        graf(o.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.Color("tačnost (%):Q", scale=alt.Scale(domain=[50, 82], range=["#eef5fd", "#1a5fb0"]), legend=None),
            tooltip=["trenirano_na", "testirano_na", alt.Tooltip("tačnost (%):Q", format=".2f")]) +
            o.mark_text(fontSize=14).encode(text="oznaka:N", color=alt.condition("datum['tačnost (%)'] > 68", alt.value("white"), alt.value("#191919"))), 300)
        st.caption("Modeli trenirani na 0,2 bpp prepoznaju i 0,4 bpp, a obrnuto slabije.")
    with b.container(key="kartica_tekstura", height="stretch"):
        st.subheader("Uticaj teksture i obrade")
        p = st.selectbox("Postavka", s.POSTAVKE, format_func=s.naziv_postavke)
        x = tabela("tacnost_po_teksturi")
        x = x[(x.postavka == p) & x.model.isin(s.VRSTE)].pivot(index="model", columns="tekstura", values="tačnost")
        x = x.reindex(index=s.VRSTE, columns=["niska", "srednja", "visoka"])
        st.markdown("Tačnost po teksturi slike")
        st.dataframe(x.map(lambda v: pct(v)), width="stretch")
        if p.endswith("0.4"):
            r = tabela("robusnost")
            r = r[(r.postavka == p) & r.model.isin(s.VRSTE)]
            st.markdown("Tačnost nakon naknadne obrade slike")
            st.dataframe(r.pivot(index="model", columns="transformacija", values="tačnost")
                         .reindex(index=s.VRSTE, columns=r.transformacija.unique()).map(lambda v: pct(v)), width="stretch")
        else:
            st.caption("Robusnost na obradu ispitana je samo pri 0,4 bpp.")
    with st.expander("Sve metrike (tabela)"):
        st.dataframe(t[["model", "postavka", "tačnost", "P_E", "preciznost", "odziv", "specifičnost", "F1", "ROC-AUC"]].round(3), hide_index=True, width="stretch")
    st.subheader("Ograničenja")
    st.markdown("- Modeli su trenirani na nekompresovanim grayscale slikama 256×256 iz baze BOSSbase. Na slikama sa telefona, "
                "JPEG i slikama u boji tačnost može biti znatno manja.\n"
                "- Aplikacija otkriva samo prisustvo poruke. Ne čita poruku i ne procjenjuje njenu dužinu.\n"
                "- Vjerovatnoća pretpostavlja da je stego slika jednako česta kao cover, kao u našem skupu.")


st.navigation([st.Page(stranica_provjera, title="Provjera slika", icon=":material/search:", default=True),
               st.Page(stranica_demo, title="Demonstracija", icon=":material/visibility_off:", url_path="demo"),
               st.Page(stranica_rezultati, title="Rezultati modela", icon=":material/bar_chart:", url_path="rezultati")],
              position="top").run()
