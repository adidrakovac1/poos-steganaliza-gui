# Detekcija skrivenih poruka u slikama: grafički interfejs

Desktop aplikacija koja procjenjuje da li slika sadrži skrivenu poruku (steganografija, algoritmi WOW i S-UNIWARD).
Koristi modele koje smo trenirali u projektu: Yedroudj-Net, SRM + SVM i SRM + Random Forest.

Projekat iz predmeta Prepoznavanje oblika i obrada slike, tim Advokati.

## Šta je potrebno

- **Python 3.11, 3.12 ili 3.13** sa [python.org](https://www.python.org/downloads/). Na Windowsu pri instalaciji ostavite
  uključen **py launcher**.
- **Mac** sa Apple Silicon procesorom (M1 ili noviji) i macOS 14 ili noviji, ili **Windows 10/11** (64-bitni).
- Oko 2 GB slobodnog prostora i internet pri prvom pokretanju, radi preuzimanja biblioteka.
- Grafička kartica nije potrebna. Biblioteke i modele ne treba posebno preuzimati: biblioteke se instaliraju same, a istrenirani
  modeli su u folderu `modeli`.

## Pokretanje

**1. Preuzmite projekat:** na vrhu ove stranice kliknite **Code**, pa **Download ZIP**, i raspakujte ga. Može i preko gita (`git clone`).

**2. Pokrenite aplikaciju:**

### Mac

Otvorite Terminal, upišite `bash` i razmak, prevucite fajl `pokreni_mac.command` u prozor Terminala i pritisnite Enter.

Ako ste projekat preuzeli preko gita, dovoljan je i dvoklik na `pokreni_mac.command`.

### Windows

Dvoklik na `pokreni_windows.bat`. Ako se pojavi "Windows protected your PC", kliknite **More info**, pa **Run anyway**.
ZIP prvo raspakujte, jer pokretanje direktno iz njega ne radi.

Prvo pokretanje instalira biblioteke i traje nekoliko minuta, a poslije se aplikacija otvara za nekoliko sekundi. Otvara se u
vlastitom prozoru i radi lokalno: slike se ne šalju na internet.

### Ručno, ako skripte ne rade

U folderu projekta, na Macu:

```
python3 -m venv okruzenje
okruzenje/bin/python -m pip install -r requirements.txt
okruzenje/bin/python desktop.py
```

Na Windowsu:

```
py -m venv okruzenje
okruzenje\Scripts\python -m pip install -r requirements.txt
okruzenje\Scripts\python desktop.py
```

### Ako nešto ne radi

- **Prazan prozor na Windowsu:** instalirajte Microsoft Edge WebView2 Runtime (besplatno, sa Microsoftove stranice).
- **Aplikacija se ne otvara:** opis greške je u fajlu `.poos_gui.log` u korisničkom folderu.
- **Bez desktop prozora:** umjesto `desktop.py` pokrenite `-m streamlit run app.py`, pa se aplikacija otvara u browseru.

## Brza proba

Na stranici **Provjera slika** kliknite **Isprobaj na 40 primjera iz testnog skupa**. Iste slike su i u folderu `primjeri`, pa ih
možete učitati i ručno zajedno sa `odgovori.csv`.

## Šta aplikacija radi

1. **Provjera slika:** jedna slika, više slika ili ZIP. Svaka slika se pretvara u grayscale i smanjuje na 256×256 kao u LV5;
   slika koja je već takva ostaje ista do zadnjeg piksela. Prikazuju se odluka, vjerovatnoća i SRM rezidual.
   Ako se doda tabela sa tačnim odgovorima, računaju se tačnost, preciznost, odziv, specifičnost, F1, ROC-AUC, P_E,
   matrica konfuzije i ROC kriva. Rezultat se može preuzeti kao PDF izvještaj.
2. **Demonstracija:** u čistu sliku se simulirano ugradi poruka (WOW ili S-UNIWARD) i vidi se šta modeli otkriju.
3. **Rezultati modela:** pregled rezultata sa testnog skupa iz LV8.

## Tabela sa odgovorima

CSV, TSV, TXT ili XLSX sa nazivom slike i oznakom. Oznaka može biti `cover`/`stego`, `0`/`1` ili `ne`/`da`:

```
fajl,klasa
1.pgm,cover
2.pgm,stego
```

Umjesto tabele može se učitati ZIP sa folderima `cover` i `stego`. Gotov primjer je u folderu `primjeri`.

## Izbor modela

| Situacija | Model | Testna tačnost |
|---|---|---|
| WOW 0,4 bpp | Yedroudj-Net (run Y20) | 81,37 % |
| WOW 0,2 bpp | Yedroudj-Net (run YF_WOW_0.2) | 71,19 % |
| S-UNIWARD 0,4 bpp | kombinacija | 77,36 % |
| S-UNIWARD 0,2 bpp | kombinacija | 64,86 % |
| algoritam nepoznat | kombinacija | 73,25 % (prosjek sve četiri postavke) |

Kombinacija sabira izlaze dva modela, Yedroudj-Net (WOW 0,2) i SVM (S-UNIWARD 0,2). Izabrana je i podešena na validacijskom
skupu, a testni skup služio je samo za završno mjerenje (`razvoj/kalibracija.py`). Nova je u odnosu na izvještaj iz LV8, gdje
je najbolji model za S-UNIWARD bio SVM (73,24 % i 61,91 %).

EfficientNet-B0 se ne koristi jer je na testnom skupu na nivou pogađanja.

## Izvještaj i notebookovi

Cijeli projekat je opisan u izvještaju: [Seminarski_rad_Detekcija_skrivenih_poruka_u_slikama.pdf](izvjestaj_projekta/Seminarski_rad_Detekcija_skrivenih_poruka_u_slikama.pdf).

| Notebook | Sadržaj |
|---|---|
| [LV5_preprocesiranje](notebookovi/LV5_preprocesiranje_tim_advokati.ipynb) | učitavanje i preprocesiranje skupa podataka |
| [LV6_modeli](notebookovi/LV6_modeli_tim_advokati.ipynb) | opis modela |
| [LV7_klasicni_pristup](notebookovi/LV7_klasicni_pristup_tim_advokati.ipynb) | SRM karakteristike, SVM i Random Forest |
| [LV7_neuronske_mreze](notebookovi/LV7_neuronske_mreze_tim_advokati.ipynb) | eksperimenti sa neuronskim mrežama |
| [LV7_konacne_konfiguracije](notebookovi/LV7_konacne_konfiguracije_tim_advokati.ipynb) | treniranje konačnih konfiguracija |
| [LV8_evaluacija](notebookovi/LV8_evaluacija_tim_advokati.ipynb) | evaluacija i poređenje modela na testnom skupu |

Notebookovi nisu potrebni za rad aplikacije. Za ponovno pokretanje traže skup podataka, koji nije u ovom repozitoriju.

## Fajlovi

| Fajl | Sadržaj |
|---|---|
| `app.py` | interfejs (Streamlit) |
| `desktop.py` | desktop prozor u kojem se interfejs prikazuje |
| `steganaliza.py` | priprema slike, modeli, metrike, čitanje odgovora |
| `izvjestaj.py` | PDF izvještaj |
| `modeli/` | istrenirani modeli iz LV7 |
| `podaci/` | rezultati iz LV8 i kalibracija |
| `primjeri/` | 40 nasumičnih slika iz testnog skupa sa odgovorima |
| `notebookovi/` | preprocesiranje, treniranje i evaluacija modela (LV5-LV8) |
| `izvjestaj_projekta/` | izvještaj o projektu (PDF) |
| `razvoj/` | skripte za kalibraciju, primjere i testove (nisu potrebne za rad aplikacije) |

## Ograničenja

Modeli su trenirani na nekompresovanim grayscale slikama 256×256. JPEG, šum i promjena veličine nakon skrivanja brišu ili
prekrivaju trag poruke, pa tada rezultat nije pouzdan. Aplikacija ne čita poruku, nego samo procjenjuje da li postoji.
