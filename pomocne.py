"""Pomoćne funkcije za notebook `istanbul_cene_stanova.ipynb`.

Ovde je kod koji bi samo zatrpao notebook: sređivanje zapisa, ispis pregleda i
crtanje grafikona. Notebook ove funkcije poziva jednom linijom, na primer
`p.grafik_raspodele_cene(train_df["cena"])`.

U samom notebook-u namerno su ostavljeni koraci od kojih zavisi ispravnost postupka:
podela na trening i test skup, pravila za neispravne zapise i priprema u `Pipeline`-u.

Fajl ima devet delova:

1. izgled tabela i grafikona,
2. nazivi i grupe kolona,
3. sređivanje podataka (funkcije koje MENJAJU podatke),
4. pregledi i grafikoni (funkcije koje podatke samo PRIKAZUJU),
5. poređenje modela (unakrsna validacija i prikaz rezultata),
6. podešavanje hiperparametara (prikaz rezultata pretrage),
7. redukcija dimenzionalnosti (probe sa manjim brojem kolona i prikaz rezultata),
8. završna evaluacija (rezultat na test skupu i interval poverenja za razliku),
9. interpretacija i analiza grešaka (šta utiče na procenu i gde modeli greše).

Funkcije iz dela 3 svaki red obrađuju samo na osnovu vrednosti u tom redu ili po
fiksnom pravilu. Ništa ne računaju iz celog skupa (nema proseka, medijana ni
najčešćih vrednosti), pa ne mogu da izazovu curenje podataka.
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from IPython.display import display
from joblib import Parallel, cpu_count, delayed
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import cross_validate

# biblioteka shap pri uvozu upozori da nema traku napretka za Jupyter; to nema uticaja na rezultate
warnings.filterwarnings("ignore", message="IProgress not found")


# =============================================================================================
# 1. IZGLED TABELA I GRAFIKONA
# =============================================================================================

PLAVA, CRVENA, ZUTA = "#257de0", "#ec4647", "#f5a800"
NARANDZASTA, ZELENA = "#e8710a", "#1a9850"
TEKST, TEKST2, MREZA, OSA = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# izgled "kutija" na boxplot grafikonima
_KUTIJA = dict(boxprops=dict(facecolor="#cce3fd", edgecolor=PLAVA),
               medianprops=dict(color=TEKST, linewidth=1.5),
               whiskerprops=dict(color=PLAVA), capprops=dict(color=PLAVA))


def podesi_prikaz():
    """Podešava kako se prikazuju tabele (broj kolona, decimale) i grafikoni (boje, mreža, font)."""
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

    # jedna boja za jednu seriju, tanke linije mreže, bez suvišnih okvira
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": OSA, "axes.labelcolor": TEKST2,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "text.color": TEKST, "xtick.color": TEKST2, "ytick.color": TEKST2,
        "axes.grid": True, "grid.color": MREZA, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "figure.dpi": 110,
    })


# =============================================================================================
# 2. NAZIVI I GRUPE KOLONA
# =============================================================================================

# Nazivi koji se u fajlu ponavljaju (pandas ih sam pretvara u 'Elevator.1' itd.) dobijaju jasna
# imena. Ispravljena je i slovna greška u nazivu kolone sa datumom. Vrednosti se ne menjaju.
PREIMENUJ = {
    "Adrtisement Date": "Advertisement Date",
    "Balcony.1": "Balcony (interior)",
    "Elevator": "Elevator (interior)",
    "Elevator.1": "Elevator (building)",
    "Elevator.2": "Elevator (accessible)",
    "Park": "Park (accessible)",
    "Park.1": "Park (nearby)",
}

# Fizička svojstva stana: dva oglasa koja se poklapaju u svemu ovome smatramo istim stanom.
FIZICKE = ["District", "Neighborhood", "m² (Gross)", "m² (Net)", "Number of rooms", "Building Age",
           "Floor location", "Number of floors", "Heating", "Number of bathrooms"]

# Numerički atributi posle sređivanja (koriste se u analizi u odeljcima 3.5 - 3.7).
NUMERICKI = ["m² (Gross)", "odnos_neto_bruto", "sobe", "saloni", "starost", "sprat_broj",
             "spratnost", "kupatila", "relativni_sprat", "broj_opcija"]

# Atributi koje pravi funkcija sredi_kolone.
NOVE = ["sobe", "saloni", "starost", "sprat_broj", "sprat_tip", "spratnost", "kupatila",
        "relativni_sprat", "odnos_neto_bruto", "broj_opcija", "bez_opcija", "kvart"]


def grupe_kolona(df):
    """Deli kolone na 18 osnovnih i 160 da/ne opcija, a opcije na 8 grupa po odeljcima oglasa.

    Vraća: (osnovne kolone, rečnik grupa opcija, spisak svih opcija).
    Grupe su određene po položaju kolona u fajlu, jer su tako poređane u oglasu.
    """
    kolone = list(df.columns)
    osnovne = kolone[:18]
    grupe = {
        "fasada (strana sveta)": kolone[18:22],
        "unutrašnjost stana": kolone[22:78],
        "zgrada i dvorište": kolone[78:103],
        "prilagođeno osobama sa invaliditetom": kolone[103:115],
        "okolina (šta je u blizini)": kolone[115:137],
        "prevoz": kolone[137:157],
        "pogled": kolone[157:164],
        "tip stana": kolone[164:178],
    }
    opcije = [k for grupa in grupe.values() for k in grupa]
    return osnovne, grupe, opcije


# =============================================================================================
# 3. SREĐIVANJE PODATAKA  (funkcije koje menjaju podatke)
# =============================================================================================

def cena_u_broj(kolona):
    """Pretvara cenu iz teksta u broj: '620.000 TL' -> 620000.

    Tačka je separator hiljada, a 'TL' oznaka valute. Menja se samo format, ne vrednost.
    """
    tekst = kolona.astype(str).str.replace("TL", "", regex=False).str.replace(".", "", regex=False)
    return pd.to_numeric(tekst.str.strip(), errors="coerce")


def _datum_oglasa(df):
    return pd.to_datetime(df["Advertisement Date"], format="%d.%m.%Y", errors="coerce")


def ukloni_duplikate(df):
    """Uklanja ponovljene oglase: od oglasa sa istim fizičkim svojstvima ostaje najnoviji."""
    return (df.assign(_datum=_datum_oglasa(df))
              .sort_values("_datum", ascending=False, kind="stable")
              .drop_duplicates(subset=FIZICKE, keep="first")
              .drop(columns="_datum")
              .sort_index())


# Starost zgrade: tačne godine ostaju, a za raspon se uzima sredina.
STAROST = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5-10 between": 7.5, "11-15 between": 13,
           "16-20 between": 18, "21-25 between": 23, "26-30 between": 28, "31 and more than": 35}

# Sprat zapisan opisom -> broj sprata (suteren negativan, prizemlje 0, visoko prizemlje 0,5).
SPRAT_BROJ = {"Basement": -1, "Kot 1": -1, "Kot 2": -2, "Kot 3": -3, "Kot 4": -4,
              "Ground floor": 0, "Entrance floor": 0, "Garden Floor": 0, "High entrance": 0.5}

# Sprat zapisan opisom -> tip sprata (sve što nije ovde je 'običan sprat').
SPRAT_TIP = {"Basement": "suteren", "Kot 1": "suteren", "Kot 2": "suteren", "Kot 3": "suteren", "Kot 4": "suteren",
             "Ground floor": "prizemlje", "Entrance floor": "prizemlje", "Garden Floor": "prizemlje sa baštom",
             "High entrance": "visoko prizemlje", "Penthouse": "penthaus",
             "Villa type": "vila / poseban ulaz", "Private": "vila / poseban ulaz"}


def _tekst(kolona):
    # uklanja višak razmaka: '31  and more than' -> '31 and more than'
    return kolona.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


def _prvi_broj(kolona):
    # '30 and more than' -> 30 ; '6 and more than' -> 6 ; 'Absent' -> 0
    t = _tekst(kolona).replace({"Absent": "0"})
    return pd.to_numeric(t.str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")


def sredi_kolone(d, opcije):
    """Pretvara tekstualne zapise u brojeve i dodaje izvedene atribute (tabela u odeljku 3.4).

    Svaki red se obrađuje samo na osnovu vrednosti u tom redu, pa se ista funkcija bez
    rizika primenjuje i na trening i na test skup.
    """
    d = d.copy()

    # broj soba: '3+1' -> sobe=3, saloni=1
    sobe_tekst = _tekst(d["Number of rooms"])
    par = sobe_tekst.str.extract(r"(\d+(?:\.\d+)?)\s*\+\s*(\d+)")
    d["sobe"] = pd.to_numeric(par[0], errors="coerce")
    d["saloni"] = pd.to_numeric(par[1], errors="coerce")
    d.loc[sobe_tekst.str.startswith("10 and more"), "sobe"] = 10

    d["starost"] = _tekst(d["Building Age"]).map(STAROST)
    d["spratnost"] = _prvi_broj(d["Number of floors"])
    d["kupatila"] = _prvi_broj(d["Number of bathrooms"])

    # sprat: broj sprata + tip sprata; penthaus je na poslednjem spratu zgrade
    sprat_tekst = _tekst(d["Floor location"])
    sprat = pd.to_numeric(sprat_tekst, errors="coerce")
    sprat = sprat.fillna(sprat_tekst.map(SPRAT_BROJ))
    sprat = sprat.mask(sprat_tekst == "30 and more than", 30)
    sprat = sprat.mask(sprat_tekst == "Penthouse", d["spratnost"])
    d["sprat_broj"] = sprat
    d["sprat_tip"] = sprat_tekst.map(SPRAT_TIP).fillna("običan sprat")
    d["relativni_sprat"] = (d["sprat_broj"] / d["spratnost"]).clip(0, 1)

    # neto / bruto; nemoguće vrednosti (veće od 1 ili manje od 0,4) postaju nedostajuće
    odnos = d["m² (Net)"] / d["m² (Gross)"]
    d["odnos_neto_bruto"] = odnos.where((odnos <= 1) & (odnos >= 0.4))

    d["broj_opcija"] = d[opcije].sum(axis=1)
    d["bez_opcija"] = (d["broj_opcija"] == 0).astype(int)

    d["kvart"] = d["District"] + " | " + d["Neighborhood"]
    d["Heating"] = d["Heating"].replace({"Fancoil ünitesi": "Fancoil Ünitesi"})
    return d


# =============================================================================================
# 4. PREGLEDI I GRAFIKONI  (funkcije koje podatke samo prikazuju)
# =============================================================================================

# ---- 1. Definisanje problema ----------------------------------------------------------------

def pregled_grupa(df, osnovne, grupe):
    """Tabela: koliko da/ne opcija ima u svakoj grupi, sa po nekoliko primera."""
    opcije = [k for grupa in grupe.values() for k in grupa]
    pregled = pd.DataFrame({
        "broj kolona": {g: len(k) for g, k in grupe.items()},
        "primeri": {g: ", ".join(k[:4]) for g, k in grupe.items()},
    })
    print("Osnovne kolone:", len(osnovne), "| da/ne opcije:", len(opcije), "| poslednja kolona:", df.columns[-1])
    print("Sve opcije imaju samo vrednosti 0 i 1:", bool(df[opcije].isin([0, 1]).all().all()))
    return pregled


def pregled_zapisa_cene(df):
    """U kojim oblicima je cena zapisana i da li su sve cene uspešno pretvorene u broj."""
    oblik = df["Price"].astype(str).str.strip().str.replace(r"\d", "9", regex=True)
    print("Oblici zapisa cene:")
    print(oblik.value_counts().to_string())

    ima_tl = df["Price"].astype(str).str.contains("TL")
    print()
    print("Cene koje nisu uspešno pretvorene u broj:", int(df["cena"].isna().sum()))
    print(f"Sa oznakom TL:  {ima_tl.sum():>6} oglasa, medijana {df.loc[ima_tl, 'cena'].median():,.0f}")
    print(f"Bez oznake TL:  {(~ima_tl).sum():>6} oglasa, medijana {df.loc[~ima_tl, 'cena'].median():,.0f}")


# ---- 2. Podela podataka ---------------------------------------------------------------------

def pregled_datuma(df):
    """Kada su oglasi objavljeni i kako je datum preuzimanja podataka vezan za opštinu."""
    datum = _datum_oglasa(df)
    print("Najstariji oglas:", datum.min().date(), "| najnoviji oglas:", datum.max().date())
    print(f"Oglasi objavljeni od 01.12.2019. do 10.01.2020: {datum.between('2019-12-01', '2020-01-10').mean():.1%}")
    print(f"Oglasi objavljeni od 20.12.2019. do 10.01.2020: {datum.between('2019-12-20', '2020-01-10').mean():.1%}")
    print()
    print("Broj oglasa po mesecu objave:")
    print(datum.dt.to_period("M").value_counts().sort_index().to_string())

    print()
    tabela = pd.crosstab(df["District"], df["Pick Up Data Time"])
    print("Datumi preuzimanja podataka:", ", ".join(tabela.columns))
    udeo_glavnog = tabela.max(axis=1) / tabela.sum(axis=1)
    print(f"Najmanji udeo oglasa jedne opštine koji je preuzet istog dana: {udeo_glavnog.min():.1%}")


def pregled_duplikata(df):
    """Koliko ima ponovljenih oglasa i koliko im se cene razlikuju."""
    print("Potpuno isti redovi (sve kolone):          ", int(df.duplicated().sum()))
    print("Ista fizička svojstva i ista cena:         ", int(df.duplicated(subset=FIZICKE + ["cena"]).sum()))
    print("Ista fizička svojstva (bez obzira na cenu):", int(df.duplicated(subset=FIZICKE).sum()))

    grupe = df[df.duplicated(subset=FIZICKE, keep=False)].groupby(FIZICKE, dropna=False)["cena"]
    odnos_cena = grupe.max() / grupe.min()
    print(f"Grupa ponovljenih oglasa: {len(odnos_cena)}, medijana odnosa najviše i najniže cene u grupi: {odnos_cena.median():.3f}")


# ---- 3.1 Struktura --------------------------------------------------------------------------

def pregled_tipova(d, osnovne):
    """Tabela osnovnih kolona: tip u fajlu, broj različitih vrednosti i jedan primer."""
    tipovi = d[osnovne].dtypes.astype(str).rename("tip u fajlu").to_frame()
    tipovi["broj različitih vrednosti"] = d[osnovne].nunique()
    tipovi["primer vrednosti"] = d[osnovne].iloc[0].astype(str)
    print("Trening skup:", d.shape[0], "redova")
    return tipovi


# ---- 3.2 Ciljna promenljiva -----------------------------------------------------------------

def opis_cene(cena):
    """Osnovne statistike cene: sredina, medijana, modus, raspon i asimetrija."""
    opis = cena.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).rename("cena (TL)").to_frame()
    display(opis)

    print(f"Aritmetička sredina: {cena.mean():>12,.0f} TL")
    print(f"Medijana:            {cena.median():>12,.0f} TL")
    print(f"Modus (najčešća):    {cena.mode().iloc[0]:>12,.0f} TL")
    print(f"Interkvartilni raspon (Q3 - Q1): {cena.quantile(0.75) - cena.quantile(0.25):,.0f} TL")
    print(f"Asimetrija (skewness) cene:           {cena.skew():.2f}")
    print(f"Asimetrija (skewness) logaritma cene: {np.log(cena).skew():.2f}")


def grafik_raspodele_cene(cena):
    """Dva histograma: cena u lirama (levo) i logaritam cene (desno)."""
    fig, ose = plt.subplots(1, 2, figsize=(11, 3.6))

    gornja = cena.quantile(0.99)
    ose[0].hist(cena[cena <= gornja] / 1e6, bins=60, color=PLAVA, edgecolor="white", linewidth=0.4)
    ose[0].axvline(cena.median() / 1e6, color=TEKST, linewidth=1)
    ose[0].axvline(cena.mean() / 1e6, color=TEKST, linewidth=1, linestyle=(0, (4, 3)))
    ose[0].annotate("medijana", (cena.median() / 1e6, 0.97), xycoords=("data", "axes fraction"),
                    xytext=(-4, 0), textcoords="offset points", ha="right", va="top", fontsize=9, color=TEKST2)
    ose[0].annotate("sredina", (cena.mean() / 1e6, 0.97), xycoords=("data", "axes fraction"),
                    xytext=(4, 0), textcoords="offset points", ha="left", va="top", fontsize=9, color=TEKST2)
    ose[0].set_title("Cena (prikazano do 99. percentila)")
    ose[0].set_xlabel("cena, milioni TL")
    ose[0].set_ylabel("broj oglasa")

    ose[1].hist(np.log10(cena), bins=60, color=PLAVA, edgecolor="white", linewidth=0.4)
    ose[1].set_title("Logaritam cene")
    ose[1].set_xlabel("log10(cena);  5 = 100 hiljada, 6 = milion, 7 = 10 miliona TL")
    ose[1].set_ylabel("broj oglasa")

    plt.tight_layout()
    plt.show()


# ---- 3.3 Kvalitet podataka ------------------------------------------------------------------

def pregled_nedostajucih(d, osnovne, opcije):
    """Prazna polja, oznake 'Unknown' i oglasi bez ijedne štiklirane opcije."""
    nedostaje = d[osnovne + opcije].isna().sum()
    print("Kolone sa praznim poljima (NaN):")
    print(nedostaje[nedostaje > 0].to_string())

    print()
    print("Tekstualne oznake koje zapravo znače 'nepoznato':")
    for k in ["Balcony", "Furnished", "Available for Loan"]:
        n = int((d[k] == "Unknown").sum())
        print(f"  {k:<20} Unknown: {n:>4} ({n / len(d):.1%})")

    broj_opcija = d[opcije].sum(axis=1)
    print()
    print(f"Oglasi bez ijedne štiklirane opcije:      {(broj_opcija == 0).sum():>5} ({(broj_opcija == 0).mean():.1%})")
    print(f"Oglasi sa najviše 3 štiklirane opcije:    {(broj_opcija <= 3).sum():>5} ({(broj_opcija <= 3).mean():.1%})")
    print(f"Oglasi sa 120 ili više štikliranih opcija: {(broj_opcija >= 120).sum():>5} ({(broj_opcija >= 120).mean():.1%})")
    print(f"Medijana broja štikliranih opcija: {broj_opcija.median():.0f} od {len(opcije)}")


def grafik_broja_opcija(d, opcije):
    """Histogram: koliko opcija je štiklirano u jednom oglasu."""
    fig, osa = plt.subplots(figsize=(8, 3.2))
    osa.hist(d[opcije].sum(axis=1), bins=range(0, 165, 4), color=PLAVA, edgecolor="white", linewidth=0.4)
    osa.set_title("Koliko opcija je štiklirano u jednom oglasu")
    osa.set_xlabel("broj štikliranih opcija (od 160)")
    osa.set_ylabel("broj oglasa")
    plt.tight_layout()
    plt.show()


def pregled_nekonzistentnih(d):
    """Vrednosti koje nisu čist broj u kolonama koje su po prirodi brojčane, i zapisi grejanja."""
    def nije_broj(kolona):
        v = d[kolona].astype(str)
        return sorted(v[~v.str.fullmatch(r"\d+")].unique())

    for k in ["Building Age", "Floor location", "Number of floors", "Number of bathrooms"]:
        print(f"{k} — vrednosti koje nisu čist broj:")
        print("   ", nije_broj(k))

    print()
    print("Number of rooms — primeri zapisa:", list(d["Number of rooms"].value_counts().index[:6]),
          "... i ređi:", [v for v in d["Number of rooms"].unique() if "+" not in v or "(" in v])
    print()
    print("Heating — sve vrednosti:")
    print(d["Heating"].value_counts().to_string())


def pregled_ekstrema(d):
    """Ekstremne vrednosti cene, kvadrature i cene po kvadratu, sa primerima oglasa.

    Cena po kvadratu se ovde računa samo radi provere podataka. Nije ulazni atribut.
    """
    cena, bruto, neto = d["cena"], d["m² (Gross)"], d["m² (Net)"]
    cena_po_m2 = cena / bruto

    pregled_num = pd.DataFrame({"cena (TL)": cena, "bruto m²": bruto, "neto m²": neto, "cena po m² (TL)": cena_po_m2})
    display(pregled_num.describe(percentiles=[0.001, 0.01, 0.5, 0.99, 0.999]).T)

    prikaz = ["District", "Price", "m² (Gross)", "m² (Net)", "Number of rooms"]
    print("Najniže cene po kvadratu:")
    display(d.loc[cena_po_m2.nsmallest(10).index, prikaz].assign(cena_po_m2=cena_po_m2.round(0)))
    print("Najviše cene po kvadratu:")
    display(d.loc[cena_po_m2.nlargest(8).index, prikaz].assign(cena_po_m2=cena_po_m2.round(0)))

    print("Neto kvadratura veća od bruto:", int((neto > bruto).sum()))
    print("Neto kvadratura manja od 40% bruto:", int((neto < 0.4 * bruto).sum()))
    display(d.loc[(neto < 0.4 * bruto), prikaz].head(6))


def grafik_kutije(d):
    """Dva boxplot grafikona (logaritamska skala): bruto kvadratura i cena."""
    fig, ose = plt.subplots(1, 2, figsize=(11, 2.6))
    stil = dict(vert=False, widths=0.5, patch_artist=True, **_KUTIJA,
                flierprops=dict(marker="o", markersize=3, markerfacecolor=PLAVA, markeredgecolor="none", alpha=0.35))
    ose[0].boxplot(d["m² (Gross)"], **stil)
    ose[0].set_xscale("log")
    ose[0].set_title("Bruto kvadratura (logaritamska skala)")
    ose[0].set_xlabel("m²")
    ose[1].boxplot(d["cena"], **stil)
    ose[1].set_xscale("log")
    ose[1].set_title("Cena (logaritamska skala)")
    ose[1].set_xlabel("TL")
    for osa in ose:
        osa.set_yticks([])
    plt.tight_layout()
    plt.show()


# ---- 3.4 Sređivanje zapisa ------------------------------------------------------------------

def pregled_novih_atributa(d):
    """Praznine u novim atributima i tabela 'izvorni zapis pored novog atributa' za proveru okom."""
    print()
    print("Nedostajuće vrednosti u novim atributima (trening):")
    print(d[NOVE].isna().sum()[lambda s: s > 0].to_string())
    return d[["Number of rooms", "sobe", "saloni", "Building Age", "starost", "Floor location", "sprat_broj",
              "sprat_tip", "Number of floors", "spratnost", "relativni_sprat"]].head(8)


# ---- 3.5 Raspodele atributa -----------------------------------------------------------------

def opis_numerickih(d):
    """Tabela statistika numeričkih atributa: sredina, medijana, raspon, asimetrija."""
    opis = d[NUMERICKI].describe().T
    opis["medijana"] = d[NUMERICKI].median()
    opis["IQR"] = opis["75%"] - opis["25%"]
    opis["asimetrija"] = d[NUMERICKI].skew()
    return opis[["mean", "medijana", "std", "min", "25%", "75%", "max", "IQR", "asimetrija"]].rename(
        columns={"mean": "sredina", "std": "st. devijacija"})


def grafik_numerickih(d):
    """Deset malih grafikona: raspodela svakog numeričkog atributa."""
    naslovi = {"m² (Gross)": "Bruto kvadratura (do 99. percentila)", "odnos_neto_bruto": "Odnos neto / bruto",
               "sobe": "Broj soba", "saloni": "Broj salona", "starost": "Starost zgrade (godine)",
               "sprat_broj": "Sprat", "spratnost": "Broj spratova zgrade", "kupatila": "Broj kupatila",
               "relativni_sprat": "Relativni sprat (0 = dno, 1 = vrh)", "broj_opcija": "Broj štikliranih opcija"}

    fig, ose = plt.subplots(2, 5, figsize=(15, 5.6))
    for osa, k in zip(ose.ravel(), NUMERICKI):
        v = d[k].dropna()
        if k == "m² (Gross)":
            v = v[v <= v.quantile(0.99)]
        if v.nunique() <= 45:
            # mali broj različitih vrednosti: jedan stubić po vrednosti
            brojevi = v.value_counts().sort_index()
            korak = np.diff(brojevi.index.values).min()
            osa.bar(brojevi.index.values, brojevi.values, width=0.8 * korak, color=PLAVA)
        else:
            osa.hist(v, bins=40, color=PLAVA, edgecolor="white", linewidth=0.4)
        osa.set_title(naslovi[k], fontsize=9.5)
        osa.tick_params(labelsize=8)
    ose[0, 0].set_ylabel("broj oglasa")
    ose[1, 0].set_ylabel("broj oglasa")
    plt.tight_layout()
    plt.show()


def _stubici(osa, serija, naslov, najvise=8):
    # vodoravni stubići sa udelom svake kategorije; retke kategorije idu u '(ostalo)'
    brojevi = serija.value_counts()
    if len(brojevi) > najvise:
        ostalo = brojevi.iloc[najvise:].sum()
        brojevi = brojevi.iloc[:najvise]
        brojevi.loc["(ostalo)"] = ostalo
    brojevi = brojevi.iloc[::-1]
    osa.barh(brojevi.index.astype(str), brojevi.values, color=PLAVA, height=0.7)
    osa.set_title(naslov, fontsize=10)
    osa.grid(axis="y", visible=False)
    osa.tick_params(labelsize=8.5)
    for y, v in enumerate(brojevi.values):
        osa.annotate("<1%" if v / len(serija) < 0.005 else f"{v / len(serija):.0%}", (v, y), xytext=(3, 0),
                     textcoords="offset points", va="center", fontsize=8, color=TEKST2)
    osa.set_xlim(0, brojevi.values.max() * 1.15)


def grafik_kategorickih(d):
    """Šest grafikona učestalosti kategorija i kratak pregled broja opština i kvartova."""
    fig, ose = plt.subplots(2, 3, figsize=(15, 6.4))
    _stubici(ose[0, 0], d["Number of rooms"], "Broj soba (izvorni zapis)")
    _stubici(ose[0, 1], d["Heating"], "Grejanje", najvise=6)
    _stubici(ose[0, 2], d["sprat_tip"], "Tip sprata")
    _stubici(ose[1, 0], d["From who"], "Ko prodaje")
    _stubici(ose[1, 1], d["Using status"], "Status korišćenja")
    _stubici(ose[1, 2], d["Furnished"], "Namešten")
    for osa in ose[1]:
        osa.set_xlabel("broj oglasa")
    plt.tight_layout()
    plt.show()

    po_opstini = d["District"].value_counts()
    kvartovi = d["kvart"].value_counts()
    print(f"Opština: {po_opstini.size} kategorija; oglasa po opštini od {po_opstini.min()} do {po_opstini.max()}, medijana {po_opstini.median():.0f}")
    print(f"Kvart (opština | kvart): {kvartovi.size} kategorija; sa manje od 20 oglasa: {(kvartovi < 20).sum()}, sa manje od 5: {(kvartovi < 5).sum()}")
    print(f"Naziva kvarta bez opštine: {d['Neighborhood'].nunique()} (isti naziv u više opština)")


# ---- 3.6 Odnosi između atributa i cene ------------------------------------------------------

def grafik_kvadratura_cena(d):
    """Tačkasti grafikon bruto kvadrature i cene, sa korelacijama ispod."""
    log_cena = np.log10(d["cena"])
    log_bruto = np.log10(d["m² (Gross)"])

    fig, osa = plt.subplots(figsize=(6.4, 4.6))
    osa.scatter(d["m² (Gross)"], d["cena"], s=5, color=PLAVA, alpha=0.15, linewidths=0)
    osa.set_xscale("log")
    osa.set_yscale("log")
    osa.set_title("Bruto kvadratura i cena (obe ose logaritamske)")
    osa.set_xlabel("bruto kvadratura, m²")
    osa.set_ylabel("cena, TL")
    plt.tight_layout()
    plt.show()

    print(f"Pearsonova korelacija, izvorne vrednosti:  {d['m² (Gross)'].corr(d['cena']):.2f}")
    print(f"Pearsonova korelacija, logaritmi:          {log_bruto.corr(log_cena):.2f}")
    print(f"Spearmanova korelacija (po rangu):         {d['m² (Gross)'].corr(d['cena'], method='spearman'):.2f}")
    print(f"Korelacija bruto i neto kvadrature:        {d['m² (Gross)'].corr(d['m² (Net)']):.2f}")


def grafik_cena_po_opstinama(d):
    """Boxplot cene za svaku opštinu, poređano od najjeftinije do najskuplje."""
    redosled = d.groupby("District")["cena"].median().sort_values().index
    podaci = [d.loc[d["District"] == o, "cena"].values for o in redosled]

    fig, osa = plt.subplots(figsize=(8.5, 10))
    osa.boxplot(podaci, vert=False, widths=0.6, patch_artist=True, showfliers=False, **_KUTIJA)
    osa.set_yticks(range(1, len(redosled) + 1))
    osa.set_yticklabels(redosled, fontsize=9)
    osa.set_xscale("log")
    osa.grid(axis="y", visible=False)
    osa.set_title("Cena po opštinama (poređano po medijani, bez prikaza ekstremnih tačaka)")
    osa.set_xlabel("cena, TL (logaritamska skala)")
    plt.tight_layout()
    plt.show()

    med = d.groupby("District")["cena"].median()
    print(f"Najjeftinija opština po medijani: {med.idxmin()} ({med.min():,.0f} TL)")
    print(f"Najskuplja opština po medijani:   {med.idxmax()} ({med.max():,.0f} TL)")
    print(f"Odnos: {med.max() / med.min():.1f} puta")


def _medijane(osa, d, kljuc, naslov, redosled=None, oznake=None):
    # stubići: medijana cene za svaku vrednost atributa 'kljuc'
    g = d.groupby(kljuc)["cena"].median()
    g = g.loc[redosled] if redosled is not None else g.sort_index()
    osa.bar(oznake if oznake is not None else [str(i) for i in g.index], g / 1e3, color=PLAVA, width=0.7)
    osa.set_title(naslov, fontsize=10)
    osa.grid(axis="x", visible=False)
    osa.tick_params(axis="x", labelsize=8.5, rotation=40)
    for oznaka in osa.get_xticklabels():
        oznaka.set_ha("right")


def grafik_medijana_cene(d):
    """Tri grafikona: medijana cene po broju soba, po starosti zgrade i po tipu sprata."""
    fig, ose = plt.subplots(1, 3, figsize=(15, 4))
    _medijane(ose[0], d, "sobe", "Medijana cene po broju soba", redosled=[1, 2, 3, 4, 5, 6],
              oznake=["1", "2", "3", "4", "5", "6"])
    _medijane(ose[1], d, "starost", "Medijana cene po starosti zgrade (godine)",
              oznake=["0", "1", "2", "3", "4", "5–10", "11–15", "16–20", "21–25", "26–30", "31+"])
    _medijane(ose[2], d, "sprat_tip", "Medijana cene po tipu sprata",
              redosled=["suteren", "prizemlje", "prizemlje sa baštom", "visoko prizemlje", "običan sprat",
                        "penthaus", "vila / poseban ulaz"])
    ose[0].set_ylabel("medijana cene, hiljade TL")
    plt.tight_layout()
    plt.show()


def grafik_korelacija(d):
    """Toplotna mapa Spearmanove korelacije numeričkih atributa i cene."""
    za_korelaciju = d[NUMERICKI].copy()
    za_korelaciju["cena"] = d["cena"]
    kor = za_korelaciju.corr(method="spearman")
    oznake = ["bruto m²", "neto/bruto", "sobe", "saloni", "starost", "sprat", "spratnost", "kupatila",
              "rel. sprat", "broj opcija", "CENA"]

    mapa_boja = LinearSegmentedColormap.from_list("plavo_crvena", [CRVENA, "#efefef", PLAVA])
    fig, osa = plt.subplots(figsize=(7.6, 6.4))
    slika = osa.imshow(kor.values, cmap=mapa_boja, vmin=-1, vmax=1)
    osa.set_xticks(range(len(oznake)))
    osa.set_yticks(range(len(oznake)))
    osa.set_xticklabels(oznake, rotation=45, ha="right", fontsize=9)
    osa.set_yticklabels(oznake, fontsize=9)
    osa.grid(False)
    for i in range(len(oznake)):
        for j in range(len(oznake)):
            v = kor.values[i, j]
            osa.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                     color="white" if abs(v) > 0.6 else TEKST)
    osa.set_title("Spearmanova korelacija (plavo = pozitivna, crveno = negativna)")
    fig.colorbar(slika, ax=osa, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()

    print("Korelacija sa cenom, od najjače:")
    print(kor["cena"].drop("cena").sort_values(key=abs, ascending=False).round(2).to_string())


def grafik_opcije_i_cena(d, grupe):
    """Koje da/ne opcije su najjače povezane sa cenom, i koliko je to po grupama opcija."""
    opcije = [k for grupa in grupe.values() for k in grupa]
    kor_opcija = d[opcije].corrwith(np.log(d["cena"])).sort_values()
    izbor = pd.concat([kor_opcija.head(8), kor_opcija.tail(12)])

    fig, osa = plt.subplots(figsize=(7.5, 6))
    osa.barh(izbor.index, izbor.values, color=[CRVENA if v < 0 else PLAVA for v in izbor.values], height=0.7)
    osa.axvline(0, color=OSA, linewidth=1)
    osa.grid(axis="y", visible=False)
    osa.tick_params(axis="y", labelsize=9)
    osa.set_title("Opcije najjače povezane sa cenom (plavo = skuplji stanovi, crveno = jeftiniji)")
    osa.set_xlabel("korelacija opcije sa logaritmom cene")
    plt.tight_layout()
    plt.show()

    po_grupi = pd.Series({g: kor_opcija[k].abs().mean() for g, k in grupe.items()}).sort_values(ascending=False)
    print("Prosečna jačina veze sa cenom (apsolutna korelacija) po grupi opcija:")
    print(po_grupi.round(3).to_string())
    print()
    print(f"Opcija sa |korelacijom| većom od 0,2: {(kor_opcija.abs() > 0.2).sum()} od {len(opcije)}")
    print(f"Opcija sa |korelacijom| manjom od 0,05: {(kor_opcija.abs() < 0.05).sum()} od {len(opcije)}")


def pregled_povezanosti_opcija(d, opcije):
    """Koliko se opcije međusobno preklapaju, i medijana cene prema broju štikliranih opcija."""
    kor_medju = d[opcije].corr().abs()
    gornji = kor_medju.where(np.triu(np.ones(kor_medju.shape, dtype=bool), k=1)).stack()
    print(f"Ukupno parova opcija: {len(gornji)}")
    print(f"Parova sa korelacijom većom od 0,7: {(gornji > 0.7).sum()}")
    print(f"Parova sa korelacijom većom od 0,5: {(gornji > 0.5).sum()}")
    print()
    print("Najjače povezani parovi opcija:")
    print(gornji.sort_values(ascending=False).head(8).round(2).to_string())

    razredi = pd.cut(d["broj_opcija"], [-1, 0, 10, 30, 50, 80, 160],
                     labels=["0", "1–10", "11–30", "31–50", "51–80", "81–160"])
    po_razredu = d.groupby(razredi, observed=True)["cena"].agg(["median", "size"])

    fig, osa = plt.subplots(figsize=(6.5, 3.4))
    osa.bar(po_razredu.index.astype(str), po_razredu["median"] / 1e3, color=PLAVA, width=0.7)
    osa.grid(axis="x", visible=False)
    osa.set_title("Medijana cene prema broju štikliranih opcija")
    osa.set_xlabel("broj štikliranih opcija u oglasu")
    osa.set_ylabel("medijana cene, hiljade TL")
    plt.tight_layout()
    plt.show()
    print(po_razredu.rename(columns={"median": "medijana cene", "size": "broj oglasa"}).to_string())


# ---- 3.7 Provera curenja podataka -----------------------------------------------------------

def provera_curenja(train, test, opcije):
    """Tri provere: atribut gotovo jednak ceni, kategorija koja 'otkriva' cenu, isti stan u oba skupa.

    Test skup se koristi samo u trećoj proveri, i to samo za poređenje fizičkih svojstava
    (bez cene), da se potvrdi da isti stan nije u oba skupa.
    """
    # 1) Da li je neki numerički atribut gotovo jednak ceni (znak da je izračunat iz nje)?
    kandidati = NUMERICKI + ["bez_opcija"] + opcije
    veza = train[kandidati].corrwith(train["cena"], method="spearman").abs().sort_values(ascending=False)
    print("Najjača veza nekog ulaznog atributa sa cenom (Spearman, apsolutna vrednost):")
    print(veza.head(3).round(2).to_string())

    # 2) Da li neka kategorija sama 'otkriva' cenu? Udeo varijanse log-cene objašnjen kategorijom
    def objasnjeno(kolona):
        y = np.log(train["cena"])
        return 1 - train.groupby(kolona)["cena"].transform(lambda s: np.log(s).var(ddof=0)).mean() / y.var(ddof=0)

    print()
    print("Udeo varijanse logaritma cene koji objašnjava sama kategorija:")
    for k in ["District", "kvart", "Pick Up Data Time", "Heating", "From who"]:
        print(f"  {k:<20} {objasnjeno(k):.2f}")

    # 3) Isti stan u oba skupa?
    kljuc = lambda d: d[FIZICKE].astype(str).agg("|".join, axis=1)
    print()
    print("Oglasi sa istim fizičkim svojstvima u treningu i u testu:", int(kljuc(test).isin(set(kljuc(train))).sum()))


# ---- 3.8 Priprema u Pipeline-u --------------------------------------------------------------

def pregled_pripreme(priprema, X_pripremljeno):
    """Šta je priprema napravila: broj kolona po bloku, vrednosti naučene na treningu, prvih 5 redova."""
    kolone = {naziv: kol for naziv, _, kol in priprema.transformers_}
    blokovi = {"numerički (skalirani)": len(kolone["num_log"]) + len(kolone["num"]),
               "kategorički (one-hot)": len(priprema.named_transformers_["kat"].get_feature_names_out()),
               "kvart (kodiran prosekom cilja)": len(kolone["kvart"]),
               "da/ne opcije": len(kolone["opcije"])}
    print()
    print("Broj kolona po bloku:")
    for b, n in blokovi.items():
        print(f"  {b:<32} {n:>4}")
    print(f"  {'UKUPNO':<32} {sum(blokovi.values()):>4}")

    num = priprema.named_transformers_["num"]
    naucene = pd.DataFrame({
        "medijana za popunjavanje": num.named_steps["popuni"].statistics_,
        "sredina (skaliranje)": num.named_steps["skaliraj"].mean_,
        "st. devijacija (skaliranje)": num.named_steps["skaliraj"].scale_,
    }, index=kolone["num"])
    print()
    print("Vrednosti naučene na trening skupu:")
    display(naucene)

    nazivi = priprema.get_feature_names_out()
    return pd.DataFrame(X_pripremljeno[:5, :12], columns=nazivi[:12]).round(2)


# =============================================================================================
# 5. POREĐENJE MODELA  (stavka 4)
# =============================================================================================

def udeo_greske_skupih(cena, udeo=0.05):
    """Pokazuje zašto greška u lirama nije dobra glavna metrika za ovaj problem.

    Za primer se uzima najprostije predviđanje (svakom stanu medijana cene), pa se meri
    koliki deo ukupne greške nosi mali broj najskupljih stanova: jednom kada se greška
    meri u lirama, a jednom kada se meri u procentima cene.
    """
    greska_tl = (cena - cena.median()).abs()
    greska_proc = greska_tl / cena
    skupi = cena >= cena.quantile(1 - udeo)
    print(f"Najskupljih {udeo:.0%} stanova: {int(skupi.sum())} oglasa, cena od {cena.quantile(1 - udeo):,.0f} TL naviše")
    print(f"Njihov udeo u ukupnoj grešci merenoj u lirama:     {greska_tl[skupi].sum() / greska_tl.sum():.0%}")
    print(f"Njihov udeo u ukupnoj grešci merenoj u procentima: {greska_proc[skupi].sum() / greska_proc.sum():.0%}")


def oceni_modele(modeli, X, y, podele, metrike, n_jobs=-1, vrati_modele=False):
    """Ocenjuje svaki model unakrsnom validacijom, na ISTIM podelama trening skupa.

    U svakoj podeli model se obuči na jednom delu trening skupa, a greška se meri na
    ostatku, koji model tada nije video. Rezultat je prosek po podelama.

    modeli       - rečnik {naziv: model}
    podele       - način podele (isti objekat za sve modele, da poređenje bude pošteno)
    metrike      - rečnik sa ključevima 'MAPE', 'MAE', 'MedAE', 'RMSE' i 'R2'
    n_jobs       - koliko podela se računa istovremeno (-1 = koliko računar dozvoli)
    vrati_modele - True: vraća i modele obučene u svakoj podeli (za pregled njihovog sadržaja)

    Vraća tabelu sa jednim redom po modelu (i, ako se traži, rečnik {naziv: obučeni modeli}).
    """
    redovi, obuceni = {}, {}
    for naziv, model in modeli.items():
        r = cross_validate(model, X, y, cv=podele, scoring=metrike, n_jobs=n_jobs, return_train_score=True,
                           return_estimator=vrati_modele)
        if vrati_modele:
            obuceni[naziv] = r["estimator"]
        redovi[naziv] = {
            "MAPE (%)": -100 * r["test_MAPE"].mean(),
            "± (%)": 100 * r["test_MAPE"].std(),
            "MAPE na treningu (%)": -100 * r["train_MAPE"].mean(),
            "MAE (TL)": -r["test_MAE"].mean(),
            "MedAE (TL)": -r["test_MedAE"].mean(),
            "RMSE (TL)": -r["test_RMSE"].mean(),
            "R²": r["test_R2"].mean(),
            "vreme obučavanja (s)": r["fit_time"].mean(),
            # MAPE u svakoj podeli posebno (koristi se u stavkama 5 i 6 za poređenje na istim podelama)
            **{f"MAPE, podela {i}": -100 * v for i, v in enumerate(r["test_MAPE"], 1)},
        }
        print(f"gotovo: {naziv}")
    tabela = pd.DataFrame(redovi).T
    return (tabela, obuceni) if vrati_modele else tabela


def prikazi_rezultate(rezultati):
    """Ista tabela rezultata, sa zaokruženim brojevima radi lakšeg čitanja."""
    t = pd.DataFrame(index=rezultati.index)
    for k in ["MAPE (%)", "± (%)", "MAPE na treningu (%)"]:
        t[k] = rezultati[k].map("{:.2f}".format)
    for k in ["MAE (TL)", "MedAE (TL)", "RMSE (TL)"]:
        t[k] = rezultati[k].map("{:,.0f}".format)
    t["R²"] = rezultati["R²"].map("{:.2f}".format)
    t["vreme obučavanja (s)"] = rezultati["vreme obučavanja (s)"].map("{:.1f}".format)
    return t


def grafik_poredjenja(rezultati, naslov="Glavna metrika (MAPE) na validaciji — manje je bolje"):
    """Vodoravni stubići: MAPE svakog modela, od najboljeg (gore) do najslabijeg (dole)."""
    r = rezultati["MAPE (%)"].sort_values(ascending=False)
    fig, osa = plt.subplots(figsize=(8, 0.5 * len(r) + 1.2))
    osa.barh(r.index, r.values, color=PLAVA, height=0.65)
    for y, v in enumerate(r.values):
        osa.annotate(f"{v:.1f}%", (v, y), xytext=(4, 0), textcoords="offset points",
                     va="center", fontsize=9, color=TEKST2)
    osa.set_xlim(0, r.values.max() * 1.12)
    osa.grid(axis="y", visible=False)
    osa.set_title(naslov)
    osa.set_xlabel("MAPE, % (prosečna greška kao procenat cene)")
    plt.tight_layout()
    plt.show()


def uporedi_pre_posle(pre, posle, oznaka_pre, oznaka_posle, naslov):
    """Isti modeli u dve varijante (na primer pre i posle podešavanja): grafikon i tabela.

    pre, posle - tabele iz funkcije oceni_modele (ili istog oblika); modeli se povezuju po nazivu.
    Pošto su podele iste, razlika se gleda i u svakoj podeli posebno.
    """
    nazivi = list(posle.index)
    pre = pre.loc[nazivi]
    po_podeli = [k for k in posle.columns if k.startswith("MAPE, podela")]

    fig, osa = plt.subplots(figsize=(8.5, 0.62 * len(nazivi) + 1.5))
    for i, m in enumerate(nazivi[::-1]):
        a, b = pre.loc[m, "MAPE (%)"], posle.loc[m, "MAPE (%)"]
        osa.plot([a, b], [i, i], color=OSA, linewidth=2, zorder=1)
        osa.scatter([a], [i], s=70, color="white", edgecolor=TEKST2, linewidth=1.8, zorder=2,
                    label=oznaka_pre if i == 0 else None)
        osa.scatter([b], [i], s=70, color=PLAVA, edgecolor="white", linewidth=1, zorder=3,
                    label=oznaka_posle if i == 0 else None)
        levo, desno = sorted([(a, TEKST2), (b, TEKST)])
        osa.annotate(f"{levo[0]:.1f}%", (levo[0], i), xytext=(-9, 0), textcoords="offset points", ha="right",
                     va="center", fontsize=9, color=levo[1])
        osa.annotate(f"{desno[0]:.1f}%", (desno[0], i), xytext=(9, 0), textcoords="offset points", ha="left",
                     va="center", fontsize=9, color=desno[1])
    osa.set_yticks(range(len(nazivi)), nazivi[::-1])
    osa.set_ylim(-0.6, len(nazivi) - 0.4)
    osa.margins(x=0.14)
    osa.grid(axis="y", visible=False)
    osa.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    osa.set_title(naslov)
    osa.set_xlabel("MAPE na validaciji, %")
    plt.tight_layout()
    plt.show()

    return pd.DataFrame({
        f"MAPE, {oznaka_pre} (%)": pre["MAPE (%)"].map("{:.2f}".format),
        f"MAPE, {oznaka_posle} (%)": posle["MAPE (%)"].map("{:.2f}".format),
        "razlika (p. p.)": (posle["MAPE (%)"] - pre["MAPE (%)"]).map("{:+.2f}".format),
        f"bolji {oznaka_posle}": [f"{int((posle.loc[m, po_podeli] < pre.loc[m, po_podeli]).sum())} od {len(po_podeli)} podela"
                                  for m in nazivi],
        "vreme obučavanja pre (s)": pre["vreme obučavanja (s)"].map("{:.1f}".format),
        "vreme obučavanja posle (s)": posle["vreme obučavanja (s)"].map("{:.1f}".format),
    }, index=nazivi)


# =============================================================================================
# 6. PODEŠAVANJE HIPERPARAMETARA  (stavka 5)
# =============================================================================================

# Model je log_cilj(cevovod(algoritam)), pa se hiperparametar algoritma zove 'regressor__model__<naziv>'.
_PREFIKS = "regressor__model__"


def _kratko(podesavanja):
    # 'regressor__model__alpha' -> 'alpha'
    return {k.replace(_PREFIKS, ""): v for k, v in podesavanja.items()}


def najbolja_podesavanja(pretraga):
    """Kombinacija sa najmanjim prosečnim MAPE na validaciji, sa kratkim nazivima hiperparametara."""
    return _kratko(pretraga.best_params_)


def pregled_pretrage(pretraga, pocetna=None, prvih=None):
    """Isprobane kombinacije, od najbolje: podešavanja, MAPE, ± po podelama i vreme obučavanja.

    pocetna - početna podešavanja (rečnik); ako su među isprobanim, taj red se posebno označi
    prvih   - koliko najboljih kombinacija se prikazuje (None = sve)
    """
    r = pretraga.cv_results_
    t = pd.DataFrame([_kratko(par) for par in r["params"]])
    if pocetna:
        t["napomena"] = ["početno podešavanje" if all(red[k] == v for k, v in pocetna.items()) else ""
                         for red in t.to_dict("records")]
    t["MAPE (%)"] = -100 * r["mean_test_MAPE"]
    t["± (%)"] = 100 * r["std_test_MAPE"]
    if "mean_train_MAPE" in r:                      # greška na delu za obučavanje, ako je merena
        t["MAPE na treningu (%)"] = -100 * r["mean_train_MAPE"]
    t["vreme obučavanja (s)"] = r["mean_fit_time"]
    t = t.sort_values("MAPE (%)", kind="stable").reset_index(drop=True)
    t.index = pd.RangeIndex(1, len(t) + 1, name="mesto")
    for k in ["MAPE (%)", "± (%)", "MAPE na treningu (%)"]:
        if k in t:
            t[k] = t[k].map("{:.2f}".format)
    t["vreme obučavanja (s)"] = t["vreme obučavanja (s)"].map("{:.1f}".format)
    print(f"Isprobano kombinacija: {len(t)}, svaka na {pretraga.n_splits_} podela. Najbolja: {najbolja_podesavanja(pretraga)}")
    return t.head(prvih) if prvih else t


def grafik_pretrage(pretraga, parametar, pocetna, naziv):
    """Greška na validaciji za svaku isprobanu vrednost jednog hiperparametra (logaritamska skala)."""
    r = pretraga.cv_results_
    x = np.array([par[_PREFIKS + parametar] for par in r["params"]], dtype=float)
    yv = -100 * r["mean_test_MAPE"]
    red = np.argsort(x)
    x, yv = x[red], yv[red]

    fig, osa = plt.subplots(figsize=(7.5, 3.6))
    if "mean_train_MAPE" in r:                      # greška na delu za obučavanje, ako je merena
        osa.plot(x, (-100 * r["mean_train_MAPE"])[red], color=TEKST2, marker="s", linestyle=(0, (4, 2)),
                 linewidth=1.5, markersize=5, label="na delu za obučavanje")
    osa.plot(x, yv, color=PLAVA, marker="o", linewidth=2, markersize=6.5, markeredgecolor="white",
             label="na validaciji")
    if "mean_train_MAPE" in r:
        osa.legend(frameon=False, fontsize=9, loc="upper left")
    i = int(np.argmin(yv))
    osa.annotate(f"najbolje: {yv[i]:.2f}%", (x[i], yv[i]), xytext=(0, -16), textcoords="offset points",
                 ha="center", fontsize=9, color=TEKST)
    if pocetna in x and x[i] != pocetna:
        j = int(np.where(x == pocetna)[0][0])
        osa.annotate(f"početno: {yv[j]:.2f}%", (x[j], yv[j]), xytext=(0, 9), textcoords="offset points",
                     ha="center", fontsize=9, color=TEKST2)
    osa.set_xscale("log")
    osa.set_xticks(list(x), [f"{v:g}" for v in x])
    osa.minorticks_off()
    osa.margins(y=0.3)
    osa.set_title(f"{naziv}: greška za različite vrednosti {parametar} — manje je bolje")
    osa.set_xlabel(f"{parametar} (logaritamska skala)")
    osa.set_ylabel("MAPE, %" if "mean_train_MAPE" in r else "MAPE na validaciji, %")
    plt.tight_layout()
    plt.show()


def rezultat_pretrage(pretraga, naziv):
    """Rezultat najbolje kombinacije, u istom obliku kao tabela iz funkcije oceni_modele.

    Greška na delu za obučavanje je prazna ako pretraga nije merila (return_train_score=False).
    """
    r, i = pretraga.cv_results_, pretraga.best_index_
    red = {"MAPE (%)": -100 * r["mean_test_MAPE"][i], "± (%)": 100 * r["std_test_MAPE"][i],
           "MAPE na treningu (%)": -100 * r["mean_train_MAPE"][i] if "mean_train_MAPE" in r else np.nan,
           "MAE (TL)": -r["mean_test_MAE"][i], "MedAE (TL)": -r["mean_test_MedAE"][i],
           "RMSE (TL)": -r["mean_test_RMSE"][i], "R²": r["mean_test_R2"][i],
           "vreme obučavanja (s)": r["mean_fit_time"][i],
           **{f"MAPE, podela {k + 1}": -100 * r[f"split{k}_test_MAPE"][i] for k in range(pretraga.n_splits_)}}
    return pd.DataFrame(red, index=[naziv])


def tezine_metamodela(modeli):
    """Koliko metamodel stackinga veruje svakom osnovnom modelu, u svakoj od 5 podela.

    modeli - stacking modeli obučeni u podelama (funkcija oceni_modele sa vrati_modele=True)
    """
    t = pd.DataFrame([dict(zip([ime for ime, _ in m.regressor_.estimators], m.regressor_.final_estimator_.coef_))
                      for m in modeli])
    t["zbir težina"] = t.sum(axis=1)
    t.index = [f"podela {i}" for i in range(1, len(t) + 1)]
    t.loc["prosek"] = t.mean()
    return t.round(2)


# =============================================================================================
# 7. REDUKCIJA DIMENZIONALNOSTI  (stavka 6)
# =============================================================================================

# boja, oblik tačke i vrsta linije za svaki postupak (isti na svim grafikonima);
# dve varijante PCA imaju istu boju, a razlikuju se po vrsti linije
_POSTUPCI = {"PCA (sve standardizovano)": ("#8e44ad", "D", (0, (4, 2))), "PCA": ("#8e44ad", "D", "-"),
             "SelectKBest": ("#e8710a", "s", "-"), "Lasso": (PLAVA, "o", "-"), "RFE": ("#0f7b6c", "^", "-")}


def _prikazi_siroku(tabela):
    # tabela sa dužim tekstom u ćelijama, bez skraćivanja na 50 znakova
    with pd.option_context("display.max_colwidth", None):
        display(tabela)


def pregled_pca(X_pripremljeno, nazivi, najvaznijih=6):
    """Koliko varijanse nose glavne komponente i šta mere prve tri.

    Služi samo za prikaz. U poređenju modela PCA je korak u Pipeline-u i računa se iznova
    u svakoj validacionoj podeli.
    """
    pca = PCA().fit(X_pripremljeno)
    zbir = 100 * np.cumsum(pca.explained_variance_ratio_)

    fig, osa = plt.subplots(figsize=(7.5, 3.6))
    osa.plot(range(1, len(zbir) + 1), zbir, color=PLAVA, linewidth=2)
    for prag in [80, 90, 95]:
        n = int(np.searchsorted(zbir, prag) + 1)
        osa.plot([n], [zbir[n - 1]], "o", color=PLAVA, markersize=7, markeredgecolor="white")
        osa.annotate(f"{prag}%: {n} komponenti", (n, zbir[n - 1]), xytext=(6, -15),
                     textcoords="offset points", fontsize=9, color=TEKST2)
    osa.set_xlim(0, len(zbir))
    osa.set_ylim(0, 104)
    osa.set_title("PCA: koliko varijanse zadržava prvih n komponenti")
    osa.set_xlabel(f"broj komponenti (od {len(zbir)})")
    osa.set_ylabel("zadržana varijansa, %")
    plt.tight_layout()
    plt.show()

    redovi = {}
    for i in range(3):
        tezine = pd.Series(np.abs(pca.components_[i]), index=nazivi).sort_values(ascending=False)
        redovi[f"komponenta {i + 1}"] = {"deo varijanse": f"{pca.explained_variance_ratio_[i]:.0%}",
                                         "kolone sa najvećom težinom": ", ".join(tezine.index[:najvaznijih])}
    _prikazi_siroku(pd.DataFrame(redovi).T)


def _nazivi_posle(model):
    # nazivi kolona koje algoritam stvarno dobije: posle pripreme i posle redukcije
    return list(model.regressor_[:-1].get_feature_names_out())


def isprobaj_redukcije(redukcije, napravi_model, algoritam, X, y, podele, n_jobs=-1):
    """Za svaki postupak redukcije i svako podešavanje meri MAPE na ISTIM validacionim podelama.

    redukcije     - rečnik {naziv postupka: {podešavanje: postupak}}
    napravi_model - funkcija (redukcija, algoritam) -> ceo Pipeline: priprema, redukcija, algoritam
    algoritam     - algoritam koji se obučava na kolonama koje ostanu

    Redukcija je korak u Pipeline-u, pa u svakoj podeli uči samo na delu za obučavanje.
    Vraća tabelu sa jednim redom po podešavanju.
    """
    redovi = []
    for naziv, varijante in redukcije.items():
        for podesavanje, postupak in varijante.items():
            r = cross_validate(napravi_model(postupak, algoritam), X, y, cv=podele, n_jobs=n_jobs,
                               scoring="neg_mean_absolute_percentage_error", return_estimator=True)
            kolone = [_nazivi_posle(m) for m in r["estimator"]]
            redovi.append({
                "postupak": naziv, "podešavanje": podesavanje,
                "kolona": np.mean([len(k) for k in kolone]),
                "iste u svih 5 podela": len(set.intersection(*map(set, kolone))),
                "MAPE (%)": -100 * r["test_score"].mean(), "± (%)": 100 * r["test_score"].std(),
                "vreme obučavanja (s)": r["fit_time"].mean()})
        print(f"gotovo: {naziv}")
    return pd.DataFrame(redovi)


def grafik_redukcije(krive, bez_redukcije):
    """Linije: MAPE u zavisnosti od broja zadržanih kolona, po jedna za svaki postupak redukcije.

    Isprekidana vodoravna linija je rezultat istog algoritma sa svim kolonama.
    """
    fig, osa = plt.subplots(figsize=(8.5, 4.8))
    for naziv, (boja, oblik, linija) in _POSTUPCI.items():
        d = krive[krive["postupak"] == naziv].sort_values("kolona")
        osa.plot(d["kolona"], d["MAPE (%)"], color=boja, marker=oblik, linestyle=linija, linewidth=2,
                 markersize=6.5, markeredgecolor="white", label=naziv)
    osa.axhline(bez_redukcije, color=TEKST, linewidth=1.2, linestyle=(0, (2, 2)))
    osa.annotate(f"sve kolone, bez redukcije: {bez_redukcije:.1f}%", (krive["kolona"].min(), bez_redukcije),
                 xytext=(0, -5), textcoords="offset points", va="top", fontsize=9, color=TEKST2)
    osa.set_ylim(bez_redukcije - 1.2, None)
    osa.set_xticks([20, 40, 60, 80, 100, 120, 150, 200])
    osa.legend(frameon=False, fontsize=9, loc="upper right", handlelength=4.5)
    osa.set_title("Greška modela Ridge prema broju zadržanih kolona — manje je bolje")
    osa.set_xlabel("broj kolona (ili PCA komponenti) koje model dobija")
    osa.set_ylabel("MAPE na validaciji, %")
    plt.tight_layout()
    plt.show()


def grafik_alpha(krive, bez_redukcije):
    """Dva grafikona za Lasso: uticaj parametra alpha na broj zadržanih kolona i na grešku."""
    d = krive[krive["postupak"] == "Lasso"].sort_values("podešavanje")
    alfe = d["podešavanje"].astype(float)

    fig, ose = plt.subplots(1, 2, figsize=(11, 3.6))
    ose[0].plot(alfe, d["kolona"], color=PLAVA, marker="o", linewidth=2, markersize=6.5, markeredgecolor="white")
    for x, v in zip(alfe, d["kolona"]):
        ose[0].annotate(f"{v:.0f}", (x, v), xytext=(0, 7), textcoords="offset points", ha="center",
                        fontsize=8.5, color=TEKST2)
    ose[0].set_ylim(0, d["kolona"].max() * 1.15)
    ose[0].set_title("Broj kolona čija težina nije nula")
    ose[0].set_ylabel("broj kolona")

    ose[1].plot(alfe, d["MAPE (%)"], color=PLAVA, marker="o", linewidth=2, markersize=6.5, markeredgecolor="white")
    ose[1].axhline(bez_redukcije, color=TEKST, linewidth=1.2, linestyle=(0, (2, 2)))
    ose[1].annotate("sve kolone", (alfe.max(), bez_redukcije), xytext=(0, -5), textcoords="offset points",
                    ha="right", va="top", fontsize=9, color=TEKST2)
    ose[1].set_ylim(bez_redukcije - 0.7, None)
    ose[1].set_title("Greška modela Ridge na tim kolonama")
    ose[1].set_ylabel("MAPE na validaciji, %")

    for osa in ose:
        osa.set_xscale("log")
        osa.set_xticks(list(alfe), [f"{a:g}" for a in alfe], fontsize=8.5, rotation=40)
        osa.minorticks_off()
        osa.set_xlabel("alpha (logaritamska skala): veća vrednost = stroži izbor")
    plt.tight_layout()
    plt.show()


def najmanje_kolona(krive, bez_redukcije, granica=0.25):
    """Za svaki postupak: najmanji broj kolona čija greška nije veća od (sve kolone + granica).

    granica - dozvoljeno pogoršanje glavne metrike, u procentnim poenima
    """
    redovi = {}
    for naziv in krive["postupak"].unique():
        d = krive[krive["postupak"] == naziv]
        dovoljno = d[d["MAPE (%)"] <= bez_redukcije + granica].sort_values("kolona")
        if len(dovoljno) == 0:
            redovi[naziv] = {"podešavanje": "nijedno isprobano", "kolona": "—", "MAPE (%)": "—",
                             "razlika (p. p.)": "—", "iste u svih 5 podela": "—", "vreme obučavanja (s)": "—"}
            continue
        r = dovoljno.iloc[0]
        pca = naziv.startswith("PCA")      # komponente nemaju stalno značenje, pa se ne upoređuju po nazivu
        redovi[naziv] = {"podešavanje": f"{r['podešavanje']:g}", "kolona": f"{r['kolona']:.0f}",
                         "MAPE (%)": f"{r['MAPE (%)']:.2f}",
                         "razlika (p. p.)": f"{r['MAPE (%)'] - bez_redukcije:+.2f}",
                         "iste u svih 5 podela": "—" if pca else f"{r['iste u svih 5 podela']:.0f}",
                         "vreme obučavanja (s)": f"{r['vreme obučavanja (s)']:.1f}"}
    print(f"Bez redukcije: MAPE {bez_redukcije:.2f}%. Dozvoljena granica: {bez_redukcije + granica:.2f}%")
    return pd.DataFrame(redovi).T


def uporedi_redukciju(bez, sa):
    """Isti modeli sa svim kolonama i posle redukcije: grafikon i tabela.

    bez, sa - tabele koje vraća funkcija oceni_modele; modeli se povezuju po nazivu.
    Pošto su podele iste, razlika se gleda i u svakoj podeli posebno.
    """
    return uporedi_pre_posle(bez, sa, "sve kolone", "posle redukcije",
                             "Greška istog modela pre i posle redukcije — manje je bolje")


def _izbor_kolona(model, kategoricki, grupe):
    # tabela svih kolona posle pripreme: kojoj grupi pripada, iz kog je atributa nastala, da li je ostala
    koraci = model.regressor_.named_steps
    opcija = {k: f"opcije: {g}" for g, kolone in grupe.items() for k in kolone}

    def atribut(kolona):      # 'District_Fatih' je nastala iz atributa 'District'
        return next((k for k in kategoricki if kolona.startswith(k + "_")), kolona)

    def grupa(kolona):
        if atribut(kolona) == "District":
            return "opština"
        if atribut(kolona) in kategoricki:
            return "ostale kategorije"
        return opcija.get(kolona, {"kvart": "kvart", "bez_opcija": "oznaka bez_opcija"}.get(kolona, "numerički"))

    def naziv(kolona):        # čitljiviji zapis: 'District_Fatih' -> 'Fatih', 'Swap_No' -> 'Swap: No'
        a = atribut(kolona)
        return kolona if a == kolona else kolona[len(a) + 1:] if a == "District" else f"{a}: {kolona[len(a) + 1:]}"

    t = pd.DataFrame({"kolona": koraci["priprema"].get_feature_names_out()})
    return t.assign(ostala=koraci["redukcija"].get_support(), grupa=t["kolona"].map(grupa),
                    atribut=t["kolona"].map(atribut), naziv=t["kolona"].map(naziv),
                    je_opcija=t["kolona"].isin(opcija))


def sta_biraju(modeli, kategoricki, grupe):
    """Koliko kolona iz svake grupe zadržava svaki postupak selekcije.

    modeli - rečnik {naziv postupka: obučen model čiji Pipeline ima korak 'redukcija'}
    """
    tabela = {}
    for naziv, model in modeli.items():
        t = _izbor_kolona(model, kategoricki, grupe)
        t["grupa"] = t["grupa"].where(~t["je_opcija"] & (t["grupa"] != "oznaka bez_opcija"), "da/ne opcije")
        tabela["sve kolone"] = t.groupby("grupa").size()
        tabela[naziv] = t[t["ostala"]].groupby("grupa").size()
    tabela = pd.DataFrame(tabela).fillna(0).astype(int)
    tabela = tabela.loc[["numerički", "kvart", "opština", "ostale kategorije", "da/ne opcije"]]
    tabela.loc["UKUPNO"] = tabela.sum()
    return tabela


def pregled_zadrzanih(model, kategoricki, grupe, primera=4):
    """Koje kolone su ostale posle Lasso selekcije, a koje su izbačene, po grupama.

    model       - obučen model (na celom trening skupu) čiji Pipeline ima korak 'redukcija'
    kategoricki - atributi koji su one-hot kodirani ('District' -> 'District_Fatih', ...)
    grupe       - rečnik grupa da/ne opcija iz funkcije grupe_kolona
    """
    t = _izbor_kolona(model, kategoricki, grupe)
    t["tezina"] = np.abs(model.regressor_.named_steps["redukcija"].estimator_.named_steps["model"].coef_)
    t = t.sort_values("tezina", ascending=False, kind="stable")
    ostale = t[t["ostala"]]

    print(f"Kolone posle pripreme: {len(t)} -> {len(ostale)}")
    print(f"Ulazni atributi:       {t['atribut'].nunique()} -> {ostale['atribut'].nunique()}")
    print(f"Od toga da/ne opcije:  {t['je_opcija'].sum()} -> {ostale['je_opcija'].sum()}")

    def primeri(d):
        return ", ".join(d["naziv"].head(primera)) or "—"

    redosled = ["numerički", "kvart", "opština", "ostale kategorije"] + [f"opcije: {g}" for g in grupe] + ["oznaka bez_opcija"]
    redovi = {}
    for g in redosled:
        d = t[t["grupa"] == g]
        redovi[g] = {"kolona pre": len(d), "kolona posle": int(d["ostala"].sum()),
                     "zadržano (najveća težina)": primeri(d[d["ostala"]]), "izbačeno (primeri)": primeri(d[~d["ostala"]])}
    _prikazi_siroku(pd.DataFrame(redovi).T)


# ---- 6.9 Svih 160 opcija: koja je ostala i zašto --------------------------------------------

SIVA = "#9a9a9a"
_RAZLOZI = ["slaba veza sa cenom", "ponavlja drugu kolonu", "pokrivena ostalim kolonama"]


def opcije_detaljno(model, ridge_sve, X, y, kategoricki, grupe, podele, slaba=0.05, ponavlja=0.5):
    """Za svaku od 160 da/ne opcija: koliko je česta, kako je povezana sa cenom, da li je ostala i zašto.

    model     - obučen model sa Lasso selekcijom (korak 'redukcija'), kao u odeljku 6.8
    ridge_sve - Ridge sa svim kolonama, obučen na celom trening skupu (kao u stavci 4)
    slaba     - granica slabe veze sa cenom (korelacija sa logaritmom cene), ista kao u odeljku 3.6
    ponavlja  - korelacija sa nekom zadržanom kolonom od koje kažemo da je opcija ponavlja

    Razlog samo objašnjava izbor koji je napravio Lasso. Za izbačenu opciju proverava se
    ovim redom: slaba veza sa cenom, pa ponavljanje neke zadržane kolone; ako ništa od toga
    ne važi, opcija je pokrivena ostalim kolonama.
    """
    t = _izbor_kolona(model, kategoricki, grupe)
    zadrzane = list(t.loc[t["ostala"], "kolona"])
    naziv = dict(zip(t["kolona"], t["naziv"]))

    # u koliko od 5 podela opcija ostaje (izbor se ponavlja u svakoj podeli, kao u odeljku 6.6)
    r = cross_validate(clone(model), X, y, cv=podele, return_estimator=True, n_jobs=-1)
    podela = pd.Series(0, index=t.loc[t["je_opcija"], "kolona"])
    for m in r["estimator"]:
        tp = _izbor_kolona(m, kategoricki, grupe)
        podela[tp.loc[tp["ostala"] & tp["je_opcija"], "kolona"]] += 1

    # koliko je svaka opcija slična svakoj zadržanoj koloni (korelacija na pripremljenim podacima)
    Xp = model.regressor_.named_steps["priprema"].transform(X)
    with np.errstate(invalid="ignore", divide="ignore"):
        kor = np.abs(np.nan_to_num(np.corrcoef(Xp.T)))
    kor = pd.DataFrame(kor, index=t["kolona"], columns=t["kolona"])

    tezine = pd.Series(ridge_sve.regressor_.named_steps["model"].coef_,
                       index=ridge_sve.regressor_.named_steps["priprema"].get_feature_names_out())
    log_cena = np.log(y)
    redovi = []
    for k, grupa, ostala in t.loc[t["je_opcija"], ["kolona", "grupa", "ostala"]].itertuples(index=False):
        ima = X[k] == 1
        slicnost = kor.loc[k, [z for z in zadrzane if z != k]]
        redovi.append({
            "grupa": grupa.replace("opcije: ", ""), "opcija": k, "ostala": bool(ostala), "podela": int(podela[k]),
            "udeo": 100 * ima.mean(),
            "sama": 100 * (y[ima].median() / y[~ima].median() - 1),
            "uz_ostale": 100 * (np.exp(tezine[k]) - 1),          # model uči logaritam cene
            "r_cena": np.corrcoef(X[k], log_cena)[0, 1],
            "slicna": naziv[slicnost.idxmax()], "r_slicna": slicnost.max(),
        })
    o = pd.DataFrame(redovi)
    o["vrsta"] = np.select([o["ostala"], o["r_cena"].abs() < slaba, o["r_slicna"] >= ponavlja],
                           ["ostaje", _RAZLOZI[0], _RAZLOZI[1]], _RAZLOZI[2])
    return o


def grafik_opcija(o, oznaci=("Throat", "Sea", "Rerse Duplex", "Air conditioning", "Parents' Bathroom",
                             "Laundry room")):
    """Svaka tačka je jedna opcija: veza sa cenom sama za sebe (vodoravno) i uz sve ostale kolone (uspravno)."""
    fig, osa = plt.subplots(figsize=(8.8, 5.4))
    osa.axhline(0, color=OSA, linewidth=1, zorder=1)
    osa.axvline(0, color=OSA, linewidth=1, zorder=1)
    ostaje, izbacena = o[o["ostala"]], o[~o["ostala"]]
    h_iz = osa.scatter(izbacena["sama"], izbacena["uz_ostale"], s=34, facecolor="white", edgecolor=SIVA,
                       linewidth=1.3, zorder=2, label=f"izbačena ({len(izbacena)})")
    h_ost = osa.scatter(ostaje["sama"], ostaje["uz_ostale"], s=42, color=PLAVA, edgecolor="white",
                        linewidth=0.8, zorder=3, label=f"ostaje ({len(ostaje)})")
    for _, r in o[o["opcija"].isin(oznaci)].iterrows():
        osa.annotate(r["opcija"], (r["sama"], r["uz_ostale"]), xytext=(6, 4), textcoords="offset points",
                     fontsize=8.5, color=TEKST if r["ostala"] else TEKST2)
    osa.legend(handles=[h_ost, h_iz], frameon=False, fontsize=9, loc="upper left")
    osa.set_title("Ostaje opcija koja menja cenu i kada se zna sve ostalo o stanu")
    osa.set_xlabel("sama za sebe: koliko je medijana cene sa opcijom veća nego bez nje, %")
    osa.set_ylabel("uz sve ostale kolone (Ridge), %")
    plt.tight_layout()
    plt.show()


def razlozi_po_grupama(o, grupe):
    """Koliko je opcija iz svake grupe ostalo, a koliko je izbačeno i iz kog razloga."""
    t = pd.crosstab(o["grupa"], o["vrsta"]).reindex(index=list(grupe), columns=["ostaje"] + _RAZLOZI, fill_value=0)
    t.columns = ["ostaje"] + [f"izbačena: {r}" for r in _RAZLOZI]
    t.insert(0, "ukupno", t.sum(axis=1))
    t.loc["UKUPNO"] = t.sum()
    return t


def sve_opcije(o, grupe):
    """Tabela svih 160 opcija, po grupama: prvo zadržane (po uticaju uz ostale kolone), pa izbačene (po razlogu)."""
    o = o.assign(_grupa=o["grupa"].map({g: i for i, g in enumerate(grupe)}),
                 _vrsta=o["vrsta"].map({v: i for i, v in enumerate(["ostaje"] + _RAZLOZI)}),
                 _unutar=np.where(o["ostala"], -o["uz_ostale"], -o["udeo"]))
    o = o.sort_values(["_grupa", "_vrsta", "_unutar"])

    def razlog(r):
        if r["vrsta"] == _RAZLOZI[0]:
            return f"slaba veza sa cenom (r = {round(r['r_cena'], 3) + 0:.3f})"     # 3 decimale: granica je 0,05
        if r["vrsta"] == _RAZLOZI[1]:
            return f"ponavlja: {r['slicna']} (r = {r['r_slicna']:.2f})"
        return "pokrivena ostalim kolonama" if r["vrsta"] == _RAZLOZI[2] else ""

    t = pd.DataFrame({
        "grupa": o["grupa"], "opcija": o["opcija"],
        "ima je (% oglasa)": o["udeo"].map("{:.1f}".format),
        "sama za sebe (%)": o["sama"].map(lambda v: f"{round(v) + 0:+d}"),
        "uz ostale kolone (%)": o["uz_ostale"].map(lambda v: f"{round(v, 1) + 0:+.1f}"),
        "ostaje u podela": o["podela"].map("{} od 5".format),
        "odluka": np.where(o["ostala"], "ostaje", "izbačena"),
        "razlog": o.apply(razlog, axis=1),
    }).set_index(["grupa", "opcija"])
    with pd.option_context("display.max_rows", None):
        _prikazi_siroku(t)


def priprema_bez(priprema, izbaci):
    """Kopija pripreme iz odeljka 3.8 bez navedenih ulaznih atributa; sve ostalo je isto."""
    nova = clone(priprema)
    nova.transformers = [(ime, korak, [k for k in kolone if k not in izbaci])
                         for ime, korak, kolone in nova.transformers]
    return nova


def uporedi_nacine(rezultati):
    """MAPE za svaki način uključivanja opcija (redovi) i svaki algoritam (kolone).

    rezultati - rečnik {algoritam: tabela iz funkcije oceni_modele}, sa istim redovima
    """
    return pd.DataFrame({f"{alg}: MAPE (%)": r["MAPE (%)"].map("{:.2f}".format) for alg, r in rezultati.items()})


# =============================================================================================
# 8. ZAVRŠNA EVALUACIJA  (stavka 7)
# =============================================================================================

def izbor_za_poredjenje(rezultati, vrste):
    """Podešeni modeli, od najtačnijeg na validaciji; označen je najbolji u svakoj vrsti.

    rezultati - tabela iz funkcije oceni_modele (ili istog oblika)
    vrste     - rečnik {naziv modela: "pojedinačni model" ili "ansambl"}
    """
    r = rezultati.sort_values("MAPE (%)")
    vrsta = pd.Series(vrste).loc[r.index]
    najbolji = ~vrsta.duplicated()                  # modeli su poređani, pa je prvi u svakoj vrsti najbolji
    return pd.DataFrame({
        "vrsta": vrsta,
        "MAPE na validaciji (%)": r["MAPE (%)"].map("{:.2f}".format),
        "± (%)": r["± (%)"].map("{:.2f}".format),
        "vreme obučavanja (s)": r["vreme obučavanja (s)"].map("{:.1f}".format),
        "izbor": [f"najbolji {v}" if n else "" for v, n in zip(vrsta, najbolji)],
    })


def procentna_greska(y, predvidjanje):
    """Za svaki stan: za koliko procenata stvarne cene je model promašio. Prosek ovih brojeva je MAPE."""
    y = np.asarray(y, dtype=float)
    return 100 * np.abs(y - predvidjanje) / y


def rezultat_na_testu(predvidjanja, y, validacija):
    """Greške modela na test skupu, uz MAPE sa validacije radi poređenja.

    predvidjanja - rečnik {naziv modela: predviđene cene test stanova}
    validacija   - tabela iz funkcije oceni_modele (ili istog oblika); modeli se povezuju po nazivu
    """
    redovi = {naziv: {
        "MAPE na testu (%)": f"{procentna_greska(y, pred).mean():.2f}",
        "MAPE na validaciji (%)": f"{validacija.loc[naziv, 'MAPE (%)']:.2f}",
        "MAE (TL)": f"{mean_absolute_error(y, pred):,.0f}",
        "MedAE (TL)": f"{median_absolute_error(y, pred):,.0f}",
        "RMSE (TL)": f"{np.sqrt(mean_squared_error(y, pred)):,.0f}",
        "R²": f"{r2_score(y, pred):.2f}",
    } for naziv, pred in predvidjanja.items()}
    return pd.DataFrame(redovi).T


def grafik_intervala(boot, razlika, slabiji, bolji):
    """Razlike iz svih bootstrap ponavljanja, sa obeleženim 95% intervalom, izmerenom razlikom i nulom.

    boot    - rezultat funkcije scipy.stats.bootstrap
    razlika - razlika u MAPE izmerena na celom test skupu (pozitivna: drugi model greši manje)
    """
    d = boot.bootstrap_distribution
    donja, gornja = boot.confidence_interval
    granice = np.linspace(d.min(), d.max(), 56)
    broj, _ = np.histogram(d, granice)
    sredine, sirina = (granice[:-1] + granice[1:]) / 2, granice[1] - granice[0]
    unutra = (sredine >= donja) & (sredine <= gornja)

    fig, osa = plt.subplots(figsize=(8.5, 3.9))
    osa.bar(sredine[unutra], broj[unutra], width=0.86 * sirina, color=PLAVA, label="srednjih 95% ponavljanja")
    osa.bar(sredine[~unutra], broj[~unutra], width=0.86 * sirina, color=ZUTA, label="krajnjih 5% ponavljanja")
    vrh = broj.max()
    osa.set_ylim(0, 1.32 * vrh)

    # 95% interval kao duž iznad stubića, sa ispisanim krajevima
    osa.plot([donja, gornja], [1.08 * vrh] * 2, color=TEKST, linewidth=2, marker="|", markersize=11, markeredgewidth=2)
    for v, pomeraj, poravnanje in [(donja, -7, "right"), (gornja, 7, "left")]:
        osa.annotate(f"{v:.2f}", (v, 1.08 * vrh), xytext=(pomeraj, 0), textcoords="offset points",
                     ha=poravnanje, va="center", fontsize=9.5, color=TEKST)
    osa.annotate(f"izmereno {razlika:.2f}", (razlika, 1.08 * vrh), xytext=(0, 9), textcoords="offset points",
                 ha="center", fontsize=9.5, color=TEKST)
    osa.plot([razlika], [1.08 * vrh], marker="o", markersize=6.5, color=TEKST)

    osa.axvline(0, color=CRVENA, linewidth=1.8, label="0: modeli greše isto")
    levo, desno = min(0, d.min()), max(0, d.max())
    osa.set_xlim(levo - 0.05 * (desno - levo), desno + 0.05 * (desno - levo))
    osa.grid(axis="x", visible=False)
    osa.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    osa.set_title(f"Razlika u MAPE u {len(d):,} bootstrap ponavljanja".replace(",", "."))
    osa.set_xlabel(f"za koliko procentnih poena {bolji} greši manje od modela {slabiji}")
    osa.set_ylabel("broj ponavljanja")
    plt.tight_layout()
    plt.show()


def sazetak_razlike(greska_a, greska_b, boot, t_test, vilkokson, naziv_a, naziv_b):
    """Mala tabela: MAPE oba modela, razlika, 95% interval poverenja i p-vrednosti.

    greska_a, greska_b - greška svakog test stana u procentima (funkcija procentna_greska), istim redom
    """
    def p_vrednost(test):
        return "manja od 0.001" if test.pvalue < 0.001 else f"{test.pvalue:.3f}"

    donja, gornja = boot.confidence_interval
    bolji_b = int((greska_b < greska_a).sum())
    return pd.DataFrame({"rezultat na test skupu": {
        f"MAPE, {naziv_a}": f"{greska_a.mean():.2f}%",
        f"MAPE, {naziv_b}": f"{greska_b.mean():.2f}%",
        f"razlika ({naziv_a} − {naziv_b})": f"{greska_a.mean() - greska_b.mean():.2f} procentnih poena",
        "95% interval poverenja (upareni bootstrap)": f"od {donja:.2f} do {gornja:.2f} procentnih poena",
        "p-vrednost (upareni t-test)": p_vrednost(t_test),
        "p-vrednost (Wilcoxonov test)": p_vrednost(vilkokson),
        f"stanovi na kojima {naziv_b} greši manje": f"{bolji_b:,} od {len(greska_a):,} ({bolji_b / len(greska_a):.0%})",
    }})


# =============================================================================================
# 9. INTERPRETACIJA I ANALIZA GREŠAKA  (stavka 8)
# =============================================================================================

def _procene(model, stanovi):
    # isto što i model.predict, samo se tabela podeli na onoliko delova koliko računar ima jezgara, radi brzine
    delovi = [stanovi.iloc[i] for i in np.array_split(np.arange(len(stanovi)), cpu_count()) if len(i)]
    return np.concatenate(Parallel(n_jobs=-1, prefer="threads")(delayed(model.predict)(d) for d in delovi))


class PoGrupama(RegressorMixin, BaseEstimator):
    """Već obučen model, ali tako da se cela grupa atributa menja odjednom.

    Model inače dobija 181 kolonu. Ovde je svaki stan opisan sa onoliko brojeva koliko ima grupa,
    a svaki broj kaže iz kog reda tabele X se uzimaju SVE kolone te grupe. Zato premeštanje jednog
    broja premešta celu grupu, na primer opštinu i kvart zajedno.

    model - obučen model
    X     - tabela stanova iz koje se uzimaju vrednosti
    grupe - rečnik {naziv grupe: spisak kolona}
    """

    def __init__(self, model, X, grupe):
        self.model, self.X, self.grupe = model, X, grupe

    def fit(self, X=None, y=None):
        return self                                 # model je već obučen

    def redovi(self, X):
        """Isti stanovi, zapisani kao redni brojevi redova: po jedna kolona za svaku grupu."""
        return pd.DataFrame({g: self.X.index.get_indexer(X.index) for g in self.grupe}, index=X.index)

    def predict(self, redovi):
        redovi = np.asarray(redovi, dtype=int)
        stanovi = pd.concat([self.X[kolone].iloc[redovi[:, j]].reset_index(drop=True)
                             for j, kolone in enumerate(self.grupe.values())], axis=1)[list(self.X.columns)]
        return _procene(self.model, stanovi)


def grafik_vaznosti(vaznost, grupe):
    """Za koliko poraste MAPE kada se vrednosti jedne grupe atributa ispremeštaju među stanovima.

    vaznost - rečnik {naziv modela: rezultat funkcije permutation_importance}
    """
    nazivi = list(vaznost)
    t = pd.DataFrame({m: 100 * v.importances_mean for m, v in vaznost.items()}, index=list(grupe))
    s = pd.DataFrame({m: 100 * v.importances_std for m, v in vaznost.items()}, index=list(grupe))
    t = t.sort_values(nazivi[-1])
    s = s.loc[t.index]

    boje = dict(zip(nazivi, [NARANDZASTA, PLAVA]))
    fig, osa = plt.subplots(figsize=(8.8, 0.42 * len(t) + 1.3))
    y = np.arange(len(t))
    for j, m in enumerate(nazivi):
        visina = 0.36
        pomeraj = (0.5 - j) * (visina + 0.04)
        osa.barh(y + pomeraj, t[m], height=visina, color=boje[m], label=m)
        for yi, v in zip(y + pomeraj, t[m]):
            osa.annotate(f"{v:.1f}", (max(v, 0), yi), xytext=(4, 0), textcoords="offset points", va="center",
                         fontsize=8, color=TEKST2)
    osa.set_yticks(y, t.index)
    osa.set_ylim(-0.6, len(t) - 0.4)
    osa.set_xlim(min(0, t.min().min() * 1.1), t.max().max() * 1.1)
    osa.grid(axis="y", visible=False)
    osa.legend(frameon=False, fontsize=9, loc="lower right")
    osa.set_title("Koliko model više greši bez podatka iz te grupe")
    osa.set_xlabel("porast MAPE kada se vrednosti grupe ispremeštaju, u procentnim poenima")
    plt.tight_layout()
    plt.show()

    t = t.iloc[::-1]
    return pd.DataFrame({"broj atributa": [len(grupe[g]) for g in t.index],
                         **{f"{m}: porast MAPE (p. p.)": [f"{a:.2f} ± {b:.2f}" for a, b in zip(t[m], s.loc[t.index, m])]
                            for m in nazivi}}, index=t.index)


def sam_i_u_grupi(model, X, y, grupe, vaznost, atributi, scoring, seme=42):
    """Za koliko poraste MAPE kada se ispremešta samo jedan atribut, a za koliko kada se ispremešta cela njegova grupa.

    vaznost  - rezultat funkcije permutation_importance za cele grupe, za isti model i iste stanove
    atributi - rečnik {naziv za tabelu: kolona}
    """
    ostalo = [k for k in X.columns if k not in atributi.values()]
    m = PoGrupama(model, X, {**{a: [k] for a, k in atributi.items()}, "ostalo": ostalo})
    sam = permutation_importance(m, m.redovi(X), y, scoring=scoring, n_repeats=5, random_state=seme).importances_mean
    grupa = {k: g for g, kolone in grupe.items() for k in kolone}
    cela = pd.Series(vaznost.importances_mean, index=list(grupe))
    return pd.DataFrame([{"atribut": a, "samo taj atribut: porast MAPE (p. p.)": f"{100 * s:.1f}",
                          "cela njegova grupa: porast MAPE (p. p.)": f"{100 * cela[grupa[k]]:.1f}", "grupa": grupa[k]}
                         for (a, k), s in zip(atributi.items(), sam)]).set_index("atribut")


def uticaj_osobina(model, promene):
    """Za koliko procenata linearni model promeni procenu kada se promeni samo jedna osobina stana.

    model   - obučen Pipeline (priprema, pa linearni model koji uči logaritam cene)
    promene - rečnik {opis promene: (kolona, za koliko se menja)}; za kvadraturu je promena
              zadata kao odnos (1.1 = 10% veća), jer se ona u pripremi logaritmuje
    """
    priprema = model.named_steps["priprema"]
    tezina = pd.Series(model.named_steps["model"].coef_, index=priprema.get_feature_names_out())
    skala = {}
    for korak in ["num_log", "num"]:                 # težine se vraćaju na izvorne jedinice (pre standardizacije)
        kolone = next(k for ime, _, k in priprema.transformers_ if ime == korak)
        skala.update(zip(kolone, priprema.named_transformers_[korak].named_steps["skaliraj"].scale_))
    logaritmovane = next(k for ime, _, k in priprema.transformers_ if ime == "num_log")

    uticaj = {}
    for opis, (kolona, promena) in promene.items():
        korak = np.log(promena) if kolona in logaritmovane else promena
        uticaj[opis] = 100 * (np.exp(tezina[kolona] * korak / skala.get(kolona, 1.0)) - 1)
    return pd.Series(uticaj)


def promena_procene(model, X, promene):
    """Proba „šta ako“: svakom stanu menjamo samo jednu osobinu i gledamo za koliko se procena promenila.

    Radi za svaki model. Vraća tipičnu (medijana) promenu procene, u procentima. Da/ne opcija se
    štiklira samo stanovima koji je nemaju.
    """
    pre, uticaj = _procene(model, X), {}
    for opis, (kolona, promena) in promene.items():
        novi = X.copy()
        if X[kolona].isin([0, 1]).all():
            menja_se, novi[kolona] = X[kolona] == 0, 1
        else:
            menja_se = X[kolona].notna()
            novi[kolona] = X[kolona] * promena if kolona == "m² (Gross)" else X[kolona] + promena
        uticaj[opis] = np.median((100 * (_procene(model, novi) / pre - 1))[menja_se.to_numpy()])
    return pd.Series(uticaj)


def uporedi_uticaj(ridge, stacking):
    """Ista promena osobine kod modela Ridge (iz njegove težine) i kod stackinga (iz probe „šta ako“)."""
    t = pd.DataFrame({"Ridge: promena procene (%)": ridge, "stacking: tipična promena procene (%)": stacking})
    return t.sort_values(t.columns[0], ascending=False).map("{:+.1f}".format)


def grafik_uticaja(uticaj):
    """Stubići levo (osobina smanjuje procenu) i desno (osobina povećava procenu) od nule."""
    u = uticaj.sort_values()
    fig, osa = plt.subplots(figsize=(8.8, 0.36 * len(u) + 1.3))
    osa.barh(u.index, u.values, height=0.66, color=np.where(u.values < 0, CRVENA, PLAVA))
    for y, v in enumerate(u.values):
        osa.annotate(f"{v:+.1f}%", (v, y), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                     ha="left" if v >= 0 else "right", va="center", fontsize=9, color=TEKST2)
    osa.axvline(0, color=OSA, linewidth=1)
    raspon = u.max() - min(u.min(), 0)
    osa.set_xlim(min(u.min(), 0) - 0.12 * raspon, u.max() + 0.12 * raspon)
    osa.grid(axis="y", visible=False)
    osa.set_title("Koliko se menja procena kada se promeni samo jedna osobina (Ridge)")
    osa.set_xlabel("promena procenjene cene, %")
    plt.tight_layout()
    plt.show()


def _opis_grupe(stan, grupa, kolone):
    # kratak opis vrednosti jedne grupe za jedan stan, za oznake na SHAP grafikonu
    def broj(v):
        return "?" if pd.isna(v) else f"{v:g}"
    if grupa == "lokacija":
        return stan["kvart"].replace(" | ", ", ")
    if grupa == "veličina i raspored":
        return f"{broj(stan['m² (Gross)'])} m², {broj(stan['sobe'])}+{broj(stan['saloni'])}"
    if grupa == "starost zgrade":
        return f"{broj(stan['starost'])} god."
    if grupa == "sprat":
        return f"{broj(stan['sprat_broj'])}. od {broj(stan['spratnost'])}"
    if grupa == "grejanje":
        return str(stan["Heating"])
    if grupa == "broj opcija":
        return f"{broj(stan['broj_opcija'])}"
    if grupa.startswith("opcije"):
        return f"{int(stan[kolone].sum())} od {len(kolone)}"
    return ""


def grafik_shap(objasnjenje, stan, grupe, stvarna, prikazi=9):
    """Od prosečne procene do procene za jedan stan: koliko je svaka grupa atributa dodala ili oduzela.

    objasnjenje - SHAP vrednosti za taj stan (jedan red iz objekta shap.Explanation)
    stan        - red tabele X sa podacima o stanu
    stvarna     - stvarna cena iz oglasa, radi poređenja
    prikazi     - koliko najuticajnijih grupa se crta posebno (ostale se sabiraju)
    """
    v = pd.Series(np.asarray(objasnjenje.values, dtype=float), index=list(grupe)) / 1000
    pocetak = float(np.ravel(objasnjenje.base_values)[0]) / 1000
    kraj = pocetak + v.sum()
    redom = v.reindex(v.abs().sort_values(ascending=False).index)
    oznake = [f"{g}: {_opis_grupe(stan, g, grupe[g])}".rstrip(": ") for g in redom.index[:prikazi]]
    vrednosti = list(redom.iloc[:prikazi])
    if len(redom) > prikazi:
        oznake.append(f"ostale grupe ({len(redom) - prikazi})")
        vrednosti.append(redom.iloc[prikazi:].sum())

    def hiljade(x, znak=False):
        return f"{x:{'+' if znak else ''},.0f}".replace(",", ".")

    fig, osa = plt.subplots(figsize=(8.8, 0.42 * (len(vrednosti) + 2) + 1.2))
    n = len(vrednosti) + 1
    osa.barh([n], [pocetak], color=ZELENA, height=0.62)
    osa.annotate(hiljade(pocetak), (pocetak, n), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=TEKST)
    levo = pocetak
    for i, d in enumerate(vrednosti):
        y = n - 1 - i
        osa.plot([levo, levo], [y + 1.31, y - 0.31], color=OSA, linewidth=0.9, zorder=1)
        osa.barh([y], [d], left=[levo], color=PLAVA if d >= 0 else CRVENA, height=0.62, zorder=2)
        kraj_stubica = max(levo, levo + d)
        osa.annotate(hiljade(d, True), (kraj_stubica, y), xytext=(5, 0), textcoords="offset points", va="center",
                     fontsize=9, color=TEKST)
        levo += d
    osa.plot([levo, levo], [1.31 - 1, -0.31], color=OSA, linewidth=0.9, zorder=1)
    osa.barh([0], [kraj], color=ZELENA, height=0.62)
    osa.annotate(hiljade(kraj), (kraj, 0), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=TEKST)

    osa.set_yticks(range(n, -1, -1), ["prosečna procena (polazna tačka)"] + oznake + ["PROCENA ZA OVAJ STAN"])
    tok = pocetak + np.r_[0, np.cumsum(vrednosti)]
    osa.set_xlim(0, 1.13 * max(tok.max(), kraj, pocetak))
    osa.grid(axis="y", visible=False)
    osa.xaxis.set_major_formatter(FuncFormatter(lambda x, _: hiljade(x)))
    osa.set_title(f"Procena {hiljade(kraj)} hiljada TL, stvarna cena iz oglasa {hiljade(stvarna / 1000)} hiljada TL")
    osa.set_xlabel("hiljade TL")
    plt.tight_layout()
    plt.show()


def smer_greske(predvidjanja, y):
    """Da li model češće precenjuje ili potcenjuje i koliko često promaši mnogo.

    Greška je sa znakom: plus znači da je procena veća od stvarne cene (stan je precenjen).
    """
    redovi = {}
    for naziv, pred in predvidjanja.items():
        g = 100 * (pred - y) / y
        odnos = pred / y
        redovi[naziv] = {
            "precenjeni stanovi": f"{(g > 0).mean():.0%}",
            "potcenjeni stanovi": f"{(g < 0).mean():.0%}",
            "medijana greške sa znakom": f"{g.median():+.1f}%",
            "greška do 10% cene": f"{(g.abs() <= 10).mean():.0%}",
            "greška do 20% cene": f"{(g.abs() <= 20).mean():.0%}",
            "znatno precenjeni (procena bar 1,5 puta veća)": f"{int((odnos >= 1.5).sum())} ({(odnos >= 1.5).mean():.1%})",
            "znatno potcenjeni (procena bar 1,5 puta manja)": f"{int((odnos <= 1 / 1.5).sum())} ({(odnos <= 1 / 1.5).mean():.1%})",
        }
    return pd.DataFrame(redovi)


def grafik_reziduala(predvidjanja, y, glavni):
    """Levo: procena naspram stvarne cene. Desno: greška sa znakom kod jeftinih, srednjih i skupih stanova.

    glavni - naziv modela koji se crta levo; desno su svi modeli iz rečnika predvidjanja
    """
    pred = pd.Series(np.asarray(predvidjanja[glavni]), index=y.index)
    odnos = pred / y
    fig, (leva, desna) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})

    sredina = (odnos < 1.5) & (odnos > 1 / 1.5)
    for maska, boja, oznaka, velicina, alfa in [
            (sredina, ZELENA, f"greška manja od 1,5 puta ({int(sredina.sum())})", 9, 0.45),
            (odnos >= 1.5, CRVENA, f"znatno precenjen ({int((odnos >= 1.5).sum())})", 13, 0.75),
            (odnos <= 1 / 1.5, PLAVA, f"znatno potcenjen ({int((odnos <= 1 / 1.5).sum())})", 13, 0.75)]:
        leva.scatter(y[maska] / 1000, pred[maska] / 1000, s=velicina, color=boja, alpha=alfa, linewidth=0, label=oznaka)
    granice = [min(y.min(), pred.min()) / 1000 * 0.85, max(y.max(), pred.max()) / 1000 * 1.15]
    leva.plot(granice, granice, color=TEKST, linewidth=1.2)
    leva.set(xscale="log", yscale="log", xlim=granice, ylim=granice)
    oznake = [v for v in [100, 300, 1000, 3000, 10_000, 30_000] if granice[0] <= v <= granice[1]]
    for osa in [leva.xaxis, leva.yaxis]:
        osa.set_major_locator(FixedLocator(oznake))
        osa.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
        osa.set_minor_locator(NullLocator())
    leva.set_title(f"{glavni.split(' (')[0]}: procena i stvarna cena")
    leva.set_xlabel("stvarna cena, hiljade TL")
    leva.set_ylabel("procena, hiljade TL")
    leva.legend(frameon=False, fontsize=8.5, loc="upper left", markerscale=1.6, handletextpad=0.2)

    # stanovi podeljeni na 10 jednakih grupa po stvarnoj ceni; u svakoj medijana greške sa znakom
    desetina = pd.qcut(y, 10, labels=False)
    for (naziv, pr), boja in zip(predvidjanja.items(), [NARANDZASTA, PLAVA]):
        g = (100 * (np.asarray(pr) - y) / y).groupby(desetina).median()
        desna.plot(range(1, 11), g.values, color=boja, linewidth=2, marker="o", markersize=6, markeredgecolor="white",
                   label=naziv.split(" (")[0])
    desna.axhline(0, color=TEKST, linewidth=1.2)
    sredine = (y.groupby(desetina).median() / 1000).round(-1)
    desna.set_xticks(range(1, 11), [f"{v:,.0f}".replace(",", ".") for v in sredine], fontsize=8.5)
    desna.grid(axis="x", visible=False)
    desna.set_title("Greška sa znakom, od najjeftinijih do najskupljih")
    desna.set_xlabel("tipična cena u svakoj desetini stanova, hiljade TL")
    desna.set_ylabel("medijana greške, % (plus = precenjen)")
    desna.legend(frameon=False, fontsize=9, loc="upper right")
    plt.tight_layout()
    plt.show()


def greska_po_opstinama(predvidjanja, X, y, glavni, cena_m2, koliko=4, najmanje=50):
    """Opštine u kojima glavni model greši najmanje i najviše (samo opštine sa dovoljno test stanova).

    cena_m2 - cena po m² u trening skupu, grupisana po opštinama. Iz nje se računa koliko puta je
              skuplji stan (90. percentil) skuplji po m² od jeftinijeg (10. percentil) u istoj opštini
    """
    t = pd.DataFrame({"broj test stanova": y.groupby(X["District"]).size(),
                      "medijana cene (TL)": y.groupby(X["District"]).median(),
                      **{f"MAPE, {m.split(' (')[0]} (%)": pd.Series(procentna_greska(y, v), index=y.index).groupby(X["District"]).mean()
                         for m, v in predvidjanja.items()}})
    kljuc = f"MAPE, {glavni.split(' (')[0]} (%)"
    t["skuplji / jeftiniji stan (cena po m²)"] = (cena_m2.quantile(0.9) / cena_m2.quantile(0.1)).map("{:.1f} puta".format)
    t = t[t["broj test stanova"] >= najmanje].sort_values(kljuc)
    t = pd.concat([t.head(koliko), t.tail(koliko)])
    t.insert(0, "opština", t.index)
    t.index = ["najmanja greška"] * koliko + ["najveća greška"] * koliko
    t["medijana cene (TL)"] = t["medijana cene (TL)"].map("{:,.0f}".format)
    return t.assign(**{k: t[k].map("{:.1f}".format) for k in t if k.startswith("MAPE")})


def pregled_promasaja(predvidjanja, y, glavni):
    """Koliko je znatnih promašaja (procena bar 1,5 puta veća ili manja) i koliko ih je zajedničkih za oba modela."""
    promasaj = {m: (np.abs(np.log(np.asarray(v) / y)) >= np.log(1.5)) for m, v in predvidjanja.items()}
    for m, maska in promasaj.items():
        g = procentna_greska(y, np.asarray(predvidjanja[m]))
        print(f"{m.split(' (')[0]}: znatno promašenih stanova {int(maska.sum())} ({maska.mean():.1%}), "
              f"a nose {g[maska].sum() / g.sum():.0%} ukupne greške tog modela")
    oba = np.logical_and.reduce(list(promasaj.values()))
    print(f"Istih {int(oba.sum())} stanova znatno promašuju oba modela, a to je {oba.sum() / promasaj[glavni].sum():.0%} "
          f"znatnih promašaja modela {glavni.split(' (')[0]}")


def najvece_greske(predvidjanja, X, y, glavni, cena_m2, koliko=5):
    """Stanovi kod kojih glavni model najviše precenjuje (gore) i najviše potcenjuje (dole).

    cena_m2 - cena po m² u trening skupu, grupisana po opštinama (uobičajena cena je medijana)
    """
    pred = {m: pd.Series(np.asarray(v), index=y.index) for m, v in predvidjanja.items()}
    odnos = pred[glavni] / y
    izbor = pd.concat([odnos.sort_values(ascending=False).head(koliko), odnos.sort_values().head(koliko)])
    d = X.loc[izbor.index]
    t = pd.DataFrame({
        "vrsta greške": ["precenjen"] * koliko + ["potcenjen"] * koliko,
        "opština i kvart": d["kvart"].str.replace(" | ", ", ", regex=False),
        "m²": d["m² (Gross)"].map("{:.0f}".format),
        "sobe": [f"{s:g}+{k:g}" if pd.notna(s) and pd.notna(k) else "?" for s, k in zip(d["sobe"], d["saloni"])],
        "stvarna cena (TL)": y.loc[izbor.index].map("{:,.0f}".format),
        "cena po m² (TL)": (y.loc[izbor.index] / d["m² (Gross)"]).map("{:,.0f}".format),
        "uobičajeno u opštini (TL po m²)": d["District"].map(cena_m2.median()).map("{:,.0f}".format),
        **{f"{m.split(' (')[0]}: procena (TL)": v.loc[izbor.index].map("{:,.0f}".format) for m, v in pred.items()},
        "procena / stvarna cena": izbor.map("{:.2f}".format),
    }).set_index("vrsta greške")
    return t


def grafik_tacnost_vreme(rezultati):
    """Svaki model je jedna tačka: vreme obučavanja (vodoravno) i greška na validaciji (uspravno)."""
    r = rezultati.sort_values("vreme obučavanja (s)")
    fig, osa = plt.subplots(figsize=(8, 3.8))
    osa.scatter(r["vreme obučavanja (s)"], r["MAPE (%)"], s=80, color=PLAVA, edgecolor="white", linewidth=1, zorder=3)
    for naziv, red in r.iterrows():
        ispod = naziv.startswith("Gradient")              # natpis ispod tačke, da ne dodiruje natpis modela SVR
        osa.annotate(f"{naziv.split(' (')[0]}\n{red['MAPE (%)']:.1f}%, {red['vreme obučavanja (s)']:.0f} s",
                     (red["vreme obučavanja (s)"], red["MAPE (%)"]), xytext=(0, -10 if ispod else 10),
                     textcoords="offset points", ha="center", va="top" if ispod else "bottom", fontsize=9, color=TEKST)
    osa.set_xscale("log")
    osa.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    osa.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    osa.xaxis.set_minor_locator(NullLocator())
    osa.set_xlim(r["vreme obučavanja (s)"].min() / 2, r["vreme obučavanja (s)"].max() * 2.2)
    raspon = r["MAPE (%)"].max() - r["MAPE (%)"].min()
    osa.set_ylim(r["MAPE (%)"].min() - 0.18 * raspon, r["MAPE (%)"].max() + 0.38 * raspon)
    osa.set_title("Tačnost i složenost: dole je tačnije, levo je brže")
    osa.set_xlabel("vreme obučavanja u jednoj podeli, sekunde (logaritamska skala)")
    osa.set_ylabel("MAPE na validaciji, %")
    plt.tight_layout()
    plt.show()
