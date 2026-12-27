# Predviđanje cene stanova u Istanbulu

I projekat iz predmeta Mašinsko učenje (skupovi podataka iz oblasti *gradovi i urbane oblasti*).

**Tim:** Jovana Stojković (2335), Nikola Jovanović (2336)

## O projektu

Na osnovu podataka iz oglasa (opština, kvart, kvadratura, broj soba, starost zgrade, sprat, grejanje i 160 da/ne opcija) predviđa se **tražena cena stana u Istanbulu, u turskim lirama**. Problem je **regresija**, a ciljna promenljiva je kolona `Price`.

- **Skup podataka:** [Istanbul House Prices 202x](https://www.kaggle.com/datasets/ugurhandasdemir/istanbul-house-prices-202x-csv) (Kaggle, oznaka *Cities and Urban Areas*)
- **Veličina:** 27.843 oglasa, 179 kolona
- **Jedan primer:** jedan oglas za prodaju stana

## Sadržaj repozitorijuma

| Putanja | Opis |
|---|---|
| `istanbul_cene_stanova.ipynb` | Notebook sa celim postupkom, rezultatima i tumačenjem |
| `pomocne.py` | Pomoćne funkcije koje notebook poziva: sređivanje zapisa, ispis pregleda, poređenje modela i crtanje grafikona |
| `data/istanbul_house_prices_202x.csv` | Skup podataka preuzet sa Kaggle-a (kolone razdvojene tačka-zarezom) |
| `requirements.txt` | Biblioteke potrebne za pokretanje |

Da bi notebook bio čitljiv, duži kod je izdvojen u `pomocne.py`, a notebook ga poziva jednom linijom. U samom notebook-u su ostavljeni koraci od kojih zavisi ispravnost postupka: podela na trening i test skup, pravila za neispravne zapise i priprema u `Pipeline`-u.

## Šta notebook sadrži

- **1. Definisanje problema** — izvor podataka, šta je jedan primer, šta se predviđa i zašto, ciljna promenljiva i ulazni atributi.
- **2. Podela podataka** — uklanjanje ponovljenih oglasa i izdvajanje test skupa (80/20, stratifikovano po opštini) pre bilo kakve analize.
- **3. Eksplorativna analiza i priprema podataka** — analiza na trening skupu (raspodele, kvalitet podataka, odnosi između atributa), provera curenja podataka i priprema u `Pipeline`-u.
- **4. Izbor modela i glavne metrike** — glavna metrika je MAPE (prosečna greška kao procenat cene), uz pomoćne MAE, MedAE, RMSE i R²; na istih 5 validacionih podela trening skupa porede se referentni model (medijana), pet pojedinačnih algoritama (Ridge, Lasso, KNN, stablo odlučivanja, SVR), boosting model i stacking ansambl.
- **5. Podešavanje hiperparametara** — na istim validacionim podelama i sa istom glavnom metrikom isprobavaju se podešavanja za Ridge i SVR (pretraga po mreži, `GridSearchCV`) i za Gradient Boosting (nasumična pretraga, `RandomizedSearchCV`), a od podešenih modela pravi se novi stacking. Prikazuje se rezultat pre i posle podešavanja i objašnjava kako metamodel stackinga uči na *out-of-fold* predikcijama.
- **6. Redukcija dimenzionalnosti** — porede se tri postupka selekcije atributa (SelectKBest, RFE, Lasso) i PCA, kao korak u `Pipeline`-u, na istim validacionim podelama. Izabrana je Lasso selekcija (248 → 100 kolona), a njen efekat je proveren na četiri algoritma: Ridge, KNN, SVR i Gradient Boosting. Za svaku od 160 da/ne opcija prikazano je da li je ostala i zašto (ostalo ih je 46), a provereno je i da sam broj štikliranih opcija nije dobra zamena za pojedinačne opcije.
- **7. Završna evaluacija i statistička značajnost** — na osnovu validacije, pre korišćenja test skupa, izabrani su najuspešniji pojedinačni model (SVR) i najuspešniji ansambl (stacking). Oba se obučavaju na celom trening skupu i ocenjuju na istih 5.478 test stanova. Stacking greši 17,46%, a SVR 18,35%. Razlika je 0,89 procentnih poena, uz 95% interval poverenja od 0,68 do 1,10 (upareni *bootstrap*), pa je statistički značajna, ali praktično mala.

- **8. Interpretacija, analiza grešaka i diskusija** — globalno tumačenje (permutaciona važnost grupa atributa i težine modela Ridge) i lokalno tumačenje (SHAP za dva stana), analiza reziduala po ceni i po opštinama i pregled najvećih promašaja. Cena najviše zavisi od lokacije i veličine stana, a oba modela uglavnom greše na istim, neobično jeftinim ili neobično skupim stanovima. U diskusiji se odgovara na početno pitanje, na to da li se složenost stackinga isplati i koja ograničenja podataka utiču na zaključke.

Brojevi stavki su isti kao u tekstu zadatka.

## Pokretanje

Potreban je Python 3.10 ili noviji (projekat je rađen na verziji 3.13).

1. Preuzeti repozitorijum:

   ```
   git clone https://github.com/jovanasss/Istanbul-house-price-prediction.git
   cd Istanbul-house-price-prediction
   ```

2. Instalirati biblioteke:

   ```
   python -m pip install -r requirements.txt
   ```

3. Otvoriti `istanbul_cene_stanova.ipynb` (u VS Code-u ili komandom `jupyter notebook`) i pokrenuti sve ćelije redom (*Run All*).

Izvršavanje celog notebook-a traje oko sat i po (mereno na računaru sa 8 procesorskih jezgara). Najduže traju pretrage podešavanja za SVR i Gradient Boosting i obučavanje stacking ansambla (stavke 4, 5 i 7). Rezultati svih ćelija su već sačuvani u notebook-u, pa se mogu pregledati i bez pokretanja.

Notebook se pokreće iz korenskog foldera repozitorijuma, jer podatke učitava sa relativne putanje `data/istanbul_house_prices_202x.csv`, a pomoćne funkcije iz fajla `pomocne.py` u istom folderu.

## Ponovljivost eksperimenta

- Sve slučajne operacije (podela na trening i test, validacione podele, kodiranje kvarta, modeli, *bootstrap* ponavljanja, premeštanje kod permutacione važnosti, SHAP) koriste `RANDOM_STATE = 42`, pa svako pokretanje daje iste rezultate. Izuzetak je kolona „vreme obučavanja", koja zavisi od računara.
- Verzije biblioteka na kojima je projekat rađen navedene su u `requirements.txt`.
- Test skup se izdvaja na početku i ne koristi se u analizi, pripremi podataka ni izboru modela. Prvi put se koristi u stavci 7, za završnu ocenu dva unapred izabrana modela. U stavci 8 služi samo za objašnjenje tih rezultata, a modeli se posle toga ne menjaju.
