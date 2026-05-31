# Credit Card Fraud Detection — PyTorch

**Dataset:** [Kaggle — ULB MLG Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

---

## 1. Opis problema

Detekcija finansijskih prevara jedan je od najznačajnijih problema u primenjenoj mašinskom učenju. Cilj ovog projekta je izgradnja i poređenje različitih arhitektura dubokih neuronskih mreža za binarnu klasifikaciju kreditnih transakcija kao legitimnih ili fraudulentnih.

Glavni izazov predstavlja ekstremna nebalansiranost klasa — samo 0.17% transakcija su prevare — što zahteva posebne tehnike tokom preprocessinga i treninga. Kao primarna metrika evaluacije koristi se PR-AUC (Precision-Recall Area Under Curve), koja je pouzdanija od accuracy i ROC-AUC u slučajevima ekstremnog ibalansa klasa.

---

## 2. Podaci

### Izvor
Dataset je javno dostupan na Kaggle platformi: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

### Struktura
- **284,807** transakcija, **31 feature**, **1 ciljna promenljiva** (Class)
- Varijable V1–V28 su rezultat PCA transformacije originalnih podataka (iz razloga privatnosti)
- Varijable Time i Amount nisu transformisane
- **492 fraud transakcija** (0.17%) — ekstremno nebalansirani podaci

### Analiza (EDA)
- Nema nedostajućih vrednosti; 1,081 duplikata (zadržani jer sadrže i fraud i legit primere)
- Mann-Whitney U test i Cohen's d mera identifikovali su **V17, V14, V12 i V10** kao najdiskriminativnije varijable
- Fraud transakcije imaju statistički značajno različite distribucije za 27 od 30 varijabli
- Amount distribucija je desno-asimetrična; fraud transakcije imaju nižu medijanu iznosa

### Preprocessing
- **Time** transformisan u ciklične feature: `Time_sin` i `Time_cos` (sin/cos projekcija)
- **Amount** log-transformisan (`log1p`) i skaliran `RobustScaler`-om (otporan na outliere)
- **Split:** 70% train / 15% validation / 15% test (stratifikovano)
- **Balansiranje klasa** — tri pristupa:
  - Class Weight: `pos_weight = 578.5` u BCE loss funkciji
  - SMOTE: sintetičko generisanje fraud uzoraka (`sampling_strategy=0.1`)
  - SMOTE + Undersampling: kombinacija SMOTE i RandomUnderSampler

---

## 3. Arhitektura modela

### Baseline MLP
Jednostavna fully-connected mreža sa tri skrivena sloja:
```
Linear(31→64) → ReLU → Dropout(0.3)
Linear(64→32) → ReLU → Dropout(0.3)
Linear(32→16) → ReLU → Dropout(0.3)
Linear(16→1)  → logit
```
Ukupno: **4,673 parametara**

### Deep BN MLP
Dublja mreža sa Batch Normalization slojevima i Kaiming inicijalizacijom:
```
Linear(31→256) → BN → ReLU → Dropout(0.2)
Linear(256→128) → BN → ReLU → Dropout(0.2)
Linear(128→64) → BN → ReLU → Dropout(0.2)
Linear(64→32) → BN → ReLU → Dropout(0.2)
Linear(32→1)  → logit
```

### ResNet MLP
Arhitektura sa residual (skip) konekcijama inspirisana originalnom ResNet arhitekturom. Svaki `ResidualBlock` sabira transformisani ulaz sa originalnim ulazom, čime se rešava problem nestajućeg gradijenta u dubokim mrežama.

### Wider MLP
Šira mreža sa ELU aktivacijom umesto ReLU. ELU za razliku od ReLU ne "ubija" neurone za negativne vrednosti, što doprinosi stabilnijem treningu.

### Autoencoder
Unsupervised model treniran isključivo na legitimnim transakcijama. Sastoji se od Encoder-a koji kompresuje ulaz u latentni prostor dimenzije 8, i Decoder-a koji rekonstruiše originalni ulaz. Fraud transakcije se detektuju na osnovu visoke rekonstrukcijske greške (MSE).

---

## 4. Trening

### Opšte postavke
- **Optimizer:** Adam (`lr=1e-3`, `weight_decay=1e-4`)
- **Loss funkcija:** `BCEWithLogitsLoss` (numerički stabilnija varijanta BCE)
- **Batch size:** 256
- **Early stopping:** praćenje val PR-AUC, `patience=12-20` epoha
- **Checkpoint:** čuva se best model tokom treninga, ne poslednji

### Learning rate scheduler
- **ReduceLROnPlateau** (default): smanjuje LR za 50% ako nema napretka 5 epoha
- **CosineAnnealingLR** (Wider MLP): LR pada po kosinus krivoj od `1e-3` do `1e-6`

### Reproduktibilnost
Seed je postavljen pre svakog modela:
```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.backends.cudnn.deterministic = True
```

### Balansiranje podataka
Svi napredni modeli koriste SMOTE tehniku koja se pokazala kao najefikasnija u baseline eksperimentu.

---

## 5. Analiza osetljivosti i hiperparametarska optimizacija

Tokom razvoja projekta testirane su sledeće varijacije:

**Balansiranje klasa:**
- Class Weight, SMOTE i SMOTE+Undersampling poređeni na istoj arhitekturi
- SMOTE se pokazao kao najefikasniji po PR-AUC metrici

**Loss funkcija:**
- Testiran Focal Loss (`gamma=2.0`, `alpha=0.25`) — nestabilnost treninga uz SMOTE
- Zamena sa `BCEWithLogitsLoss` stabilizovala trening i poboljšala rezultate

**Arhitektura:**
- Baseline: `[64, 32, 16]`, `dropout=0.3`
- Napredni modeli: `[256, 128, 64, 32]`, `dropout=0.2` — više kapaciteta, blaža regularizacija

**Scheduler:**
- `ReduceLROnPlateau` generalno bolji od `CosineAnnealingLR` na ovom datasetu
- Cosine scheduler previše agresivno smanjuje LR pre nego što model konvergira

---

## 6. Rezultati evaluacije

### Svi modeli — test skup

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|
| **Deep BN MLP** | 0.9533 | **0.8269** | 0.7937 | 0.9615 | 0.6757 | 50 | 2 | 24 |
| ResNet MLP | 0.9679 | 0.8158 | 0.8031 | 0.9623 | 0.6892 | 51 | 2 | 23 |
| MLP + SMOTE | 0.9525 | 0.8107 | 0.8310 | 0.9344 | 0.7703 | 57 | 4 | 17 |
| Wider MLP | 0.9680 | 0.8068 | 0.8056 | 0.8286 | 0.7838 | 58 | 12 | 16 |
| MLP + SMOTE+Under | 0.9522 | 0.7875 | **0.8451** | 0.8824 | **0.8108** | **60** | 8 | **14** |
| MLP + Class Weight | 0.9653 | 0.7581 | 0.8392 | 0.8696 | 0.8108 | 60 | 9 | 14 |
| Autoencoder | 0.9530 | 0.1468 | 0.2521 | 0.3333 | 0.2027 | 15 | 30 | 59 |

### Ključni nalazi
- **Deep BN MLP** postiže najviši PR-AUC (0.8269) i najveću preciznost (0.9615)
- **MLP + SMOTE+Under** postiže najviši F1 (0.8451) i najmanji broj propuštenih prevara (FN=14)
- **Autoencoder** daleko zaostaje — unsupervised pristup nije konkurentan supervised modelima

---

## 7. Diskusija

### Balansiranje vs. arhitektura
Rezultati pokazuju da **kvalitet podataka i pristup balansiranju imaju veći uticaj od složenosti arhitekture**. Jednostavan baseline MLP sa SMOTE+Undersampling (F1=0.845) nadmašuje napredne arhitekture po F1 metrici i broju pronađenih prevara.

### Trade-off između preciznosti i odziva
Napredne arhitekture (Deep BN MLP, ResNet MLP) postižu visoku preciznost (>96%) ali nizak recall (~68-69%), dok baseline modeli postižu bolji recall uz nešto više lažnih alarma. U bankarskom scenariju gde je svaka propuštena prevara direktan finansijski gubitak, **MLP + SMOTE+Under predstavlja optimalan kompromis** — pronalazi 60 od 74 prevara uz samo 8 lažnih alarma.

### Autoencoder kao anomaly detector
Separation ratio od 28x (fraud MSE / legitimna MSE) potvrđuje da autoencoder uspešno razlikuje prevare od legitimnih transakcija u latentnom prostoru. Međutim, niska F1 vrednost (0.25) pokazuje da threshold-based klasifikacija nije dovoljno precizna za praktičnu primenu.

### Ograničenja
- Dataset je anonimizovan PCA transformacijom, što onemogućava feature engineering
- Varijabilnost rezultata između pokretanja uprkos fiksnom seedu, zbog nedeterminizma GPU operacija
- Sintetički SMOTE primeri možda ne reflektuju realnu distribuciju fraud transakcija

---

## 8. Zaključak

Projekat demonstrira kompletan pipeline za detekciju finansijskih prevara koristeći PyTorch. Glavna saznanja su:

1. **PR-AUC je adekvatna metrika** za evaluaciju modela na ekstremno nebalansiranim podacima
2. **SMOTE tehnika** se pokazala kao najefikasniji pristup tretmanu nebalansiranosti — superiornija od class weighting i SMOTE+undersampling po PR-AUC
3. **Napredne arhitekture** (BN, ResNet) poboljšavaju PR-AUC ali ne i recall u poređenju sa baseline modelima
4. **MLP + SMOTE+Under** je praktično najprimenljiviji model — minimalan broj propuštenih prevara uz prihvatljiv broj lažnih alarma
5. **Unsupervised autoencoder** nije konkurentan supervised pristupima, ali potvrđuje da fraud transakcije imaju distinktivne obrasce u latentnom prostoru

---

## Pokretanje

### Kaggle (preporučeno)
1. Dodaj dataset: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Pokreni **Run All**

### Lokalno
```bash
pip install torch numpy pandas scikit-learn imbalanced-learn matplotlib seaborn joblib
jupyter notebook notebook.ipynb
```

## Tehnologije
Python · PyTorch · scikit-learn · imbalanced-learn · NumPy · Pandas · Matplotlib · Seaborn
