# Klasyfikacja guzów mózgu na obrazach MRI

> **English summary:** Classification of single brain MRI slices into four classes (glioma, meningioma, pituitary tumor, no tumor) on the BRISC 2025 dataset. The repository contains a research notebook (data cleaning, grouping of similar images, training and evaluation of three models) and a Gradio interface that returns the predicted class, the class probabilities and an explanation map (Grad-CAM for the neural networks, SHAP for the random forest).

> **Uwaga:** aplikacja demonstracyjna, przeznaczona do celów badawczych i edukacyjnych. Diagnozę stawia wyłącznie lekarz.

## Co robi projekt

Modele przypisują pojedynczy przekrój obrazu rezonansu magnetycznego (MRI) mózgu do jednej z czterech klas:

- glejak (glioma),
- oponiak (meningioma),
- guz przysadki (pituitary tumor),
- brak guza (no tumor).

Interfejs pokazuje też mapę wyjaśnienia, czyli obszary obrazu, które miały największy wpływ na decyzję modelu.

W projekcie znajdują się:

- las losowy (zespół drzew decyzyjnych) na cechach HOG (histogram zorientowanych gradientów, czyli opis kierunków krawędzi na obrazie),
- własna sieć konwolucyjna (CNN, czyli sieć neuronowa do analizy obrazów) trenowana od podstaw, o 1,28 mln parametrów,
- EfficientNetV2-S (gotowa architektura sieci, ok. 22 mln parametrów) z wagami wstępnie wytrenowanymi na zbiorze ImageNet i dotrenowana na obrazach MRI (uczenie transferowe, czyli wykorzystanie wiedzy zdobytej na innym, dużym zbiorze obrazów),
- model bazowy, który zawsze wskazuje najczęstszą klasę i służy jako punkt odniesienia,
- eksperymenty kontrolne: EfficientNetV2-S z losowymi wagami oraz las losowy na osadzeniach, czyli liczbowych opisach obrazów wyznaczonych przez sieć EfficientNetV2B0; pokazują one, ile wyniku pochodzi z samej architektury, ile ze wstępnego wytrenowania, a ile z jakości cech,
- Grad-CAM, czyli mapa pokazująca obszary obrazu, które wpłynęły na wynik sieci,
- SHAP (wartości Shapleya, które przypisują każdej cesze udział w decyzji modelu), użyty do wyjaśnień lasu losowego; udziały cech HOG są sumowane w komórkach siatki 7 × 7 i pokazane jako mapa,
- interfejs graficzny w Gradio (bibliotece do tworzenia aplikacji webowych w Pythonie), w którym można wybrać model.

## Zawartość repozytorium

| Plik | Opis |
| --- | --- |
| `ClassificationResearch.ipynb` | czyszczenie danych, grupowanie podobnych obrazów, trenowanie i ocena modeli, zapis modeli i pliku konfiguracyjnego |
| `ClassificationSystem.ipynb` | interfejs do klasyfikacji obrazów za pomocą wytrenowanych modeli |
| `requirements.txt` | wersje bibliotek użytych w eksperymentach |
| `brisc_manual_exclusions.csv` | lista 77 plików podobnych do tomografii komputerowej, usuniętych ze zbioru ręcznie |
| `leak_review_brisc_clean.csv` | wyniki ręcznego przeglądu obrazów testowych (obraz testowy i decyzja: ten sam pacjent, inny pacjent, niepewne) |
| `images/` | zrzuty ekranu i mapy wyjaśnień pokazane w tym pliku |

## Dane

Wykorzystany został zbiór **BRISC 2025**: [Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025).

- 6000 obrazów MRI w sekwencji T1 z kontrastem (pobrane archiwum zawiera 6001 plików),
- oryginalny podział: 5000 obrazów treningowych i 1000 testowych,
- cztery klasy i trzy płaszczyzny obrazowania (osiowa, czołowa, strzałkowa),
- brak identyfikatorów pacjentów.

Do dopasowania identyfikatorów pacjentów notatnik badawczy używa dodatkowo zbioru **Figshare** ([brain tumor dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)): 3064 obrazy T1 z kontrastem od 233 pacjentów, z identyfikatorem pacjenta przy każdym obrazie.

Oba zbiory trzeba pobrać samodzielnie. Repozytorium zawiera kod i niewielkie pliki pomocnicze. Warunki użycia danych są podane na stronach zbiorów.

Cytowanie:

- Fateh, A. i in., *BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification*, Scientific Data 13, 361 (2026), [doi:10.1038/s41597-026-06753-y](https://doi.org/10.1038/s41597-026-06753-y).
- Cheng, J. i in., *Enhanced performance of brain tumor classification via tumor region augmentation and partition*, PLOS ONE 10(10): e0140381 (2015), [doi:10.1371/journal.pone.0140381](https://doi.org/10.1371/journal.pone.0140381).

## Środowisko

Notatniki zostały przygotowane w Google Colab (karta graficzna T4). Użyto m.in.: TensorFlow 2.21.0 z Keras 3.13.2, scikit-learn 1.6.1, scikit-image 0.25.2, OpenCV 5.0.0.93, Albumentations 2.0.8, SHAP 0.54.1 i Gradio 6.30.0. Pełna lista wersji znajduje się w `requirements.txt`, a brakujące biblioteki instaluje pierwsza komórka każdego notatnika.

## Jak uruchomić

### 1. Przygotowanie danych

1. Utwórz na swoim Dysku Google folder projektu, np. `MyDrive/MRI_project`.
2. Pobierz zbiór BRISC 2025 z Kaggle i rozpakuj go do `MRI_project/data/brisc2025`. Notatnik przegląda ten folder rekurencyjnie: nazwa folderu bezpośrednio nad obrazem określa klasę (`glioma`, `meningioma`, `no_tumor`, `pituitary`), a słowo `train` lub `test` w nazwie pliku określa część zbioru. Oryginalna struktura zbioru spełnia oba warunki.
3. Pobierz zbiór Figshare i umieść pliki w `MRI_project/data/figshare`.
4. Skopiuj do `MRI_project` pliki `brisc_manual_exclusions.csv` i `leak_review_brisc_clean.csv`.
5. Otwórz `ClassificationResearch.ipynb` w Google Colab i w komórce zaczynającej się od `PROJECT_DIR =` wpisz ścieżkę do folderu projektu, np. `/content/drive/MyDrive/MRI_project`. Pozostałe ścieżki są wyliczane z `PROJECT_DIR`.

### 2. Trenowanie modeli

1. Włącz kartę graficzną (GPU, przyspiesza trenowanie): *Środowisko wykonawcze → Zmień typ środowiska wykonawczego*.
2. W komórce z ustawieniami (zawiera `RANDOM_STATE = 42`) ustaw `RETRAIN_RF`, `RETRAIN_CNN` i `RETRAIN_TRANSFER` na `True`, aby przy pierwszym uruchomieniu wytrenować wszystkie trzy modele.
3. Uruchom komórki po kolei. Notatnik czyści dane, grupuje podobne obrazy, trenuje i ocenia modele.
4. Wytrenowane modele zapisują się w folderze projektu:
   - `rf_hog_brisc_clean.joblib` (las losowy na cechach HOG),
   - `best_custom_cnn_brisc_clean.keras` (własna CNN),
   - `best_transfer_phase2_EfficientNetV2S_brisc_clean.keras` (EfficientNetV2-S),
   - `label_encoder_brisc_clean.joblib` (zamiana nazw klas na liczby),
   - `demo_config_brisc_clean.json` (plik konfiguracyjny: nazwy klas, rozmiar obrazu, parametry HOG, nazwy plików modeli, model domyślny).

Wagi modeli (pliki z tym, czego sieci się nauczyły) powstają w tym kroku i zajmują odpowiednio 55,9 MB (las losowy), 15,5 MB (własna CNN) i 233,0 MB (EfficientNetV2-S).

### 3. Interfejs

1. Otwórz `ClassificationSystem.ipynb` w Google Colab. Karta graficzna przyspiesza działanie sieci.
2. W komórce z importami (zawiera `PROJECT_DIR =`) wpisz tę samą ścieżkę do folderu projektu. Notatnik wczytuje z niego `demo_config_brisc_clean.json` oraz pliki modeli wymienione w punkcie 2.4, więc zbiorów danych do tego kroku nie potrzebuje.
3. Uruchom komórki po kolei. Gradio wyświetla interfejs w notatniku oraz tymczasowy publiczny link (ważny do tygodnia), pod którym interfejs otwiera się w nowej karcie. Każdy, kto zna ten link, może korzystać z interfejsu, dlatego warto go nie udostępniać.
4. Wgraj obraz MRI w formacie JPG lub PNG, wybierz model z listy (`EfficientNetV2S`, `Custom CNN` albo `RF + HOG`; domyślnie `EfficientNetV2S`) i kliknij **Classify**. Interfejs zwraca klasę, prawdopodobieństwa czterech klas i mapę wyjaśnienia (Grad-CAM dla sieci, SHAP dla lasu losowego).
5. Ostatnia komórka to test zgodności przetwarzania obrazów: porównuje wynik przetwarzania w interfejsie z obrazami zapisanymi przez notatnik badawczy dla 50 obrazów testowych. Wymaga plików `preprocessed_data_brisc_clean.csv` i `data_preprocessed_224x224_clahe_brisc_clean.zip` z kroku 2 oraz oryginalnych obrazów w ścieżkach zapisanych w pliku CSV, więc można ją pominąć.

Czas pełnej obsługi jednego obrazu (przetwarzanie, predykcja i mapa wyjaśnienia) w Colab z kartą T4: 0,11 s dla własnej CNN, 0,96 s dla lasu losowego (liczonego na procesorze) i 1,80 s dla EfficientNetV2-S.

## Metodyka

- **Czyszczenie danych.** Ręcznie przejrzano wszystkie 6001 obrazów i usunięto 77 obrazów podobnych do tomografii komputerowej (CT). Następnie usunięto 60 dokładnych duplikatów (wykrytych skrótem MD5, który jest identyczny dla identycznych plików) oraz 84 obrazy treningowe o identycznym skrócie percepcyjnym (pHash, czyli skrócie obliczanym z wyglądu obrazu) jak jakiś obraz testowy. Pobrany zbiór zawierał te duplikaty mimo deklaracji autorów o ich usunięciu. Po czyszczeniu zostało 5780 obrazów.
- **Przetwarzanie obrazów.** Każdy obraz jest kadrowany do głowy (progowanie metodą Otsu, czyli automatyczny wybór progu jasności oddzielającego głowę od tła), poprawiany metodą CLAHE (adaptacyjne wyrównanie histogramu z ograniczeniem kontrastu, które uwydatnia lokalne szczegóły bez nadmiernego wzmacniania szumu), uzupełniany czarnymi pikselami do kwadratu i skalowany do 224 × 224 pikseli. Te same kroki wykonuje interfejs dla wgranego obrazu.
- **Grupowanie podobnych obrazów.** W zbiorze brakuje identyfikatorów pacjentów, więc sąsiednie przekroje jednego badania mogą trafić jednocześnie do zbioru treningowego i testowego. Taki wyciek danych (przedostanie się informacji ze zbioru testowego do treningu) zawyża wyniki. Dlatego podobne obrazy zgrupowano na podstawie osadzeń EfficientNetV2B0 (klasteryzacja aglomeracyjna z progiem odległości kosinusowej 0,04), usunięto 519 obrazów treningowych z grup zawierających obraz testowy, a zbiór walidacyjny wydzielono z zachowaniem grup (StratifiedGroupKFold). Ostateczne zbiory liczą 3574 obrazy treningowe, 708 walidacyjnych i 979 testowych.
- **Podzbiór pacjentów nieobecnych w zbiorze treningowym.** Z 979 obrazów testowych wyodrębniono 278, które według wyszukiwania podobnych obrazów, ręcznego przeglądu i identyfikatorów pacjentów ze zbioru Figshare najprawdopodobniej pochodzą od pacjentów, których nie ma w danych treningowych. Modele oceniono na pełnym zbiorze testowym i na tym podzbiorze.
- Decyzje o modelach opierały się na zbiorze walidacyjnym, czyli na danych wydzielonych do wyboru ustawień.
- Powtarzalność wyników została sprawdzona dla trzech ziaren losowych (liczb ustalających przebieg losowania): 42, 7 i 123. Wyniki w tym pliku pochodzą z ziarna 42.
- Porównania wykorzystują przedziały ufności 95% (zakres, w którym z dużym prawdopodobieństwem mieści się prawdziwa wartość metryki) wyznaczone metodą bootstrap, czyli wielokrotnym losowaniem obrazów testowych ze zwracaniem, oraz test McNemara z poprawką Holma, która zaostrza próg istotności przy wielu porównaniach. Testy traktują obrazy jako niezależne, choć zbiór zawiera przekroje tych samych badań, więc wartości p mają charakter przybliżony.

## Wyniki

Poniższe tabele pokazują wyniki na oczyszczonym zbiorze testowym (979 obrazów) i na podzbiorze pacjentów nieobecnych w zbiorze treningowym (278 obrazów). W nawiasach podano przedział ufności 95%.

*Balanced accuracy* to średnia skuteczność liczona osobno dla każdej klasy, dzięki czemu mniej liczne klasy mają taką samą wagę; model bazowy uzyskuje 0,250, czyli 1/4. *Macro-F1* to średnia wartości F1 obliczonych osobno dla każdej klasy, a F1 łączy w jedną liczbę precyzję (ile wskazań klasy było trafnych) i czułość (ile przypadków klasy zostało wykrytych).

| Model | Balanced accuracy, pełny zbiór testowy | Macro-F1, pełny zbiór testowy | Balanced accuracy, podzbiór | Macro-F1, podzbiór |
| --- | --- | --- | --- | --- |
| Model bazowy (najczęstsza klasa) | 0,250 | 0,117 | 0,250 | 0,026 |
| Las losowy na cechach HOG | 0,785 (0,765–0,807) | 0,758 | 0,652 (0,581–0,719) | 0,498 |
| Własna CNN | 0,857 (0,836–0,875) | 0,835 | 0,772 (0,721–0,815) | 0,671 |
| EfficientNetV2-S | 0,958 (0,946–0,968) | 0,952 | 0,916 (0,874–0,949) | 0,877 |

Wykrywanie guza (dowolny guz kontra brak guza). *Czułość* to odsetek obrazów z guzem rozpoznanych jako guz, a *swoistość* to odsetek obrazów bez guza rozpoznanych jako brak guza. Pominięty guz jest najpoważniejszym błędem systemu diagnostycznego, dlatego czułość ma osobną kolumnę.

| Model | Czułość, pełny zbiór | Swoistość, pełny zbiór | Czułość, podzbiór | Swoistość, podzbiór |
| --- | --- | --- | --- | --- |
| Las losowy na cechach HOG | 0,959 | 0,955 | 0,845 | 0,914 |
| Własna CNN | 0,935 | 0,985 | 0,759 | 0,966 |
| EfficientNetV2-S | 0,987 | 1,000 | 0,950 | 1,000 |

Eksperymenty kontrolne. Pokazują, skąd bierze się przewaga EfficientNetV2-S nad własną CNN i nad lasem losowym.

| Eksperyment | Balanced accuracy, pełny zbiór | Balanced accuracy, podzbiór | Czułość wykrywania guza, pełny zbiór |
| --- | --- | --- | --- |
| EfficientNetV2-S z wagami z ImageNet | 0,958 (0,946–0,968) | 0,916 (0,874–0,949) | 0,987 |
| EfficientNetV2-S z losowymi wagami | 0,945 (0,932–0,957) | 0,888 (0,845–0,922) | 0,962 |
| Własna CNN, wagi z ostatniej epoki (ponowne trenowanie) | 0,856 (0,833–0,875) | 0,769 (0,721–0,811) | 0,936 |
| Własna CNN, wagi z najniższą stratą walidacyjną (ponowne trenowanie) | 0,862 (0,841–0,880) | 0,796 (0,763–0,828) | 0,943 |
| Las losowy na osadzeniach EfficientNetV2B0 | 0,823 (0,803–0,843) | 0,728 (0,672–0,779) | 0,948 |
| Las losowy na cechach HOG | 0,785 (0,765–0,807) | 0,652 (0,581–0,719) | 0,959 |

Najważniejsze obserwacje:

- EfficientNetV2-S osiągnął najwyższy wynik na obu zbiorach. Wszystkie pary modeli różnią się istotnie statystycznie dla każdego z trzech ziaren, a odchylenie standardowe balanced accuracy między ziarnami wynosi najwyżej 0,007 na pełnym zbiorze testowym i 0,015 na podzbiorze.
- Przewaga EfficientNetV2-S nad własną CNN wynosi 0,101 (0,084–0,121) na pełnym zbiorze testowym i 0,144 (0,110–0,180) na podzbiorze. Wersja z losowymi wagami uzyskuje 0,945 i 0,888, więc większość przewagi pochodzi z architektury i procedury treningu. Wstępne wytrenowanie dodaje 0,013 (0,000–0,027) balanced accuracy na pełnym zbiorze testowym i wyraźniej poprawia wykrywanie guza (czułość 0,987 wobec 0,962).
- Na podzbiorze pacjentów nieobecnych w zbiorze treningowym wszystkie modele wypadają gorzej niż na pełnym zbiorze testowym. Różnica wskazuje na wyciek danych, ale podzbiór składa się z obrazów odmiennych od treningowych, które mogą być trudniejsze także z innych powodów, więc stanowi ona wskazówkę wymagającą ostrożnej interpretacji.
- Oryginalny podział BRISC zawyża wyniki. EfficientNetV2-S wytrenowany na oryginalnym podziale, bez czyszczenia, osiąga accuracy 0,988 i balanced accuracy 0,990 (0,983–0,995), a na podziale z tego projektu odpowiednio 0,951 i 0,958. Wśród 104 obrazów testowych dopasowanych do identyfikatorów pacjentów ze zbioru Figshare 97 (93%) pochodzi od pacjenta, który ma obrazy także w oryginalnym zbiorze treningowym. Wyniki 98–99% uzyskane na oryginalnym podziale warto więc porównywać tylko z wynikami, w których kontrolowano pacjentów.
- Błąd „guz sklasyfikowany jako brak guza” dotyczył niemal wyłącznie oponiaków: wszystkie 35 takich błędów lasu losowego, 54 z 55 błędów własnej CNN i wszystkie 11 błędów EfficientNetV2-S. Prawie wszystkie wystąpiły na podzbiorze pacjentów nieobecnych w zbiorze treningowym.

## Zrzuty ekranu

Interfejs po uruchomieniu: pole na obraz, lista modeli i przycisk **Classify**.

![Interfejs po uruchomieniu](images/interfejs_start.png)

Wynik dla EfficientNetV2-S: przewidziana klasa, prawdopodobieństwa czterech klas i mapa Grad-CAM.

![Wynik klasyfikacji z mapą Grad-CAM](images/interfejs_wynik_efficientnetv2s.png)

### Mapy wyjaśnień

Na górze każdego rysunku widać obraz z klasą rzeczywistą, przewidzianą i prawdopodobieństwem, na dole mapę wyjaśnienia, w której czerwone obszary miały największy wpływ na decyzję. Ramka zielona oznacza poprawną klasyfikację, czerwona błędną. Mapy oceniono wzrokowo na kilku przykładach, więc wnioski mają charakter ilustracyjny.

**Las losowy na cechach HOG (SHAP).** Najsilniej oddziałujące komórki leżą często na brzegach obrazu lub poza mózgiem, także przy poprawnych klasyfikacjach. Mapa składa się z 7 × 7 komórek, więc wskazuje obszary o rozmiarze jednej komórki siatki.

![Mapy SHAP dla lasu losowego](images/mapy_shap_las_losowy_hog.png)

**Własna CNN (Grad-CAM).** Mapy łączą obszary w pobliżu guza z obszarami na brzegach obrazu i poza mózgiem.

![Mapy Grad-CAM dla własnej CNN](images/mapy_gradcam_wlasna_cnn.png)

**EfficientNetV2-S (Grad-CAM).** Podświetlone obszary leżą głównie wewnątrz mózgu, a brzegi obrazu są podświetlane rzadko. Mapy są grubsze, bo powstają z map cech o rozmiarze 7 × 7.

![Mapy Grad-CAM dla EfficientNetV2-S](images/mapy_gradcam_efficientnetv2s.png)

Obrazy MRI na zrzutach pochodzą ze zbioru BRISC 2025 (Fateh i in., 2026).

## Ograniczenia

- Obrazy w zbiorze pochodzą z różnych źródeł i różnią się kadrowaniem, kontrastem oraz aparaturą. Informacji o skanerach i parametrach badań brakuje, więc model może uczyć się cech zależnych od źródła obrazu.
- Wyniki dotyczą zbioru BRISC (jeden zbiór, jeden podział na zbiory, brak zewnętrznego zbioru testowego). Działanie na obrazach z innych placówek wymaga osobnego sprawdzenia.
- W zbiorze brakuje identyfikatorów pacjentów, więc podział na poziomie pacjentów jest niemożliwy. Podzbiór pacjentów nieobecnych w zbiorze treningowym jest przybliżeniem, opartym m.in. na ręcznym przeglądzie bez udziału radiologa, i dlatego wyniki na nim należy traktować jako oszacowanie optymistyczne. Jego skład klas różni się od pełnego zbioru testowego (51% oponiaków i 5% guzów przysadki), dlatego porównania opierają się na balanced accuracy.
- Interfejs klasyfikuje każdy obraz, który da się odczytać, także spoza dziedziny systemu (np. tomografię komputerową albo szum), bez odrzucania danych na podstawie prawdopodobieństwa. Pliki BMP i TIFF są odrzucane z komunikatem o nieobsługiwanym formacie, a plik tekstowy z rozszerzeniem `.png` kończy się ogólnym komunikatem o błędzie bez wskazania przyczyny.
- Prawdopodobieństwa pokazywane w interfejsie są wyjściami modeli bez kalibracji, więc mogą odbiegać od rzeczywistej szansy poprawności predykcji. Guz przysadki sklasyfikowany błędnie jako glejak z prawdopodobieństwem 0,88 pokazuje, że wysokie prawdopodobieństwo nie wyklucza błędu.
- Mapy wyjaśnień mają niską rozdzielczość (7 × 7 obszarów dla lasu losowego i EfficientNetV2-S) i zostały ocenione wyłącznie wzrokowo.
- Najpoważniejszy błąd, czyli pominięcie guza, dotyczył prawie wyłącznie oponiaków pacjentów nieobecnych w zbiorze treningowym.
- System klasyfikuje pojedyncze przekroje 2D. Segmentacja guza, walidacja kliniczna i ocena interfejsu z udziałem radiologów leżą poza zakresem projektu.
