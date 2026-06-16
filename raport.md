# 1. Wstęp

## 1.1. Opis problemu
Tradycyjne podejście do rynków finansowych zakłada, że ceny akcji odzwierciedlają wszystkie dostępne informacje, przez co przewidywanie ich ruchów na podstawie publicznych danych powinno być niemożliwe. W dobie cyfryzacji ogromny wpływ na wyceny spółek zyskały jednak nastroje inwestorów indywidualnych, dla których głównym miejscem wymiany opinii stał się serwis Twitter (obecnie X). 

Platforma ta generuje miliony wpisów dziennie, tworząc unikalny, ale niezwykle zanieczyszczony zbiór danych tekstowych (szum informacyjny, spam, boty, skrajne emocje). Głównym wyzwaniem z perspektywy Przetwarzania Języka Naturalnego (NLP) jest oczyszczenie tego szumu i wyekstrahowanie z niego użytecznego sygnału inwestycyjnego. Problem badawczy sprowadza się do pytania: czy modele uczenia maszynowego potrafią poprawnie zinterpretować nastroje tłumu na mikroblogach i czy te emocje faktycznie wyprzedzają realne przesunięcia cenowe na giełdzie?

## 1.2. Cel projektu
Głównym celem projektu jest zbudowanie potoku NLP i zbadanie zdolności predykcyjnej tweetów finansowych w odniesieniu do stóp zwrotu z akcji w oknach 1-, 3- oraz 7-dniowych. 

Aby kompleksowo sprawdzić możliwości analizy tekstu, zrealizowaliśmy i porównaliśmy dwa odmienne podejścia:

1. **Bezpośrednia klasyfikacja kierunku ceny:** Weryfikacja, czy tradycyjne algorytmy uczenia maszynowego (Regresja Logistyczna, XGBoost) oraz sieci neuronowe (MLP) zasilane wektorami słów (TF-IDF, GloVe) potrafią z samego tekstu i podstawowych danych rynkowych przewidzieć, do której z 5 klas (od silnych spadków po silne wzrosty) trafi dana spółka.
2. **Analiza sentymentu i badanie korelacji (Transformery):** Zastosowanie nowoczesnych modeli językowych (DistilBERT, FinBERT) do oceny wydźwięku tweetów, a następnie zderzenie uśrednionego nastroju tłumu z rzeczywistymi zachowaniami giełdy. Pozwala to przetestować hipotezy behawioralne, np. czy ulica ma rację, czy raczej pełni rolę wskaźnika kontrariańskiego (tłum kupuje na górce i panikuje w dołku).

# 2. Metody i Dane

## 2.1. Opis metod
Projekt opiera się na dwutorowym potoku analitycznym. Pierwszy tor to problem klasyfikacji wieloklasowej – sprawdzamy, czy na podstawie tekstu z Twittera i połączonych z nim danych giełdowych modele potrafią przewidzieć, w jakim kierunku podąży cena akcji. Zmienną objaśnianą są ciągłe stopy zwrotu, które na potrzeby klasyfikatorów zdyskretyzowaliśmy do pięciu przedziałów: od silnej bessy (spadek poniżej -2%), przez rynek neutralny, aż po silną hossę (wzrost powyżej 2%). Do oceny skuteczności tych modeli wykorzystaliśmy standardowe metryki: Accuracy (dokładność) oraz F1-score.

Drugi tor to analiza korelacyjna i behawioralna. Zamiast przypisywać sztywne klasy, uśredniamy sentyment wyciągnięty przez modele językowe dla każdego dnia sesyjnego i zderzamy go z rzeczywistymi ruchami cen, wykorzystując korelację rangową Spearmana. Pozwala to na płynną analizę siły powiązań między nastrojami internetowego tłumu a rzeczywistością giełdową.

## 2.2. Przegląd rozwiązań i technologie
Współczesna dziedzina Przetwarzania Języka Naturalnego (NLP) przeszła w ostatnich latach dynamiczną ewolucję, co bezpośrednio odzwierciedla zestawienie algorytmów zaimplementowanych w naszym badaniu. Tradycyjnym punktem odniesienia są wczesne metody bazujące na reprezentacji rzadkiej (TF-IDF), które połączyliśmy z klasycznymi algorytmami z biblioteki `Scikit-Learn`: Regresją Logistyczną oraz modelem drzewiastym XGBoost. Ich barierą technologiczną jest jednak ignorowanie semantyki oraz kolejności słów.

Kolejnym krokiem w rozwoju NLP są gęste, statyczne wektory osadzeń (Word Embeddings). Wykorzystaliśmy tu słownik `glove-twitter-100` (obsługiwany przez bibliotekę `Gensim`), który potrafi mapować relacje znaczeniowe w wielowymiarowej przestrzeni. Połączenie ich z nieliniowymi Sieciami Neuronowymi (MLP) pozwala na wyciąganie znacznie bardziej złożonych wniosków z tekstu.

Obecny stan wiedzy (State-of-the-Art) zdominowany jest jednak przez architekturę Transformer i potężne modele językowe (LLM). W oparciu o ekosystem `Hugging Face` i framework `PyTorch` wdrożyliśmy dwa takie rozwiązania: autorski wariant modelu DistilBERT poddany procesowi *fine-tuningu* na danych z Twittera, oraz FinBERT – zaawansowany model dziedzinowy uprzednio przetrenowany na milionach korpusów tekstów ekonomicznych.

## 2.3. Opis danych
Główny zbiór wykorzystany w projekcie pochodzi z platformy Kaggle i zawiera historyczne wpisy z Twittera dotyczące największych amerykańskich spółek giełdowych (m.in. Apple, Amazon, Google). Po procesie oczyszczenia z uszkodzonych wierszy i braków wyselekcjonowaliśmy ponad 27 tysięcy w pełni zsynchronizowanych obserwacji. 

Każdy ostateczny rekord składa się z treści tweeta oraz precyzyjnie dopasowanych do niego danych z konkretnej sesji giełdowej (cena zamknięcia, zmienność historyczna, wolumen obrotu). Zmienne liczbowe o bardzo dużej wariancji (jak wolumen) zostały znormalizowane przy użyciu `StandardScaler`, aby ich ogromne wartości nie dominowały wag podczas uczenia modeli klasyfikacyjnych.

## 2.4. Preprocessing językowy
Z powodu specyfiki szumu informacyjnego na mikroblogach, pierwszą fazą preprocessingu było rygorystyczne czyszczenie tekstów przy użyciu wyrażeń regularnych: usunięto tagi retweetów (RT), linki URL, wzmianki użytkowników (@) oraz znaki nieniosące znaczenia.

Następnie wdrożyliśmy zoptymalizowany, podwójny potok przetwarzania, dostosowany do wymogów wejściowych konkretnych architektur:
* **Dla reprezentacji częstotliwościowych (TF-IDF):** Przy użyciu biblioteki `nltk` wykonaliśmy precyzyjną tokenizację, odfiltrowaliśmy stop-words oraz zastosowaliśmy lematyzację (sprowadzenie wyrazów do formy słownikowej). Zabieg ten radykalnie zmniejszył wymiarowość macierzy i zredukował szum.
* **Dla wektorów statycznych (GloVe):** Usunęliśmy stop-words, aby zapobiec rozmyciu sentymentu podczas uśredniania wektorów poszczególnych słów do wektora zdania. Celowo zrezygnowaliśmy jednak z lematyzacji, aby nie utracić unikalnych odcieni semantycznych przypisanych różnym formom czasowników i rzeczowników, na których trenowany był słownik GloVe.
* **Dla modeli językowych (DistilBERT, FinBERT):** Pozostawiliśmy naturalną strukturę zdań i nie usuwaliśmy stop-wordsów. Algorytmy z rodziny Transformer opierają się na mechanizmie uwagi (Attention), dlatego pełny kontekst gramatyczny i naturalna kolejność słów są im niezbędne do prawidłowego odczytywania intencji.

# 3. Wyniki

## 3.1. Wyniki bezpośredniej klasyfikacji (Direct Classification)
W pierwszej fazie eksperymentów przetestowaliśmy zdolność modeli uczenia maszynowego do bezpośredniego prognozowania jednej z pięciu klas stóp zwrotu. Do ewaluacji wykorzystano metrykę Accuracy (dokładność) oraz F1-score, która stanowi optymalny balans pomiędzy precyzją (Precision) a czułością (Recall) w przypadku naturalnie niezbalansowanych klas rynkowych. Wyniki zestawiono w Tabeli 1.

| Algorytm Klasyfikacji | Preprocessing / Cechy | 1 Dzień (Acc / F1) | 3 Dni (Acc / F1) | 7 Dni (Acc / F1) |
| :--- | :--- | :---: | :---: | :---: |
| Regresja Logistyczna | TF-IDF | 56.8% / 0.52 | 45.5% / 0.46 | 50.3% / 0.49 |
| XGBoost (GPU) | TF-IDF | 50.0% / 0.35 | 23.5% / 0.16 | 21.3% / 0.16 |
| Regresja Logistyczna | TF-IDF + Dane rynkowe | 57.2% / 0.53 | 48.0% / 0.48 | 52.1% / 0.51 |
| Regresja Logistyczna | GloVe + Dane rynkowe | 50.2% / 0.37 | 33.5% / 0.32 | 36.7% / 0.34 |
| **Sieć Neuronowa (MLP)** | **GloVe + Dane rynkowe** | **75.0% / 0.74** | **70.3% / 0.70** | **84.5% / 0.84** |

Zestawienie powyższych danych prowadzi do fascynujących wniosków. Klasyczne modele bazujące na reprezentacji rzadkiej (TF-IDF) utrzymywały stabilną, choć przeciętną skuteczność rzędu 56-57% w oknie 1-dniowym. Zastosowanie potężnego algorytmu drzewiastego XGBoost zakończyło się niespodziewanym załamaniem skuteczności, zwłaszcza w dłuższych horyzontach (zaledwie 21.3% dla 7 dni). 

Co niezwykle istotne, implementacja statycznych, gęstych wektorów osadzeń (GloVe) w połączeniu z prostym modelem liniowym (Regresja Logistyczna) dała wynik słabszy niż dla metody TF-IDF. Dopiero zasilenie tymi wektorami nieliniowej Sieci Neuronowej (MLP) pozwoliło na deklasację pozostałych metod i osiągnięcie 75.0% dokładności dla okna 1-dniowego i aż 84.5% dla okna 7-dniowego. Udowadnia to, że reprezentacje semantyczne wymagają zaawansowanych architektur głębokiego uczenia do wyekstrahowania ukrytych zależności.

Równolegle, inferencja przy użyciu dziedzinowego modelu **FinBERT** ujawniła tzw. *paradoks sentymentu*. Jak pokazuje poniższe zestawienie, średnie dodatnie stopy zwrotu występowały po tweetach o wydźwięku negatywnym, podczas gdy skrajny optymizm zapowiadał spadki (szczególnie w oknie 3-dniowym):
* Sentyment **Negatywny**: +0.53% (1D) | +0.57% (3D) | +0.66% (7D)
* Sentyment **Pozytywny**: -0.16% (1D) | -0.47% (3D) | +0.08% (7D)

## 3.2. Korelacja z rynkiem – Wskaźnik kontrariański
Dalsza część badań opierała się na wyliczeniu korelacji rangowej Spearmana ($r_s$) między uśrednionym dziennym sentymentem a przyszłymi zachowaniami rynku. Zestawiliśmy klasyczny model rekurencyjny (LSTM) ze współczesnymi Transformerami (FinBERT, DistilBERT).

| Okno Czasowe | LSTM (Kaggle) | FinBERT | Autorski DistilBERT |
| :--- | :---: | :---: | :---: |
| 1 Dzień | 0.0077 (p=0.63) | -0.0156 (p=0.33) | **-0.0694** (p < 0.001) |
| 3 Dni | 0.0066 (p=0.68) | -0.0239 (p=0.14) | **-0.0402** (p = 0.01) |
| 7 Dni | 0.0300 (p=0.06) | -0.0125 (p=0.43) | -0.0175 (p=0.27) |

Analiza jednoznacznie wskazuje, że LSTM oraz branżowy FinBERT nie wygenerowały sygnałów o istotności statystycznej ($p > 0.05$). Przełomem okazał się poddany *fine-tuningowi* model DistilBERT, który odnalazł wysoce istotną, **ujemną korelację** w krótkich horyzontach (1-3 dni). Wynik ten ekonometrycznie udowadnia, że internetowy tłum myli się w punktach zwrotnych – skrajna euforia na mikroblogach zwiastuje spadki, a panika poprzedza odbicia cen (Wskaźnik kontrariański).

![Zdolność predykcyjna rynków: Porównanie korelacji Spearmana](wykres_korelacji_osobny.png)
![Istotność statystyczna (P-Value) modeli](wykres_pvalue_osobny.png)

## 3.3. Szoki informacyjne i demografia dyskusji
Postanowiliśmy sprawdzić, czy filtrowanie szumu informacyjnego poprawia zdolność predykcyjną modelu DistilBERT. Podział spółek na sektory wykazał, że dla branży dóbr konsumenckich (Consumer) korelacja nie istnieje ($p=0.659$). Wpisy na temat tych marek mają charakter czysto popkulturowy. Zjawisko wskaźnika kontrariańskiego ($r_s = -0.1150$) występuje wyłącznie w sektorze technologicznym (Tech), gdzie dyskusje prowadzą pasjonaci i inwestorzy detaliczni.

Dodatkowo odizolowaliśmy zjawisko tzw. **szoków informacyjnych** (górne 20% dni o najwyższym wolumenie tweetów). W warunkach podwyższonej uwagi tłumu, siła ujemnej korelacji 3-dniowej skoczyła z bazowego poziomu -0.0402 aż do **-0.1039** ($p=0.0038$). Udowadnia to, że wysoki wolumen dyskusji ułatwia modelom LLM ekstrakcję użytecznego sygnału.

## 3.4. Symulacja strategii inwestycyjnej (Backtesting)
Wykorzystując kontrariańską naturę sygnałów z modelu DistilBERT, przeprowadziliśmy historyczną symulację strategii inwestycyjnej: zajęcie pozycji długiej (Kup) w momentach ekstremalnego strachu na Twitterze oraz pozycji krótkiej (Sprzedaj) w dniach skrajnej euforii. 

![Symulacja Krzywej Kapitału: Strategia kontrariańska DistilBERT vs Szeroki Rynek](krzywa_kapitalu.png)

Jak ukazuje powyższy wykres, portfel sterowany sentymentem z potoku NLP był w stanie systematycznie akumulować dodatni kapitał, stanowiąc zyskowną alternatywę dla szerokiego rynku.

## 3.5. Weryfikacja pobocznych hipotez behawioralnych
W ramach projektu przetestowaliśmy również szereg innych hipotez z zakresu finansów behawioralnych. Sprawdziliśmy, czy tłum wykazuje tzw. "naiwne podążanie za trendem", próbując przewidzieć dzisiejszy sentyment na podstawie wczorajszej ceny – korelacja okazała się nieistotna statystycznie ($p > 0.47$). Nie znaleźliśmy również rzetelnych dowodów na występowanie "asymetrii strachu" (zwiększonej skuteczności modelu tylko w momentach rynkowej paniki). Zbadaliśmy także zależność samego wolumenu publikowanych wpisów od zmienności giełdowej. Choć zależność ta jest zauważalna ($p=0.02$), to jej siła ($r_s = 0.0369$) jest zbyt mała, aby same zliczenia tweetów, bez wykorzystania zaawansowanej analizy semantycznej, mogły pełnić funkcję radaru ryzyka.

# 4. Wnioski

Niniejszy projekt, łączący zaawansowane techniki Przetwarzania Języka Naturalnego (NLP) z analizą rynkową, udowodnił, że nieustrukturyzowane dane z platform mikroblogowych skrywają w sobie użyteczny sygnał predykcyjny. Jego ekstrakcja wymaga jednak zastosowania odpowiednich architektur sztucznej inteligencji oraz głębokiej świadomości zjawisk behawioralnych. 

Przeprowadzone eksperymenty pozwoliły na sformułowanie następujących wniosków:

1. **Reprezentacja tekstu a bariera modeli klasycznych:** Zderzenie metod opartych na częstotliwości z gęstymi osadzeniami obnażyło informacyjne limity tych pierwszych. Modele klasyczne zasilane macierzą TF-IDF potrafiły wychwycić jedynie część rynkowego sygnału. Choć nie zachowywały się całkowicie naiwnie (osiągając F1-score rzędu 0.3-0.4 dla klas innych niż dominująca), wyraźnie faworyzowały najczęściej występującą klasę "Neutralną", a ich ogólna skuteczność zatrzymała się na przeciętnym poziomie 50-57%. Skuteczne zdekodowanie rynkowych skrajności wymagało zastosowania gęstych wektorów semantycznych (GloVe). Połączenie ich z nieliniową Siecią Neuronową (MLP) pozwoliło na przełamanie tej bariery i drastyczny skok dokładności do poziomu nawet ponad 80%.
2. **Ekonometryczny dowód na zjawisko wskaźnika kontrariańskiego:** Zastosowanie poddanego procesowi *fine-tuningu* modelu z rodziny Transformer (DistilBERT) pozwoliło na odkrycie kluczowej, ujemnej korelacji pomiędzy sentymentem tłumu a przyszłymi cenami akcji. Wynik ten bezsprzecznie potwierdza założenia finansów behawioralnych – internetowa ulica z reguły myli się w rynkowych punktach zwrotnych. Skrajna euforia na Twitterze zwiastuje nadchodzące spadki (świadcząc o przegrzaniu rynku i tzw. owczym pędzie), podczas gdy ekstremalna panika stanowi wczesny sygnał do trwałego odbicia.
2. **Ekonometryczny dowód na zjawisko wskaźnika kontrariańskiego:** Zastosowanie poddanego procesowi *fine-tuningu* modelu z rodziny Transformer (DistilBERT) pozwoliło na odkrycie kluczowej, ujemnej korelacji pomiędzy sentymentem tłumu a przyszłymi cenami akcji. Wynik ten bezsprzecznie potwierdza założenia finansów behawioralnych – internetowa ulica z reguły myli się w rynkowych punktach zwrotnych. Skrajna euforia na Twitterze zwiastuje nadchodzące spadki (świadcząc o przegrzaniu rynku i tzw. owczym pędzie), podczas gdy ekstremalna panika stanowi wczesny sygnał do trwałego odbicia.
3. **Szum popkulturowy a demografia dyskusji:** Nasze badanie wykazało, że platformy społecznościowe nie są uniwersalnym źródłem wiedzy dla każdej branży. Sygnał kontrariański był wysoce istotny statystycznie wyłącznie dla sektora technologicznego, gdzie dyskusje bardzo często inicjują pasjonaci i inwestorzy detaliczni. W przypadku spółek z sektora konsumenckiego (np. Disney, Nike), wpisy stanowią niemal wyłącznie szum popkulturowy – opinie o filmach, butach czy polityce korporacyjnej, które nie mają niemal żadnego przełożenia na fundamentalną wycenę akcji.
4. **Katalizujące działanie szoków informacyjnych:** Równoległe testy dowiodły, że sam wolumen dyskusji (dzienna liczba tweetów) stanowi bardzo słaby i samodzielnie bezużyteczny wskaźnik zmienności. Odkryliśmy jednak zjawisko tzw. szoków informacyjnych. W dniach o anomalnie wysokiej liczbie wpisów (górne 20% sesji), siła predykcyjna modelu językowego rosła ponad dwukrotnie. Wyjątkowo wysoka aktywność tłumu krystalizuje ogólny nastroj, co znacznie ułatwia algorytmom wyposażonym w mechanizm uwagi (Attention) wyekstrahowanie czystej emocji z internetowego chaosu.

Podsumowując, zaimplementowany potok NLP udowodnił, że tradycyjne założenia Hipotezy Rynku Efektywnego (EMH) można podważyć. Inwestorzy detaliczni ulegają mierzalnym emocjom, a nowoczesne modele językowe – jeśli zostaną odpowiednio dostrojone i odfiltrowane z sektorowego szumu – potrafią te anomalie behawioralne nie tylko precyzyjnie zdiagnozować, ale również, co udowodniła symulacja strategii, zyskownie zmonetyzować.

***

# 5. Bibliografia

W trakcie realizacji projektu oraz budowy potoku NLP korzystano z następujących technologii, bibliotek oraz źródeł literaturowych:

**Narzędzia i frameworki:**
* **Scikit-Learn** (Pedregosa et al., 2011) – biblioteka użyta do klasycznego uczenia maszynowego (Regresja Logistyczna, MLP) oraz wektoryzacji TF-IDF.
* **Gensim** (Řehůřek & Sojka, 2010) – pakiet wykorzystany do wczytania i obsługi statycznych wektorów osadzeń (Word Embeddings).
* **NLTK (Natural Language Toolkit)** (Bird et al., 2009) – narzędzie zastosowane w procesie preprocessingu do tokenizacji, lematyzacji oraz usuwania stop-words.
* **Hugging Face Transformers** (Wolf et al., 2020) – ekosystem zastosowany do implementacji, inferencji oraz procesu *fine-tuningu* modeli językowych opartych na mechanizmie uwagi (Attention).

**Architektury i literatura:**
* Pennington, J., Socher, R., & Manning, C. D. (2014). *GloVe: Global vectors for word representation*. (Pre-trenowane wektory słów bazujące na korpusie z platformy Twitter).
* Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of deep bidirectional transformers for language understanding*. (Fundament architektoniczny dla użytych modeli DistilBERT oraz FinBERT).
* Zbiór danych z platformy Kaggle zawierający historyczne dane mikroblogowe połączone z notowaniami giełdowymi spółek z amerykańskiego parkietu.