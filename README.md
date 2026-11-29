# Uczenie ze wzmocnieniem – nawigacja Grid World

Projekt realizowany w ramach przedmiotu **„Uczenie się ze wzmocnieniem”**.

Projekt przedstawia deterministyczne środowisko Grid World, w którym agent uczy się nawigować od pola startowego do pola docelowego, zarządzając ograniczonym zasobem energii, unikając przeszkód i pułapek oraz korzystając z pól regenerujących energię.

W projekcie zastosowano **tablicowy algorytm Q-learning** oraz porównano jego skuteczność z agentem bazowym (**Random Agent**).

## Cel projektu

Głównym celem projektu jest nauczenie agenta znajdowania skutecznych tras w środowisku Grid World przy jednoczesnym:

- osiąganiu pola docelowego,
- unikaniu pułapek,
- unikaniu niedozwolonych ruchów poza planszę i w kierunku ścian,
- zarządzaniu ograniczonym zasobem energii,
- korzystaniu z pól regenerujących energię, gdy jest to konieczne,
- minimalizowaniu liczby wykonywanych kroków.

Projekt ma charakter symulacyjny i nie wykorzystuje fizycznego robota.

## Środowisko

Środowisko składa się z planszy o wymiarach 7×7, zawierającej:

- pole startowe,
- pole docelowe,
- statyczne przeszkody,
- niebezpieczne pola – pułapki,
- pola regenerujące energię.

Zaimplementowano trzy mapy o różnym układzie i poziomie trudności:

| Mapa | Poziom trudności | Opis |
|---|---|---|
| Mapa 1 | Easy | Podstawowa nawigacja z przeszkodami, pułapkami i polami regenerującymi |
| Mapa 2 | Medium | Bardziej wymagający układ wymagający zarządzania energią |
| Mapa 3 | Hard | Bardziej złożony układ z dłuższą trasą do celu |

### System energii

| Parametr | Wartość |
|---|---:|
| Początkowy poziom energii | 12 |
| Maksymalny poziom energii | 12 |
| Koszt poprawnego ruchu | 1 |
| Energia odzyskiwana na polu regenerującym | 5 |
| Maksymalna liczba kroków w epizodzie | 100 |

Agent rozpoczyna każdy epizod z 12 jednostkami energii. Każdy poprawny ruch zużywa jedną jednostkę. Wejście na pole regenerujące zwiększa poziom energii o 5 jednostek, jednak nie może on przekroczyć wartości maksymalnej.

Niedozwolone ruchy nie zużywają energii. Występują wtedy, gdy agent próbuje wyjść poza planszę lub wejść na pole zajmowane przez ścianę.

### Dostępne akcje

Agent może wybrać jedną z czterech akcji:

- UP – ruch w górę,
- DOWN – ruch w dół,
- LEFT – ruch w lewo,
- RIGHT – ruch w prawo.

### Funkcja nagrody

| Zdarzenie | Nagroda |
|---|---:|
| Osiągnięcie celu | +100 |
| Wejście na pole pułapki | -30 |
| Wyczerpanie energii | -50 |
| Niedozwolony ruch | -5 |
| Zwykły poprawny ruch | -1 |

Osiągnięcie celu, wejście na pułapkę lub wyczerpanie energii kończy epizod. Epizod kończy się również po osiągnięciu maksymalnej liczby kroków.

## Zastosowany algorytm uczenia ze wzmocnieniem

Głównym algorytmem uczenia jest **tablicowy Q-learning**.

Stan agenta reprezentowany jest jako:

`(x, y, energy)`

Do wyboru akcji wykorzystywana jest strategia epsilon-greedy, która pozwala równoważyć eksplorację środowiska i wykorzystywanie już zdobytej wiedzy.

### Parametry algorytmu Q-learning

| Parametr | Wartość |
|---|---:|
| Współczynnik uczenia (alpha) | 0.1 |
| Współczynnik dyskontowania (gamma) | 0.95 |
| Początkowe epsilon | 1.0 |
| Minimalne epsilon | 0.05 |
| Współczynnik zmniejszania epsilon | 0.999 |
| Liczba epizodów treningowych na mapę | 5000 |

Każda mapa jest trenowana niezależnie i posiada własną tablicę Q. Oznacza to, że eksperymenty sprawdzają skuteczność uczenia na trzech skonfigurowanych mapach osobno, a nie zdolność generalizacji na wcześniej nieznane mapy.

## Agent bazowy – Random Agent

Jako punkt odniesienia wykorzystano agenta losowego (Random Agent).

Agent ten wybiera jedną z czterech dostępnych akcji z jednakowym prawdopodobieństwem i nie uczy się na podstawie wcześniejszych doświadczeń.

Obaj agenci są oceniani na wszystkich trzech mapach w 500 epizodach testowych na każdą mapę.

## Wyniki eksperymentów

### Wyniki oceny agenta Q-learning

| Mapa | Skuteczność | Średnia nagroda | Średnia liczba kroków |
|---|---:|---:|---:|
| Easy | 100% | 89.00 | 12.00 |
| Medium | 100% | 87.00 | 14.00 |
| Hard | 100% | 79.00 | 22.00 |

### Wyniki oceny agenta losowego

| Mapa | Skuteczność | Średnia nagroda | Średnia liczba kroków |
|---|---:|---:|---:|
| Easy | 0.4% | -108.59 | 24.69 |
| Medium | 0% | -95.49 | 19.09 |
| Hard | 0% | -144.09 | 28.95 |

### Porównanie agentów

Podczas testowania Q-learning osiągnął 100% skuteczności na wszystkich trzech mapach.

Agent losowy osiągnął skuteczność 0.4% na mapie Easy, natomiast na mapach Medium i Hard nie osiągnął celu w żadnym z 500 epizodów testowych.

Wyniki wskazują, że wyuczone strategie nawigacji są znacznie skuteczniejsze niż losowy wybór akcji w badanych konfiguracjach środowiska.

## Struktura projektu

```text
.
├── src/
│   ├── environment.py
│   ├── agents.py
│   ├── train.py
│   ├── evaluate.py
│   └── evaluate_random.py
├── results/
│   ├── map1/
│   ├── map2/
│   ├── map3/
│   └── random_baseline_summary.csv
├── report/
├── report.tex
├── article_style.tex
└── README.md
```

Katalog `src/` zawiera implementację środowiska, agentów oraz skrypty treningowe i ewaluacyjne.

Katalog `results/` przechowuje dane treningowe, tablice Q oraz wyniki ewaluacji.

Pliki raportu zawierają dokumentację projektu przygotowaną w LaTeX.

## Wymagania

- Python 3.10 lub nowszy.
- Do uruchomienia podstawowej implementacji nie są wymagane dodatkowe biblioteki zewnętrzne.

## Uruchamianie projektu

Wszystkie polecenia należy wykonywać z głównego katalogu repozytorium.

### Trenowanie agenta Q-learning

Trenowanie agenta na domyślnej mapie (Mapa 1):

```bash
python src/train.py
```

Wybór innej mapy:

```bash
python src/train.py --map 2
python src/train.py --map 3
```

Określenie liczby epizodów treningowych:

```bash
python src/train.py --map 1 --episodes 5000
```

### Ewaluacja agenta Q-learning

```bash
python src/evaluate.py --map 1
python src/evaluate.py --map 2
python src/evaluate.py --map 3
```

### Ewaluacja agenta losowego

```bash
python src/evaluate_random.py
```

Wyniki treningu i ewaluacji zapisywane są w katalogu `results/`.

## Ograniczenia projektu

- Środowisko jest deterministyczne.
- Mapy są statyczne i znane podczas treningu.
- Każda mapa jest trenowana niezależnie.
- Zastosowano tablicową reprezentację Q-learning.
- Projekt nie obejmuje nawigacji fizycznego robota ani środowisk ciągłych.

## Podsumowanie

Przeprowadzone eksperymenty pokazują, że tablicowy algorytm Q-learning może nauczyć się skutecznych strategii nawigacji w środowisku Grid World z ograniczonym zasobem energii, przeszkodami, pułapkami i polami regenerującymi.

Na wszystkich trzech testowanych mapach agent Q-learning osiągnął 100% skuteczności podczas ewaluacji, uzyskując znacznie lepsze wyniki niż agent losowy.
