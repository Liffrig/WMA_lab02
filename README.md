# WMA Lab02 – Transformata Hougha: wykrywanie monet

Program wykrywa monety 5 zł i 5 gr na pomarańczowej tacy, korzystając z Transformaty Hougha
dla linii  i okręgów.

Uruchomienie: `.venv/bin/python solution.py` | Nawigacja: `j` ← → `l`, wyjście: `q`/`ESC`

## Algorytm

### 1. Wykrywanie tacy

1. Maska HSV koloru pomarańczowego (`H ∈ [5°,25°]`, `S > 100`, `V > 80`) + morfologia.
2. `cv2.distanceTransform` → piksele z `dist > 15` = podłoga tacy (bez rantu).
   `cv2.minAreaRect` na tym konturze → **fallback_box**.
3. `cv2.HoughLinesP` na krawędziach Canny'ego w ROI → podział na poziome/pionowe →
   4 skrajne linie przesunięte do wewnątrz o `TRAY_MARGIN` px → przecięcia = narożniki.
4. Walidacja: jeśli narożniki Hougha różnią się od fallback_box o > 60 px → użyj fallback_box.

Linie Hougha wizualizowane jako magenta.

### 2. Wykrywanie monet

`GaussianBlur(9×9)` + `HoughCircles`. Fałszywe detekcje (narożniki tacy) odrzucane filtrem HSV:
centrum z `H ∈ (5°,25°)` i `S > 195` → odrzuć (monety mają `S ≤ 188`).

| Parametr | Wartość |
|----------|---------|
| `dp` | 1 |
| `minDist` | 40 px |
| `param1` | 60 |
| `param2` | 28 |
| `minRadius` | 15 px |
| `maxRadius` | 80 px |

### 3. Klasyfikacja: 5 zł vs 5 gr

Posortowane promienie → pierwsza przerwa ≥ 2 px z `upper_count ≤ n//3` → próg.
Fallback: największy skok. `r > próg` → 5 zł, wpp. → 5 gr.

### 4. Przynależność do tacy

`pointPolygonTest(..., True) ≥ r` — moneta jest „na tacy" tylko gdy 100% jej powierzchni
leży wewnątrz prostokąta (odległość centrum od krawędzi ≥ promień).

## Oznaczenia

|  | Na tacy | Poza tacą |
|--|---------|-----------|
| **5 gr** | jasny zielony | jasny czerwony |
| **5 zł** | ciemny zielony | ciemny czerwony |

Kontur tacy – zielony | Linie Hougha – magenta


## Przebieg eksperymentów

| Krok | Problem                                                                      | Rozwiązanie |
|------|------------------------------------------------------------------------------|-------------|
| 1 | `HoughLinesP` na masce HSV znajdował tylko linie pionowe → `tray_box = None` | Przejście na `findContours` + `minAreaRect` jako fallback |
| 2 | Zbyt czuły próg klasyfikacji (przerwa 2 px wewnątrz grupy 5 gr)              | Warunek `upper_count ≤ n//3` |
| 3 | Prostokąt tacy obejmował rant/ścianki                                        | `distanceTransform` z `dist > 15` → tylko podłoga |
| 4 | Fałszywe detekcje na narożnikach tacy                                        | Filtr HSV centrum: `S > 195` → odrzuć |
| 5 | Błąd znaku w `intersect`: `ax1 + t·da` zamiast `ax1 - t·da`                  | Poprawka znaku → poprawne narożniki |
| 6 | Monety przy krawędzi obramowania tacy zaliczane jako „na tacy"               | Kryterium 100% powierzchni wewnątrz |