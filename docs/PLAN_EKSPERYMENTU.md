# Plan eksperymentu: Ridgeformer + ważony pooling / Gabor

Dokument roboczy do kontynuacji z innym agentem. **Nie implementować nic poza tym planem, dopóki użytkownik nie da „go” na kod.**

Repo: https://github.com/KNITPhoenix/Ridgeformer  
Paper: Ridgeformer, IEEE ICIP 2025 — https://arxiv.org/pdf/2506.01806

---

## 1. Cel badawczy

Sprawdzić, czy **ważenie lokalnych tokenów** (zamiast równego `mean`) poprawia cross-domain matching contactless↔contact w Ridgeformerze, szczególnie przy gorszej jakości obrazu (blur, niski kontrast).

Robimy **dwa warianty metody** + **jeden wspólny baseline**:

| ID | Metoda | Opis |
|----|--------|------|
| **BASE** | Oryginalny Ridgeformer Stage 2 | `mean` po tokenach po fusion |
| **A** | Learnable / attention pooling | Uczona warstwa wag tokenów |
| **B** | Gabor / quality-guided weighting | Wagi z klasycznej mapy jakości (Gabor / coherence), bez pełnego uczenia poolingu |

Wszystkie trzy na **tym samym protokole ewaluacji** z repo (EER, TAR@FAR).

---

## 2. Kontekst architektury (z kodu, nie z domysłów)

### Stage 1 — globalnie
- Pliki: `model.py` → `SwinModel` / `SwinModel_domain_agnostic`
- Backbone: `vit_large_patch16_224_in21k` (timm), wspólny dla CL/CB
- Obraz → tokeny `[B, 197, 1024]` → **`tokens.mean(dim=1)`** → MLP → embedding
- Matching eval: cosine + dystans na embeddingach (bez fusion)
- Trening: `train_combined.py`

### Stage 2 — lokalnie (fusion)
- Plik: `model.py` → `SwinModel_Fusion`
- ViT daje tokeny obu obrazów (osobno)
- `combine_features` (`model.py` ~173–193):
  1. Sklejenie: `[tok_A | SEP | tok_B]` → kształt ok. `[B, 395, 1024]`
  2. `nn.TransformerEncoder` (2 warstwy, 4 heady) = **fusion**
  3. Slice: A = `[:, :197, :]`, B = `[:, 198:, :]` (SEP na indeksie 197)
  4. **`mean(dim=1)`** na każdej połowie ← **TU wstawiamy zmianę**
  5. Score: `similarity - 0.1 * distance`
- Trening: `train_combined_fusion.py` (backbone często frozen przez `freeze_backbone`)

### Co to jest fusion?
Warstwa Stage 2, która już istnieje. Self-attention na wspólnej sekwencji pozwala tokenom A „patrzeć” na tokeny B (wyrównanie lokalne). **Nie budujemy fusion od nowa** — ładujemy z checkpointu i na start freeze.

### Gdzie jest problem baseline?
Po fusion wszystkie regiony (ostre grzbiety i blur/tło) wchodzą do wektora **z równą wagą**.

---

## 3. Co robimy my (i czego nie)

### Robimy
- Zastąpić równy `mean` po fusion **ważonym poolingiem** (wariant A i B).
- Finetune **głównie nowej warstwy** (A) albo ustawić wagi klasycznie (B).
- Zachować ViT + fusion z checkpointów autorów.
- Ewaluować istniejącymi skryptami HKPolyU / RidgeBase.

### Nie robimy na start
- Treningu całego modelu od zera.
- Zastępowania ViT Gaborami.
- Twierdzenia, że attention = jakość obrazu (to trzeba osobno weryfikować).
- Traktowania samego testu blur jako „nowej architektury”.

---

## 4. Strategia Git: jak pracować równolegle

### Rekomendacja (najczystsza pod dwóch agentów)

```
main (lub branch bazowy ridgeformer bez zmian)
 │
 ├── research/pooling-scaffold   ← wspólny szkielet (opcjonalnie, krótko)
 │        │
 │        ├── research/attn-pooling     ← Wariant A
 │        └── research/gabor-weighting  ← Wariant B
 │
 └── (wyniki / notatki w docs/ lub osobnym branchu results)
```

**Dlaczego dwa branche A i B?**
- Dwóch agentów może pracować równolegle bez konfliktów w `model.py`.
- Każdy branch ma własny checkpoint i logi.
- Na końcu porównanie metryk w tabeli (nie merge na siłę przed wynikami).

**Wspólna baza (zalecane 1 commit na `research/pooling-scaffold` albo uzgodnienie na start obu branchy):**
1. Flaga / argument: `--pooling {mean, attention, gabor}` albo osobne klasy.
2. Eval: ścieżka checkpointu jako argument CLI (dziś jest hardcoded w `*_evaluation_*.py`) — żeby nie nadpisywać oficjalnych plików.
3. `strict=False` przy load + log brakujących/nieoczekiwanych kluczy.
4. Zachowany tryb `mean` = bit-identyczny baseline (albo odpalanie oficjalnego checkpointu bez nowej warstwy).

**Alternatywa (jeden branch + flaga):**
- Łatwiejsze fair comparison w jednym kodzie.
- Gorsze przy dwóch agentach naraz (konflikty).
- OK, jeśli pracuje jeden agent sekwencyjnie: najpierw A, potem B.

**Dla Was: dwa branche A/B + wspólne zasady poniżej.**

### Konwencja nazw
- Branch A: `research/attn-pooling`
- Branch B: `research/gabor-weighting`
- Checkpointy:
  - `ridgeformer_checkpoints/exp_attn_pooling_epX.pt`
  - `ridgeformer_checkpoints/exp_gabor_weighting_epX.pt`
- Nie nadpisywać: `phase2_ft_hkpoly.pt`, `phase2_scratch.pt`, itd.

---

## 5. Wariant A — learnable / attention pooling

### Hipoteza
Uczone wagi tokenów po fusion lepiej podkreślą informatywne regiony niż równy `mean`, co obniży EER / podniesie TAR@FAR na CB↔CL.

### Gdzie w kodzie
- Główne miejsce: `SwinModel_Fusion.combine_features` w `model.py` (linie ~181–182).
- Opcjonalnie później analogicznie Stage 1 (`tokens.mean`) — **nie na start**.

### Minimalna zmiana
```text
fused = fusion([A | SEP | B])
tok_A = fused[:, :197, :]
tok_B = fused[:, 198:, :]

# BYŁO:
# v_A = tok_A.mean(dim=1)
# v_B = tok_B.mean(dim=1)

# MA BYĆ:
v_A = AttentionPool(tok_A)   # lub shared AttentionPool
v_B = AttentionPool(tok_B)

sim, dist = ... jak dotychczas
```

Propozycja modułu (szkic):
- Wejście: `[B, T, D]` (T=197, D=1024)
- `score = Linear(D → 1)` lub mały MLP
- `w = softmax(score, dim=1)`
- wyjście: `sum(w * tokens, dim=1)` → `[B, D]`
- **Shared weights** dla A i B (ta sama warstwa) — fair i mniej parametrów.

### Freeze / train
- Freeze: `swin_cl` (ViT), na start także `fusion`, `sep_token`, `encoder_layer`
- Train: tylko parametry `AttentionPool` (+ ewentualnie później lekki unfreeze fusion — plan B)
- Optimizer: osobna grupa parametrów, mały LR (ustalić na podstawie `train_combined_fusion.py` — **nie zakładać** nazwy `optimizer_fusion` bez sprawdzenia pliku)
- Init: załadować oficjalny Stage 2 checkpoint; nowe wagi init losowo / Xavier; `load_state_dict(..., strict=False)`

### Pliki do ruszenia (A)
- `model.py` — klasa poolingu + zmiana `combine_features`
- `train_combined_fusion.py` — freeze, param groups, zapis checkpointu z nowymi kluczami
- `hkpoly_evaluation_phase2.py`, `rb_evaluation_phase2.py` — ścieżka ckpt / flaga poolingu
- Ewentualnie mały `pooling.py` (czytelniej)

---

## 6. Wariant B — Gabor / quality-guided weighting

### Hipoteza
Lokalna jakość grzbietów (np. energia Gabora / spójność orientacji) jest lepszym lub porównywalnym sygnałem do ważenia tokenów niż czysto uczone attention, szczególnie na rozmazanym contactless.

### Idea integracji (bez wywalania ViT)
1. Z surowego obrazu (przed lub równolegle do ViT) policz mapę jakości `Q` (np. odpowiedź filtrów Gabor / ridge coherence), rozmiar odpowiadający siatce patchy 14×14 (+ decyzja co z tokenem CLS).
2. Znormalizuj wagi po tokenach (softmax lub maska foreground).
3. Po fusion (albo na tokenach przed score) zrób **ważoną średnią** z wagami z `Q` zamiast `mean`.
4. Na start: wagi **nieuczone** (deterministyczne z obrazu) → czysty baseline klasyczny.
5. Opcja+: mnożnik / temperatura uczona (1–2 parametry) — nadal „Gabor-guided”.

### Uwagi / ryzyka
- Gabor na mocno blurry contactless bywa niestabilny → wtedy wagi mogą być szumem.
- Nie binaryzować / nie skeletonizować wejścia do ViT (ryzyko utraty grayscale).
- CLS token: osobna stała waga lub wyłączenie z quality map.
- Trzeba zsynchronizować siatkę patchy ViT (patch 16, 224→14×14) z mapą jakości.

### Freeze / train
- Freeze: cały ViT + fusion (jak w A).
- Train: nic albo tylko temperatura/gating (jeśli dodany).
- Jeśli zero trainable: to jest **ewaluacja z klasycznymi wagami** na frozen Ridgeformer — też wartościowy baseline.

### Pliki do ruszenia (B)
- Nowy moduł np. `quality_maps.py` (Gabor / coherence → wagi tokenów)
- `model.py` — podpięcie wag w `combine_features` (lub wrapper)
- Eval scripts jak w A
- Trening tylko jeśli są parametry gatingu; inaczej sam eval pipeline

---

## 7. Ewaluacja (wspólna dla A i B)

### Gotowe skrypty w repo
| Skrypt | Dataset | Stage |
|--------|---------|-------|
| `hkpoly_evaluation_phase1.py` | HKPolyU | 1 |
| `hkpoly_evaluation_phase2.py` | HKPolyU | 2 ← **główny** |
| `rb_evaluation_phase1.py` | RidgeBase | 1 |
| `rb_evaluation_phase2.py` | RidgeBase | 2 ← **główny** |

Metryki: **EER**, **TAR@FAR** = 1e-2, 1e-3, 1e-4 (oraz czasem R@k).

### Minimalny zestaw porównań
1. BASE — oficjalny `phase2_ft_hkpoly.pt` / `phase2_scratch.pt` (zgodnie z protokołem datasetu)
2. A — checkpoint po finetune attention pooling
3. B — Gabor-weighted (ten sam frozen backbone+fusion)

Te same pary, ten sam split test, te same metryki.

### Opcjonalny stress-test (później, nie jako „wkład architekturalny”)
- Kontrolowany Gaussian blur / obniżony kontrast **tylko na teście**
- Ta sama lista par dla BASE/A/B
- Nie mieszać augmented kopii tego samego palca między train/test

---

## 8. Kolejność pracy dla agentów

### Agent / branch A (`research/attn-pooling`)
1. Dodać `AttentionPool` i przełączenie mean↔attention w `combine_features`.
2. Załadować Stage 2 ckpt, freeze ViT+fusion, trenować tylko pooling.
3. Smoke-test: shapes, brak NaN, gradient tylko na poolingu, reload ckpt.
4. Eval HKPolyU phase2 (+ RB phase2 jeśli dane dostępne).
5. Zapisać metryki w `docs/results_attn_pooling.md`.

### Agent / branch B (`research/gabor-weighting`)
1. Zaimplementować mapę jakości → wagi 14×14 (+ CLS policy).
2. Podpiąć weighted mean w tym samym miejscu co A (po fusion).
3. Najpierw **zero-train eval** na frozen Ridgeformer.
4. Smoke-test wag (wizualizacja opcjonalna).
5. Eval te same protokoły co A.
6. Zapisać metryki w `docs/results_gabor_weighting.md`.

### Po obu
- Tabela porównawcza BASE vs A vs B w `docs/WYNIKI_POROWNANIE.md`.
- Decyzja: który wariant rozwijać (np. hybryda A×B tylko jeśli któryś wygrywa).

---

## 9. Smoke-test (obowiązkowy przed pełnym treningiem)

- [ ] Forward pary `[B,3,224,224]` bez błędu shape
- [ ] Po fusion slice `:197` / `198:` zgodne z SEP
- [ ] Wagi sumują się do ~1 po tokenach
- [ ] Brak NaN w score / loss
- [ ] Przy freeze: `requires_grad=True` tylko na nowych parametrach (A)
- [ ] `load_state_dict` baseline: brak regresji gdy pooling=`mean`
- [ ] Zapis/odczyt własnego checkpointu z nowymi kluczami

---

## 10. Hardware / praktyka

- Lokalnie: GTX 1060 — mały batch, głównie finetune małej warstwy / sam eval.
- Colab / Kaggle: finetune A; eval A i B.
- Start od checkpointów z `ridgeformer_checkpoints/` (Google Drive z README).
- Nie wymagać pełnego Stage 1 od zera.

---

## 11. Definition of done

Eksperyment uznajemy za domknięty, gdy:
1. BASE odtworzony na tym samym skrypcie eval co A/B.
2. A i B mają zapisane EER + TAR@FAR na HKPolyU Phase 2 (minimum).
3. Wiadomo, które parametry były trenowane.
4. Jest krótki werdykt: A lepsze / B lepsze / remis / oba gorsze + hipoteza dlaczego.
5. Żadnych claimów „novelty” bez osobnego przeglądu literatury (patrz rozmowa / Part 3 audytu).

---

## 12. Szybki cheatsheet dla drugiego agenta

```text
MIEJSCE ZMIANY:     model.py :: SwinModel_Fusion.combine_features
                                    linie ~181-182 (.mean → weighted)
NIE RUSZAĆ NA START: ViT weights, logika SEP/fusion (poza freeze)
TRENING A:          tylko AttentionPool; LR mały; freeze reszty
TRENING B:          często brak; tylko eval z wagami Gabor
EVAL:               hkpoly_evaluation_phase2.py, rb_evaluation_phase2.py
BRANCHES:           research/attn-pooling  |  research/gabor-weighting
BASELINE:           oficjalny phase2 checkpoint + mean pooling
```

---

## 13. Status

- [x] Plan spisany
- [x] Użytkownik zatwierdza start implementacji
- [x] Branch A (`research/attn-pooling`) — kod + `docs/RUN_ATTN_POOLING.md`
- [ ] Branch B
- [ ] Wyniki porównawcze
