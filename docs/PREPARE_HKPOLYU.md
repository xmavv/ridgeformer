# HKPolyU — przygotowanie danych (train/test)

## Co robi skrypt

`datasets/prepare_hkpolyu_split.py`:

1. Czyta surowe foldery:
   - `contact-based_fingerprints/{first,second}_session/*.jpg` (`1_1.jpg` → subject `1`)
   - `processed_contactless_2d_fingerprint_images/.../p1/` (fallback: raw contactless)
2. Układa drzewo: `<out>/hkpolyu/<subject>/<session>/cl_*.* + cb_*.*`
3. Dzieli **po osobach** (domyślnie 70% train / 30% test, `seed=42`)
4. Zapisuje:
   - `datasets/manifest_jsons/hkpolyu.json` → trening
   - `hkpolyu_test.json` (w root repo) → eval BASE i A

## Uruchomienie (Windows, z root repo, venv aktywny)

```powershell
python datasets/prepare_hkpolyu_split.py `
  --raw-root "D:\ścieżka\do\folderu_z_trzema_katalogami" `
  --out-root "D:\ścieżka\hkpolyu_reorg" `
  --train-ratio 0.7 `
  --seed 42 `
  --repo-root .
```

`--raw-root` = folder, w którym leżą te 3 katalogi HKPolyU (nie jeden z nich).

## Potem porównanie BASE vs A (ten sam test)

```powershell
# opcjonalnie link do manifestów treningowych
New-Item -ItemType SymbolicLink -Path manifest_jsons -Target datasets\manifest_jsons

# BASE (mean) — najlepiej na branchu main / bez AttentionPool
python hkpoly_evaluation_phase2.py --checkpoint ridgeformer_checkpoints/phase2_ft_hkpoly.pt

# trening A
python train_attn_pooling.py `
  --checkpoint ridgeformer_checkpoints/phase2_ft_hkpoly.pt `
  --manifest-list hkpolyu.json `
  --batch-size 2 --epochs 10 --lr 1e-3

# A (ważony pooling)
python hkpoly_evaluation_phase2.py --checkpoint ridgeformer_checkpoints/exp_attn_pooling_best.pt
```

Oba evale czytają **ten sam** `hkpolyu_test.json`.
