# Wariant B — Gabor

Po fusion, zamiast równego `mean` albo uczonego AttentionPool, tokeny są ważone mapą jakości Gabora z obrazu 224×224. ViT i fusion bez zmian. Nie ma osobnego treningu.

## Sam B

```powershell
python hkpoly_evaluation_phase2.py `
  --checkpoint ridgeformer_checkpoints/phase2_ft_hkpoly.pt `
  --pooling gabor `
  --batch-size 2 --shard-size 4 `
  --max-samples 0 --subset-seed 42
```

## BASE vs A vs B

```powershell
python compare_pooling_hkpoly.py `
  --n 0 --subset-seed 42 `
  --base-checkpoint ridgeformer_checkpoints/phase2_ft_hkpoly.pt `
  --attn-checkpoint ridgeformer_checkpoints/exp_attn_pooling_ep10.pt `
  --batch-size 2 --shard-size 4
```

Tylko BASE vs B: dopisz `--skip-attn`.
