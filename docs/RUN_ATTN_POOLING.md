# Attention pooling — jak odpalić

Na tym branchu po fusion jest **zawsze** ważony pooling (`AttentionPool`), nie `mean`.

## Trening (tylko nowa warstwa)

`train_attn_pooling.py` ładuje oficjalny Stage 2, **zamraża ViT + fusion**, uczy tylko `attention_pool`.

```bash
# jeśli manifesty są w datasets/manifest_jsons/:
ln -s datasets/manifest_jsons manifest_jsons

python train_attn_pooling.py \
  --checkpoint ridgeformer_checkpoints/phase2_ft_hkpoly.pt \
  --manifest-list hkpolyu.json ridgebase.json \
  --batch-size 8 --epochs 10 --lr 1e-3
```

Zapis: `ridgeformer_checkpoints/exp_attn_pooling_ep*.pt` oraz `exp_attn_pooling_best.pt`.

## Eval (metryki na teście)

To nie są unit-testy — to ten sam protokół co oryginalne skrypty (EER, TAR@FAR).  
`--checkpoint` = który plik wag wczytać (Twój po treningu).

```bash
python hkpoly_evaluation_phase2.py \
  --checkpoint ridgeformer_checkpoints/exp_attn_pooling_best.pt
```

Baseline `mean` odpalasz na **main** oryginalnym skryptem / oficjalnym ckpt — nie na tym branchu.
