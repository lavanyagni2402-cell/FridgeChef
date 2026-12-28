# FridgeChef — a pantry-aware hybrid recipe recommender

FridgeChef recommends recipes you will like, that you can cook with what is in your fridge,
and that are safe for your diet and allergies. It is a **pipelined (cascade) hybrid**:

1. **Safety filter** (knowledge-based) — diet and allergy rules remove recipes; never relaxed.
2. **Pantry check** (constraint-based) — keep recipes missing at most *m* ingredients;
   if fewer than 10 remain, suggest the smallest soft constraint to relax.
3. **Taste ranking** — collaborative filtering (ALS, item-kNN, …) for known users,
   content-based profiles for new users (switching hybrid).
4. **Context re-ranking** — use-it-up mode boosts recipes that use expiring food.

## Results

Trained on about 249,000 interactions (filtered from 1.1 million) and tested on 7,450 users.

| Model | Precision@10 | Hit rate@10 | Precision vs. popularity |
|---|---|---|---|
| **Weighted hybrid** | 0.0164 | 0.144 | +13.9% |
| Cascade hybrid | 0.0164 | 0.143 | +13.7% |
| User-kNN | 0.0161 | 0.140 | +11.5% |
| Popularity | 0.0144 | 0.127 | baseline |

- **Diet and allergy safety:** for vegan users, 97.7% of taste-only recommendations broke the diet rules. With the safety filter, none did.
- **Fake reviews:** the detector caught 99.8% of simulated fake profiles.

Full numbers for every model are in `results/`.

## Data

Food.com Recipes and User Interactions (Majumder et al., 2019), from Kaggle:
https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions

Put `RAW_recipes.csv` and `RAW_interactions.csv` (or their `.gz` versions) in `data/`.
The scripts read `data/RAW_recipes.csv.gz` and `data/RAW_interactions.csv.gz`; gzip the CSVs
(`gzip -k RAW_recipes.csv RAW_interactions.csv`) or change the two paths in `src/prep.py`.

## Setup

```bash
pip install numpy pandas scipy scikit-learn implicit scikit-surprise torch
```

## Web prototype

`app/index.html` + `app/data.json`. Open it through a local server (browsers block `fetch` from
`file://`):

```bash
cd app && python -m http.server 8000   # then open http://localhost:8000
```

## Code map

| File | Contents |
| --- | --- |
| `src/prep.py` | data cleaning, ingredient normaliser, allergen/diet keyword rules, k-core, temporal split |
| `src/common.py` | `Data` class (index maps, sparse matrices), ranking metrics (P/R/F1/HR/NDCG/MAP@10, coverage, novelty) |
| `src/models.py` | Popularity, User-kNN, Item-kNN, PureSVD, ALS, BPR-MF, NeuMF (PyTorch), Content-based TF-IDF |
| `src/hybrids.py` | weighted, switching, mixed, cascade, feature combination, feature augmentation, meta-level |
| `src/fridge.py` | `Kitchen` (pantry coverage, constraints, relaxation, explanations), ingredient swaps (PPMI + SVD), case-based critiquing |
| `src/exp_*.py` | the experiments (results are in results/) |
| `src/export_app.py` | builds the prototype's data file |
