# Explainable News Recommendation on MIND

Web Mining project — Hanoi University of Science and Technology (HUST)
Group 4: Iban HENNES · Awen KOCHER · Mathis MICAUD · Marine TERRIER — Supervisor: Quang Huy Duong

A news recommender that also says **why** it recommends each article:

> *Recommended because you read "Meghan Markle Personally Calls British Politician to Thank Her…"; both talk about meghan, harry, prince.*

- **Notebook on Kaggle:** https://www.kaggle.com/code/marineterrier/mind-news-recommendation
- **Report:** [`Group4_MIND_News_Recommendation_report.pdf`](Group4_MIND_News_Recommendation_report.pdf)
- **Datasets (Kaggle):**
  [MIND: Microsoft News Recommendation Dataset](https://www.kaggle.com/datasets/arashnic/mind-news-dataset) ·
  [Microsoft News Recommendation Dataset Train](https://www.kaggle.com/datasets/bninopaul/microsoft-news-recommendation-dataset-train)

## How it works

1. **Data** — MIND-small (Microsoft News): articles + user click logs.
2. **Recommender** — NAML news encoder (title, abstract, category, subcategory) + NRMS self-attention, with Word2Vec word vectors.
3. **Explanation** — for each recommended article: the history article that matters most (leave-one-out), the shared TF-IDF keywords, and a short sentence.
4. **Evaluation** — AUC, MRR, nDCG for the ranking; fidelity, coverage and a human evaluation for the explanations.

## Results (MIND-small, evaluation split)

| Model | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| Popularity | 0.518 | 0.217 | 0.218 | 0.279 |
| TF-IDF + LSI | 0.590 | 0.266 | 0.280 | 0.340 |
| NRMS | 0.644 | 0.293 | 0.313 | 0.374 |
| NAML | 0.652 | 0.293 | 0.317 | 0.379 |
| **Proposed (MHSA)** | **0.664** | **0.303** | **0.328** | **0.389** |
| Proposed (Fastformer) | 0.659 | 0.295 | 0.319 | 0.381 |

Explanation fidelity (average score drop when the reason article is removed): **leave-one-out 0.251**, TF-IDF 0.173, random 0.034, attention 0.024.

Human evaluation (30 explanations, 4 annotators, scale 1–5): clarity **4.01**, relevance 3.51, trust 3.23.

## Run it

**On Kaggle (recommended, free GPU)**
1. *File > Import Notebook* → `mind_news_recommendation.ipynb`
2. *Add Input* → the two datasets: [arashnic/mind-news-dataset](https://www.kaggle.com/datasets/arashnic/mind-news-dataset) and [bninopaul/microsoft-news-recommendation-dataset-train](https://www.kaggle.com/datasets/bninopaul/microsoft-news-recommendation-dataset-train)
3. Accelerator **GPU**, Internet **On**
4. *Save Version > Save & Run All* (about 1 hour)

**On your computer**
```bash
pip install -r requirements.txt
jupyter notebook mind_news_recommendation.ipynb
```

## Files

| File | Content |
|---|---|
| `mind_news_recommendation.ipynb` | All the code, with outputs |
| `requirements.txt` | Python libraries |
| `Group4_MIND_News_Recommendation_report.pdf` | Final report |
| `human_eval/` | Ratings of 30 explanations by the 4 group members (relevance, clarity, trust) |
