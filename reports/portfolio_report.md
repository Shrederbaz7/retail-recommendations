# Implementation of a recommendation system in retail
**Date:** 2026-12-04

| Section | Content |
|---|---|
| **Objective** | Development and implementation of a personalized recommendation system to increase the conversion rate of the sales funnel and the average order value in retail. |
| **Data (quality)** | 10,000 transactions were processed. Missing values were replaced with the median (for purchase amounts) and the mode (for categories). 15.0% of the emissions in the receipt amount are trimmed by the interquartile range method (IQR, Interquartile Range). |
| **Assumptions** | Action weights: view = 1, shopping cart = 2, purchase = 5. For new users, a fallback is applied to globally popular products. |
| **Method** | Subject-to-subject Collaborative Filtering with an assessment of the cosine similarity of a sparse interaction matrix. |
| **Results** | The Precision@10 metric (accuracy at 10 positions) increased from 0.0022 to 0.0035. The relative increase (Lift) was 59.09%. |
| **Business analysis** | The improvement is statistically significant (p-value < 0.05). The model outperforms the baseline popularity level, which justifies running an A/B test on 10% of the traffic to validate the impact on real revenue. |
| **Limitations** | Synthetic data underestimates the absolute values of the metrics. For a catalog with more than 100,000 products, an approximate nearest neighbor search library (FAISS, Facebook AI Similarity Search) will be required instead of exact cosine similarity. |
