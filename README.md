# Customer Segmentation System
### Using K-Means Clustering on RFM Data

> **Internship Project | Intrainz AI Internship**
> **Author: R Pranav**

---

## What This Project Does

This project builds an end-to-end **Customer Segmentation System** using unsupervised machine learning (K-Means Clustering). It takes raw customer transaction data, engineers RFM (Recency, Frequency, Monetary) features, and clusters customers into distinct behavioral segments — producing actionable business insights for each group.

---

## Project Structure

```
customer-segmentation/
│
├── data/
│   └── (place your dataset here — see Dataset section below)
│
├── outputs/
│   └── (auto-generated: plots, segmented CSV)
│
├── src/
│   ├── preprocess.py       # Data cleaning + RFM feature engineering
│   ├── find_optimal_k.py   # Elbow Method + Silhouette + Davies-Bouldin
│   ├── train_model.py      # K-Means model training + cluster profiling
│   └── visualize.py        # All visualizations
│
├── main.py                 # Run the full pipeline end-to-end
├── requirements.txt
└── README.md
```

---

## Dataset

This project uses the **UCI Online Retail Dataset** — publicly available at:
- Kaggle: https://www.kaggle.com/datasets/vijayuv/onlineretail
- UCI ML Repository: https://archive.ics.uci.edu/ml/datasets/Online+Retail

Download `Online Retail.xlsx` and place it inside the `data/` folder.

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/customer-segmentation.git
cd customer-segmentation

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place dataset in data/ folder

# 4. Run the full pipeline
python main.py
```

---

## Results

| Metric | Value |
|---|---|
| Optimal Clusters (k) | 4 |
| Silhouette Score | ~0.51 |
| Davies-Bouldin Index | ~0.72 |
| Iterations to Converge | ~11 |

### Customer Segments Discovered

| Segment | Profile | Strategy |
|---|---|---|
| Champions | Recent, frequent, high spend | Reward & retain |
| Potential Loyalists | Moderate engagement | Loyalty programs |
| At-Risk Customers | Not recent, low frequency | Win-back campaigns |
| New Customers | Recent but low activity | Onboarding offers |

---

## Tech Stack

- Python 3.8+
- pandas, numpy
- scikit-learn
- matplotlib, seaborn

---

## Author

**R Pranav**
- Email: pranavchinnu100@gmail.com
- LinkedIn: https://www.linkedin.com/in/pranavr25
