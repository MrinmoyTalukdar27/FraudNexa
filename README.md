#  FraudNexa :- A Credit Card Fraud Detection System

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Best_Model-LightGBM-2E8B57)
![XGBoost](https://img.shields.io/badge/GPU_Benchmark-XGBoost-1E90FF)
![Scikit-Learn](https://img.shields.io/badge/Baselines-Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Live_App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![PR-AUC](https://img.shields.io/badge/Test_PR--AUC-0.9742-E0A93B)

An end-to-end, leak-free machine learning pipeline and real-time **Streamlit** web application for detecting fraudulent credit card transactions under extreme **171.8:1** class imbalance. Trained and evaluated on **1,852,394** chronological transactions from the Sparkov dataset, Our Best model **LightGBM** achieves **0.9742 PR-AUC**, **92.68% recall**, and **95.39% precision**—catching **1,988 of 2,145** unseen frauds with only **96 false alarms (0.02% FPR)**—and explains every live decision with built-in **TreeSHAP**.

---

## Key Highlights

- **Strict Chronological Validation (Zero Leakage):** Split strictly by timestamp (`70%` train / `30%` future test) instead of random splitting, ensuring no future card behavior leaks into training.
- **29 Past-Only Behavioral Features (48 Total Inputs):** Captures card velocity, `1h`/`6h`/`24h` rolling spending windows, relative spending baselines, and cyclical time patterns.
- **Imbalance-Aware Optimization:** Evaluated with **PR-AUC** instead of misleading accuracy, paired with F1-optimal probability threshold tuning (**`0.1016`**).
- **49% Lower Memory Footprint:** Downcasting numeric columns to `float32` reduced dataset RAM from `692.5 MB` to `353.3 MB`.
- **Real-Time Explainable UI:** Interactive dark-themed Streamlit app (`Streamlit/app.py`) scoring transactions in **< 1 second** with live LightGBM **TreeSHAP** (`pred_contrib=True`) risk drivers.

---

## System Architecture

```mermaid
flowchart LR
    A["Raw Sparkov Dataset<br/>1.85M Transactions"] --> B["Chronological Split<br/>70% Train / 30% Test"]
    B --> C["Past-Only Feature Engine<br/>48 float32 Features"]
    C --> D["4-Model Benchmark<br/>LR · RF · XGBoost · LightGBM"]
    D --> E["Saved Champion Model<br/>fraud_lgbm_model.joblib (1.50 MB)"]
    F["Live User Inputs (4)<br/>Amount · Category · Hour · 24h Spend"] --> G["Feature Builder<br/>48-Feature Vector"]
    E --> H["LightGBM + TreeSHAP<br/>Score & Feature Drivers"]
    G --> H
    H --> I{"Decision Gate<br/>Score >= 0.1016?"}
    I -- Yes --> J["Fraud Alert + SHAP Drivers"]
    I -- No --> K["Approved + SHAP Drivers"]
```

---

## Dataset & Exploratory Findings (Train-Only EDA)

- **Source:** [Sparkov Credit Card Transactions Dataset (Kaggle)](https://www.kaggle.com/datasets/kartik2112/fraud-detection) — `1,852,394` rows across `1,000` customers and `693` cleaned merchants (`2019-01-01` to `2020-12-31`).
- **Chronological Split:**
  - **Training Set:** `1,296,675` transactions (`2019-01-01` → `2020-06-21`), `7,506` frauds (**`0.579%`**, `171.8:1` legitimate-to-fraud ratio).
  - **Testing Set:** `555,719` transactions (`2020-06-21` → `2020-12-31`), `2,145` frauds (**`0.386%`**).
- **Key Fraud Signals Discovered on Train Data:**
  - **Late-Night Spike:** Transactions between `22:00` and `03:59` have an **18.1x higher** fraud rate (`2.087%` vs. `0.115%` daytime).
  - **Transaction Amount:** Median fraud amount is **$396.50** vs. **$47.28** for legitimate purchases (~**8x** higher).
  - **Card Velocity Bursts:** Median gap between swipes is `81.9 min` for fraud vs. `277.2 min` for safe transactions; swipes within `<= 30 min` carry a **4.2x** higher risk, and 1-hour rolling spend averages **$945.01** (fraud) vs. **$79.90** (safe).
  - **High-Risk Categories:** `shopping_net`, `misc_net`, `grocery_pos`, and `shopping_pos` account for **69.5%** of all training frauds.
  - **Noise Removed:** GPS Haversine distance showed no predictive separation (`76.27 km` fraud vs. `76.11 km` safe) and was excluded.

---

## Feature Engineering (48 Numeric Features)

All 29 engineered features are computed strictly from **past transactions only** per card:

| Feature Group | Count | Examples |
| :--- | :---: | :--- |
| **Temporal & Cyclical** | 9 | `hour`, `day_of_week`, `month`, `is_weekend`, `is_late_night`, `hour_sin`, `hour_cos`, `month_sin`, `month_cos` |
| **Demographic, Log-Amount & Channel** | 4 | `age`, `gender_M`, `log_amt`, `is_online_category` |
| **Card Velocity Time Gaps** | 4 | `mins_since_last_txn`, `is_first_card_txn`, `log_mins_since_last_txn`, `is_rapid_txn_30m` |
| **Rolling Spending Windows** | 6 | `card_txn_count_1h/6h/24h`, `card_amt_sum_1h/6h/24h` |
| **Relative Spending Baselines** | 4 | `card_hist_mean_amt`, `amt_to_card_mean_ratio`, `amt_diff_from_card_mean`, `amt_to_cat_mean_ratio` |
| **Interaction & Card History** | 2 | `late_night_x_log_amt`, `card_prior_txn_count` |
| **Raw & Encoded Categoricals** | 19 | `amt`, `city_pop`, 14 one-hot `cat_*` flags, train-only frequency-encoded `state`, `job`, `merchant` |

> **Top Feature Importance Drivers:** `late_night_x_log_amt` (**32.74%**) and `card_amt_sum_24h` (**27.68%**) together drive **60.4%** of total LightGBM split gain.

---

## Model Benchmark Results (555,719 Unseen Test Rows)

| Model | Cutoff | ROC-AUC | PR-AUC | Precision | Recall | F1-Score | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `0.5000` | `0.9875` | `0.3227` | `16.84%` | `91.61%` | `0.2845` | `5.7s` |
| Random Forest | `0.5000` | `0.9984` | `0.9314` | `73.89%` | `92.21%` | `0.8204` | `156.7s` |
| XGBoost (NVIDIA CUDA GPU) | `0.6190` | `0.9994` | `0.9735` | `96.35%` | `91.00%` | `0.9360` | `17.1s` |
| **LightGBM (Best Model)** | **`0.1016`** | **`0.9994`** | **`0.9742`** | **`95.39%`** | **`92.68%`** | **`0.9402`** | **`37.5s`** |

### Champion Confusion Matrix (`LightGBM @ 0.1016`)
- **True Positives (Fraud Caught):** `1,988 / 2,145` (`92.68%`)
- **False Negatives (Fraud Missed):** `157 / 2,145` (`7.32%`)
- **True Negatives (Safe Approved):** `553,478 / 553,574` (`99.98%`)
- **False Positives (False Alarms):** `96 / 553,574` (`0.02%`)

> **Engineering Note:** Applying extreme class weighting (`scale_pos_weight = 171.75`) initially destabilized LightGBM (`0.1184` PR-AUC). Switching to unweighted regularized training (`min_child_samples = 50`, `reg_lambda = 1.0`) followed by F1-optimal threshold tuning (`0.1016`) restored stability and produced the winning `0.9742` PR-AUC.

---

## Project Structure

```text
Mini_project_new/
├── Dataset/
│   ├── fraudTrain.csv                      # Raw Sparkov training transactions
│   ├── fraudTest.csv                       # Raw Sparkov testing transactions
│   ├── sparkov_cleaned.csv                 # Cleaned & chronologically sorted dataset
│   └── sparkov_feature_engineered.csv      # Dataset with 29 engineered past-only features
├── Models/
│   ├── fraud_lgbm_model.joblib             # Serialized LightGBM model (Our Best Model)
│   └── model_metadata.joblib               # Saved threshold & model metadata
├── Notebooks/                              # Execute in the exact order below (1 → 5)
│   ├── Data_cleaning.ipynb                 # 1. Schema checks, PII removal, timestamp parsing & sort
│   ├── EDA.ipynb                           # 2. Train-only exploratory data analysis
│   ├── Feature_Engineering.ipynb           # 3. 29 past-only velocity, rolling & temporal features
│   ├── Data_preprocessing.ipynb            # 4. One-Hot & frequency encoding, scaling & float32 split
│   └── Model_Training.ipynb                # 5. 4-model training, threshold tuning & evaluation
├── Processed_Data/
│   ├── feature_names.joblib                # Ordered 48 final feature names
│   ├── freq_maps.joblib                    # Train-only frequency encoding maps
│   ├── scaler.joblib                       # StandardScaler fitted on X_train
│   ├── X_train.joblib                      # Preprocessed training features
│   ├── X_test.joblib                       # Preprocessed testing features
│   ├── y_train.joblib                      # Training labels
│   └── y_test.joblib                       # Testing labels
├── Streamlit/
│   └── app.py                              # Real-time fraud scoring & TreeSHAP web app
├── .gitattributes
├── .gitignore
└── README.md
```

### Notebook Execution Order
To reproduce the full pipeline from raw CSVs, run the notebooks inside `Notebooks/` in this exact sequence:
1. `Notebooks/Data_cleaning.ipynb`
2. `Notebooks/EDA.ipynb`
3. `Notebooks/Feature_Engineering.ipynb`
4. `Notebooks/Data_preprocessing.ipynb`
5. `Notebooks/Model_Training.ipynb`

---

## Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install Dependencies
```bash
pip install pandas numpy scikit-learn xgboost lightgbm joblib matplotlib seaborn streamlit
```

### 3. Run the Live Fraud Detection App
```bash
streamlit run Streamlit/app.py
```
Open **`http://localhost:8501`** in your browser, enter the **4 transaction parameters** (Transaction Amount, Merchant Category, Transaction Hour `0–23`, and Total Spent in Last 24 Hours), and click **Check Transaction** to see the live fraud score, decision, and TreeSHAP feature breakdown.

*(Optional — expose locally via Cloudflare Tunnel):*
```bash
cloudflared tunnel --url http://localhost:8501
```

---

## Tech Stack

- **Language:** Python 3.11
- **ML & Boosting:** LightGBM, XGBoost (CUDA GPU), Scikit-learn, Joblib
- **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
- **Deployment & Explainability:** Streamlit, LightGBM Built-in TreeSHAP (`pred_contrib=True`)

---

## References

1. L. Breiman, *"Random Forests,"* Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.
2. A. Dal Pozzolo et al., *"Learned lessons in credit card fraud detection from a practitioner perspective,"* Expert Systems with Applications, 2014. [[PDF]](https://dalpozz.github.io/static/pdf/FraudDetectionPaper_8.pdf)
3. T. Chen & C. Guestrin, *"XGBoost: A Scalable Tree Boosting System,"* ACM SIGKDD, 2016. [[arXiv]](https://arxiv.org/abs/1603.02754)
4. G. Ke et al., *"LightGBM: A Highly Efficient Gradient Boosting Decision Tree,"* NeurIPS, 2017. [[PDF]](https://proceedings.neurips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree.pdf)
5. K. Shenoy, *"Credit Card Transactions Fraud Detection Dataset (Sparkov),"* Kaggle. [[Dataset]](https://www.kaggle.com/datasets/kartik2112/fraud-detection)

---

## Author

**Mrinmoy Talukdar**<br>
Master of Computer Science with Specialization in AI<br>
Department of Computer Science and Engineering, Girijananda Chowdhury University, Assam<br>
*Guided by Ms. Mala Ahmed, Assistant Professor, Department of CSE, GCU*<br>
**LinkedIn:** [mrinmoy-talukdar-5867ab3b9](https://www.linkedin.com/in/mrinmoy-talukdar-5867ab3b9)
