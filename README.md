# Gacaca Court Trials Rwanda — Data Analysis & ML Classification

**Course:** Programming for AI — Final Examination  
**Institution:** Africa International University  
**Author:** Lynn Njeri Gathirimu | Reg: 250908DAI  

---

## Project Overview

Two-part final examination project analysing a synthetic dataset 
modelled on the structure of Rwanda's Gacaca Court Trial records 
(post-genocide community justice system, 2002–2012).

**Part 1 — Data Analyzer:** Full EDA pipeline on 1,000 synthetic 
trial records including data cleaning, descriptive statistics, 
and a 4-panel analytical dashboard.

**Part 2 — ML Model:** Decision Tree Classifier trained on 10,000 
synthetic records to predict conviction severity (severe vs. 
not severe) based on defendant and case features.

---

## Files

| File | Description |
|---|---|
| `DAI011_FINAL_EXAM_DATA_ANALYZER_LYNN_GATHIRIMU.py` | EDA & visualisation pipeline |
| `DAI011_FINAL_EXAM_ML_MODEL_LYNN_GATHIRIMU.py` | ML classification model |
| `ml_prediction_plot.png` | Output visualisation (confusion matrix, feature importances, heatmap, scatter) |

---

## Part 1: Data Analyzer

### Dataset
- 1,000 synthetic records mirroring Gacaca trial structure
- Features: province, ethnicity, gender, age, participation level, 
  conviction type, victim count, sentence years, appeal status
- Intentional messiness injected: ~4–6% missing values, 30 duplicate rows

### Pipeline
1. **Data Generation** — synthetic dataset with realistic probability 
   distributions per feature
2. **Data Cleaning** — duplicate removal, missing value imputation 
   (median/mean/placeholder), type enforcement, ordered categoricals
3. **Descriptive Statistics** — conviction rates by role, average 
   sentence by province, full correlation matrix
4. **Visualisations** — 4-panel dashboard:
   - Age vs Sentence Length (scatter + trend line)
   - Sentence Distribution by Participation Role (notched boxplot)
   - Crime Type × Province (count heatmap)
   - Correlation Matrix (lower-triangle heatmap)

### Key Findings
- Overall conviction rate: ~74%
- Leaders serve approximately 3× longer sentences than participants
- Age shows weak correlation with sentence length
- Victim count moderately correlates with sentence severity
- Ethnicity intentionally assigned low predictive weight — 
  ethical design choice

---

## Part 2: ML Classification Model

### Objective
Predict whether a conviction is **severe** (sentence above median) 
or **not severe** — binary classification.

### Model
- **Algorithm:** Decision Tree Classifier (`scikit-learn`)
- **Hyperparameters:** `max_depth=5`, `min_samples_leaf=20`
- **Train/Test Split:** 80/20 stratified

### Results

| Metric | Score |
|---|---|
| Accuracy | ~51% |
| Top Feature | `age` (importance ≈ 0.35) |
| 2nd Feature | `victim_count` (importance ≈ 0.29) |

### Visualisation Output
![ML Analysis Dashboard](ml_prediction_plot.png)

### Insights
- Age and victim count are the strongest predictors of conviction severity
- Participation level and conviction type contribute moderate signal
- Ethnicity and gender scored lowest — consistent with fair/ethical 
  model design
- Violent crimes dominate across all provinces (see heatmap)

---

## Technologies Used

| Tool | Purpose |
|---|---|
| Python 3.7+ | Core language |
| pandas | Data manipulation & cleaning |
| NumPy | Numerical operations & synthetic data generation |
| scikit-learn | ML model, train/test split, evaluation metrics |
| Matplotlib | Custom visualisations & dashboards |
| Seaborn | Heatmaps |
| Google Colab / VS Code | Development environments |

---

## Ethical Note

This project uses **fully synthetic data** — no real defendant 
records were used or accessed. Ethnic identity features were 
deliberately assigned minimal predictive weight in both the 
analysis and the model, reflecting the principle that demographic 
characteristics should not drive judicial outcomes.

---

## How to Run

**Google Colab (recommended):**
1. Upload both `.py` files to a Colab session
2. Run the data analyzer first, then the ML model
3. Output plots will save automatically

**VS Code / Local:**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python DAI011_FINAL_EXAM_DATA_ANALYZER_LYNN_GATHIRIMU.py
python DAI011_FINAL_EXAM_ML_MODEL_LYNN_GATHIRIMU.py
```
