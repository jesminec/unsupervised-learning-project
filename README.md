# 🔍 Unsupervised Learning — AIML Module Project

> An end-to-end Unsupervised Learning project across two Automobile datasets: **K-Means Clustering** for car segmentation and **PCA + SVM** for vehicle silhouette classification. Covers data merging, EDA, clustering with elbow analysis, dimensionality reduction, and model comparison.

---

## 📁 Project Structure

```
car-clustering-vehicle-classification/
│
├── unsupervised_learning_project.ipynb   # Main Jupyter Notebook
├── unsupervised_learning_project.html    # HTML export of the notebook
│
├── Car_name.csv           # Car names dataset           (398 rows × 1 col)
├── Car-Attributes.json    # Car attributes dataset      (398 rows × 8 cols)
│
├── vehicle.csv            # Vehicle silhouette dataset  (846 rows × 19 cols)
│
└── README.md
```

---

## 🗂️ Project Overview

| Part | Domain | Technique | Marks |
|------|--------|-----------|-------|
| Part A | Automobile — Car Segmentation | K-Means Clustering | 30 |
| Part B | Automobile — Vehicle Classification | PCA + SVM | 30 |
| **Total** | | | **60** |

---

## 🚗 Part A — Car Segmentation with K-Means Clustering (30 Marks)

**Domain:** Automobile  
**Context:** City-cycle fuel consumption data for cars, described by 3 multivalued discrete and 5 continuous attributes.  
**Objective:** Apply K-Means Clustering on the merged car dataset to segment cars into meaningful categories.

---

### Datasets: `Car_name.csv` + `Car-Attributes.json` → Merged

**`Car_name.csv`** — Car Identifiers (398 rows × 1 column)

| Column | Description | Type |
|--------|-------------|------|
| `car_name` | Unique name of the car | string |

**`Car-Attributes.json`** — Car Attributes (398 rows × 8 columns)

| Column | Description | Type | Attribute Type |
|--------|-------------|------|---------------|
| `mpg` | Miles per gallon (fuel efficiency) | float64 | Continuous |
| `cyl` | Number of cylinders | int64 | Multi-valued discrete |
| `disp` | Engine displacement | float64 | Continuous |
| `hp` | Horsepower | object | Continuous ⚠️ |
| `wt` | Weight of the car | int64 | Continuous |
| `acc` | Acceleration | float64 | Continuous |
| `yr` | Model year | int64 | Multi-valued discrete |
| `origin` | Country of origin | int64 | Multi-valued discrete |

**After merging:** shape = **(398 × 9)** (`car_name` + 8 attributes)

> ⚠️ **Data Cleaning Note:** The `hp` (horsepower) column is stored as `object` type and contains **6 entries with `'?'`** as placeholder values that must be detected and imputed before clustering.

---

### Steps & Tasks

**1. Data Understanding & Exploration**
- Read `Car_name.csv` and `Car-Attributes.json` into separate DataFrames
- Merge both into a single DataFrame → **(398 × 9)**
- Print 5-point summary of numerical features and share insights

**2. Data Preparation & Analysis**
- Feature-wise % of missing values → impute with best approach
- Check and remove duplicate rows
- Pairplot for all features
- Scatterplot: `wt` vs `disp`, coloured by `cyl` → share insights
- Scatterplot: `wt` vs `mpg`, coloured by `cyl` → share insights
- Detect unexpected values in all features (e.g., `'?'` in `hp`)

**3. Clustering**
- Apply K-Means for k = 2 to 10; record inertia (Within-Cluster Sum of Squares)
- Plot elbow curve and highlight the optimal elbow point(s)
- Retrain K-Means on the optimal k
- Add a `Cluster` label column to the DataFrame
- Visualise clusters with colour-coded scatter plot
- Predict cluster assignment for a new data point

---

## 🚌 Part B — Vehicle Silhouette Classification with PCA + SVM (30 Marks)

**Domain:** Automobile  
**Context:** Vehicle silhouettes captured from multiple angles for four "Corgie" model vehicles — a double-decker bus, Chevrolet van, Saab 9000, and Opel Manta 400. The bus and van are expected to be easily distinguishable; separating the two car types is the harder problem.  
**Objective:** Apply PCA for dimensionality reduction, train SVM classifiers, and compare performance before and after PCA.

---

### Dataset: `vehicle.csv`

- **Rows:** 846 vehicles  
- **Columns:** 19 (18 numeric geometric features + 1 target class)  
- **Missing values:** 41 total across 14 features (see table below)  
- **Duplicates:** 0

#### Class Distribution

| Class | Count | Percentage |
|-------|-------|-----------|
| `car` | 429 | 50.7% |
| `bus` | 218 | 25.8% |
| `van` | 199 | 23.5% |

#### Feature Dictionary (all numeric — geometric silhouette features)

| Column | Type | Nulls |
|--------|------|-------|
| `compactness` | int64 | 0 |
| `circularity` | float64 | 5 |
| `distance_circularity` | float64 | 4 |
| `radius_ratio` | float64 | 6 |
| `pr.axis_aspect_ratio` | float64 | 2 |
| `max.length_aspect_ratio` | int64 | 0 |
| `scatter_ratio` | float64 | 1 |
| `elongatedness` | float64 | 1 |
| `pr.axis_rectangularity` | float64 | 3 |
| `max.length_rectangularity` | int64 | 0 |
| `scaled_variance` | float64 | 3 |
| `scaled_variance.1` | float64 | 2 |
| `scaled_radius_of_gyration` | float64 | 2 |
| `scaled_radius_of_gyration.1` | float64 | 4 |
| `skewness_about` | float64 | 6 |
| `skewness_about.1` | float64 | 1 |
| `skewness_about.2` | float64 | 1 |
| `hollows_ratio` | int64 | 0 |
| `class` *(target)* | string | 0 |

> ⚠️ **Data Cleaning Note:** 41 null values are spread across 14 feature columns. All features are numeric — impute missing values before standardisation.

---

### Steps & Tasks

**1. Data Understanding & Cleaning**
- Read `vehicle.csv`, check null % per feature, impute appropriately
- Visualise class distribution as a pie chart with percentages
- Check and handle duplicate rows (0 found)

**2. Data Preparation**
- Split into X (18 features) and Y (`class`)
- Standardise X using `StandardScaler` (required before PCA)

**3. Model Building**
- Train base **SVM** on full 18 features → print classification metrics
- Apply **PCA with 10 components** → visualise cumulative variance explained
- Draw a horizontal threshold line at **90% variance**
- Re-apply PCA selecting the **minimum components that explain ≥ 90% variance**
- Train **SVM on PCA-reduced components** → print classification metrics and share insights

**4. Performance Improvement**
- Train a third SVM on PCA components with **hyperparameter tuning** (e.g., `C`, `kernel`, `gamma`)
- Share the best parameters found
- Print metrics and compare all three models:
  - Model 1: SVM on full features (18 dims)
  - Model 2: SVM on PCA components (≥90% variance)
  - Model 3: Tuned SVM on PCA components

**5. PCA Theory**
- Explain pre-requisites and assumptions of PCA
- Explain advantages and limitations of PCA

---

## 🛠️ Tech Stack

- **Language:** Python 3.x
- **Notebook:** Jupyter Notebook
- **Libraries:**

```
pandas            # Data manipulation
numpy             # Numerical operations
matplotlib        # Static plots (elbow curve, pie chart, scatter)
seaborn           # Pairplot, scatterplot
scikit-learn      # KMeans, SVM, PCA, StandardScaler, metrics
```

---

## ⚙️ Setup & Usage

```bash
# Clone the repository
git clone https://github.com/<your-username>/unsupervised-learning-aiml-project.git
cd unsupervised-learning-aiml-project

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# Launch the notebook
jupyter notebook unsupervised_learning_project.ipynb
```

---

## 📈 Key Findings (Summary)

**Part A — Car Clustering:**
- `Car_name.csv` (398 × 1) and `Car-Attributes.json` (398 × 8) merge cleanly into a **(398 × 9)** DataFrame
- `hp` contains **6 `'?'` placeholders** (the only data quality issue) that must be handled before clustering
- K-Means elbow analysis over k=2–10 determines the optimal number of car segments; `wt` and `disp` show strong separation by cylinder count, making them key clustering features

**Part B — Vehicle PCA + SVM:**
- `vehicle.csv` has **846 rows, 18 numeric features, 41 missing values** spread across 14 columns — no duplicates
- Class distribution is moderately imbalanced: car (50.7%), bus (25.8%), van (23.5%)
- PCA reduces 18 dimensions while retaining ≥90% variance, significantly cutting model complexity
- SVM performance is compared across three configurations: full features → PCA-reduced → tuned PCA-reduced, demonstrating the trade-off between dimensionality reduction and classification accuracy

---

## 📋 Submission Checklist

- [x] `.ipynb` notebook with all code, outputs, and markdown explanations
- [x] `.html` export of the notebook
- [x] All code cells have visible outputs
- [x] Insights documented for every question
- [x] No plagiarism

---

## 📄 License

This project was completed as part of the **Great Learning AIML Programme** coursework.  
Educational use only.

---

*Made with 🔍 and Python*
