# Comprehensive Customer Churn Analysis System

A complete machine learning pipeline for customer churn prediction and analysis, featuring multiple classification algorithms, clustering, association rule mining, and interactive visualizations.

---

## Project Overview

This project implements a comprehensive customer churn analysis system combining multiple machine learning techniques:

- **Classification**: Decision Tree, KNN, Logistic Regression, SVM, Random Forest, Naive Bayes
- **Clustering**: K-Means, K-Modes, K-Prototypes
- **Pattern Discovery**: Association rule mining using Apriori algorithm
- **Feature Selection**: Automated feature importance ranking
- **Ensemble Learning**: Voting classifier for improved predictions
- **Explainability**: SHAP-based model interpretation
- **Interactive Dashboard**: Streamlit web interface with visualizations

The system works with the Telco Customer Churn dataset but can be adapted for other churn prediction tasks.

---

## Directory Structure

```
Ml/
├── analysis/
│   ├── __init__.py
│   ├── churn_analysis.py          # Main analysis engine
│   └── results/                    # Saved analysis results
│
├── dashboard/
│   ├── __init__.py
│   └── comprehensive_dashboard.py  # Streamlit interface
│
├── models/                         # Saved model files
│   ├── association_rules.pkl
│   ├── cluster_models.pkl
│   ├── preprocessing.pkl
│   └── shap_explainer.pkl
│
├── venv312/                        # Python virtual environment
│
├── run_dashboard.py                # Quick launcher script
├── requirements.txt                # Python dependencies
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
└── README.md
```

---

## Data Preprocessing

The preprocessing pipeline handles data loading, cleaning, encoding, splitting, and scaling.

### Loading and Cleaning

**Load Data:**
- Reads CSV into pandas DataFrame
- Converts `TotalCharges` to numeric, fills NaN with 0
- Converts `Churn` from 'Yes'/'No' to binary 1/0
- Validates both classes present in dataset

**Data Cleaning:**
- Removes `customerID` column (non-predictive identifier)
- Separates features (X) from target variable (y = Churn)
- Identifies categorical and numerical columns automatically

### Categorical Encoding

**Label Encoding** applied to all categorical variables:
- Each category mapped to integer codes (0, 1, 2, ...)
- Examples:
  - Contract: Month-to-month → 0, One year → 1, Two year → 2
  - InternetService: DSL → 0, Fiber optic → 1, No → 2
- Encoders stored in `le_dict` for inverse transformation

### Train-Test Split

**Configuration:**
- Split ratio: 80% training, 20% testing
- Stratification: Maintains churn class distribution
- Random state: 42 (reproducible results)
- Validation: Both classes present in train/test sets

### Feature Scaling

**StandardScaler** normalization:
- Formula: `(x - mean) / std`
- Fitted on training data only (prevents data leakage)
- Applied to both train and test sets
- Scaler stored for future predictions

### Output Variables

- `X_train`, `X_test`: Encoded features (not scaled)
- `X_train_scaled`, `X_test_scaled`: Scaled features (for models)
- `y_train`, `y_test`: Binary target variables
- `categorical_cols`, `numerical_cols`: Column type lists
- `le_dict`: Label encoders dictionary
- `scaler`: Fitted StandardScaler object

---

## Feature Engineering

Two approaches for feature selection and engineering:

### Automatic Feature Selection

The `find_best_features()` method combines insights from multiple techniques:

**From Decision Tree:**
- Top 5 features by Gini impurity reduction
- Features frequent in decision splits

**From Association Rules:**
- Categorical features in high-confidence rules
- Features co-occurring with churn patterns

**From Clustering:**
- Features with high variance across clusters
- Default important: `tenure`, `MonthlyCharges`, `TotalCharges`
- Service features: `InternetService`, `PhoneService`

**Final Selection:**
- Combines all identified features
- Removes duplicates
- Filters to existing features only
- Typically 8-15 most predictive features

### Feature Sets

- **All Features**: All available features after preprocessing (19-20 features)
- **Best Features**: Selected subset from feature selection (8-15 features)

Both sets used for model training to enable performance comparison.

---

## Machine Learning Models

Multiple classification algorithms with distinct characteristics:

### Model Descriptions

**1. Decision Tree**
- Entropy-based splits, depths tested [3, 5, 7, 10]
- Interpretable rules and feature importance
- Best depth selected by accuracy

**2. K-Nearest Neighbors (KNN)**
- Instance-based learning, k=5 neighbors
- Euclidean distance metric
- Non-parametric classification

**3. Logistic Regression**
- Linear classification, sigmoid activation
- L2 regularization, max_iter=1000
- Baseline model with interpretable coefficients

**4. Support Vector Machine (SVM)**
- RBF kernel, non-linear boundaries
- Probability estimates enabled
- Handles complex decision boundaries

**5. Random Forest**
- Ensemble of 100 decision trees
- Feature importance and SHAP support
- High accuracy, reduced overfitting

**6. Naive Bayes**
- Gaussian distribution assumption
- Fast training, probabilistic predictions
- Assumes feature independence

**7. Voting Classifier (Ensemble)**
- Soft voting of Random Forest, Logistic Regression, Naive Bayes
- Weighted average of probability predictions
- Improved generalization

### Evaluation Metrics

Each model evaluated on:
- **Accuracy**: Overall correctness
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under ROC curve
- **Cross-Validation**: 5-fold stratified CV for robustness

---

## Clustering Analysis

Groups customers into risk segments based on behavioral patterns.

### K-Means Clustering

**Algorithm:**
1. Initialize 4 random cluster centers (centroids)
2. Assign customers to nearest centroid (Euclidean distance)
3. Recalculate centroids as mean of assigned customers
4. Repeat until convergence

**Distance Calculation:**
- Euclidean: `sqrt(sum((x_i - centroid_i)^2))`
- Works on scaled numerical features (mean=0, std=1)

**Parameters:**
- `n_clusters=4`: Creates 4 segments
- `n_init=10`: Best of 10 random initializations
- `random_state=42`: Reproducible results

**Example Output:**
- Cluster 0: Low tenure (5 months), High charges ($90) → 45% churn (High Risk)
- Cluster 1: Medium tenure (25 months), Medium charges ($65) → 20% churn (Medium Risk)
- Cluster 2: High tenure (60 months), Low charges ($45) → 8% churn (Low Risk)

### K-Modes Clustering (Optional)

**For categorical data only:**
- Uses mode (most frequent value) instead of mean
- Hamming distance: Count of mismatched categories
- Huang initialization for better starting points
- Identifies service combination patterns

### K-Prototypes Clustering (Optional)

**For mixed data types:**
- Combines K-Means (numerical) + K-Modes (categorical)
- Weighted distance: `numerical_distance + gamma * categorical_distance`
- Most comprehensive clustering approach

### Risk Category Assignment

Clusters labeled by churn rates:
1. Calculate churn rate per cluster: `(churned / total) * 100`
2. Sort clusters by churn rate (low to high)
3. Assign labels:
   - Lowest → Low Risk (Green)
   - Middle → Medium Risk (Yellow)
   - Highest → High Risk (Red)

---

## Association Rule Mining

Discovers feature patterns that predict churn using the Apriori algorithm.

### Algorithm Overview

**Core Principle:**
- If a pattern is frequent, all subsets are also frequent
- Enables efficient pruning of candidate patterns

### Step-by-Step Process

**1. Create Transactions**
- Each customer = one transaction "basket"
- Only categorical features included
- Format: `["Contract=Month-to-month", "InternetService=Fiber", ...]`
- Filters negative values ('No', 'No phone service')
- **Critical**: Churn is NOT in transactions (prevents data leakage)

**2. Split by Churn Status**
- Churners: Customers with Churn=1
- Non-churners: Customers with Churn=0
- Separate transaction sets created

**3. Encode Transactions**
- TransactionEncoder converts to binary matrix
- Rows = customers, Columns = feature-value combinations
- Value = 1 if present, 0 otherwise

**4. Find Frequent Itemsets**
- Level 1: Single features (min 10% support)
- Level 2: Feature pairs (min 10% support)
- Level 3: Feature triplets (min 10% support)
- Uses Apriori property for pruning

**5. Calculate Metrics**
- **Support (churners)**: Frequency in churned customers
- **Support (overall)**: Frequency in all customers
- **Confidence P(A|churn)**: `support_churners / proportion_of_churners`
- **Lift**: `P(A|churn) / support_overall`
  - Lift > 1: More common in churners
  - Lift = 1: Equally common
  - Lift < 1: Less common in churners

**6. Generate Rules**
- Format: IF [feature pattern] THEN Churn=Yes
- Antecedent: Feature combination
- Consequent: "Churn=Yes" (for display only)
- Ranked by Lift then Support

### Example Rule

**Rule:** IF Contract=Month-to-month AND InternetService=Fiber THEN Churn=Yes

- Support (churners): 0.20 (20% of churned customers)
- Support (overall): 0.15 (15% of all customers)
- Confidence: 0.74 (74% churn probability with pattern)
- Lift: 2.47 (2.47x more likely to churn)

**Interpretation:** Customers with month-to-month contracts and fiber internet have 74% churn probability, 2.47 times higher than average.

### Why Churn is NOT in Transactions

**Design Decision:**
- Churn is the target variable (what we predict)
- Including it would be data leakage (circular reasoning)
- Instead: Find patterns in churners, compare to overall patterns
- Result: Genuine predictive patterns

### Parameters

- **min_support**: 0.1 (10% minimum frequency)
- **max_len**: 3 (maximum features per pattern)
- **min_confidence**: Not used as filter, calculated for information

---

## SHAP Model Explainability

SHAP (SHapley Additive exPlanations) explains individual predictions.

### Understanding Base Value

**Base Value (e.g., 0.265):**
- Average predicted churn probability across training set
- Starting point before considering customer features
- Formula: `mean(model.predict_proba(X_train)[:, 1])`

**Example:**
- Base value: 0.265 (26.5% baseline)
- Feature contributions: +0.15, -0.05, +0.10
- Final prediction: 0.265 + 0.15 - 0.05 + 0.10 = 0.465 (46.5%)

**Purpose:**
- Provides context: Above or below average risk?
- Shows model's overall churn rate estimate
- Baseline for feature impact comparison

### SHAP Values

**Calculation:**
- Marginal contribution of each feature
- Based on Shapley values from game theory
- Ensures: `prediction = base_value + sum(SHAP_values)`

**Interpretation:**
- **Positive SHAP**: Increases churn risk
- **Negative SHAP**: Decreases churn risk
- **Magnitude**: Larger = stronger impact

**TreeExplainer (Random Forest):**
- Efficient for tree-based models
- Exact Shapley values from tree structure
- Much faster than general explainers

### Outputs

**Global Feature Importance:**
- Mean absolute SHAP across predictions
- Shows most important features overall
- Bar chart ranking

**Individual Customer:**
- Feature contributions for specific customer
- Waterfall chart: How prediction is built
- Table: Actual values and impacts
- Explains why customer predicted to churn

---

## Dashboard Visualizations

Streamlit dashboard with five main tabs:

### Tab 1: Overview & Summary

- **Model Comparison**: Side-by-side accuracy for all models
- **All Features vs Best Features**: Separate displays
- **ROC Curves**: Overlay of all classifiers with AUC values
- **Detailed Table**: Precision, Recall, F1, AUC, CV scores
- **Best Features List**: Selected important features

### Tab 2: Decision Tree

- **Tree Visualization**: Simplified structure (depth 3)
  - Color-coded nodes (Blue=No Churn, Orange=Churn)
  - Shows conditions, Gini, samples, distribution
- **Feature Importance**: Top 15 ranked features
- **Metrics**: Accuracy, Precision, Recall, F1, CV scores

### Tab 3: Association Rules

- **Key Metrics**: Pattern count, avg confidence, max lift
- **Top 10 Rules Table**: IF-THEN format, ranked by strength
- **Confidence Bar Chart**: Top 15 patterns
- **Lift Bar Chart**: Shows strength vs baseline
- **Scatter Plot**: Confidence vs Lift matrix
  - Bubble size = support
  - Top-right = strongest rules

### Tab 4: Clustering

- **Risk Groups**: Low/Medium/High categories
  - Color coding: Green/Yellow/Red
- **Characteristics Table**: Customers, churn rates, averages
- **Scatter Plot**: Tenure vs Monthly Charges
  - Color by risk category
  - Interactive hover details
- **Summary Metrics**: Customers per risk group

### Tab 5: SHAP Explainability

- **Global Importance**: Top 20 features by mean SHAP
- **Customer Profile**: Key attributes display
- **Feature Contributions**: Top 10 affecting prediction
  - Actual values shown
  - SHAP impact with direction
- **Waterfall Chart**: Prediction breakdown
  - Starts from base value
  - Shows each feature contribution
  - Final probability displayed
- **Prediction Metrics**: Probability, Risk Level, Base Value

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup Steps

**1. Navigate to project:**
```bash
cd Ml
```

**2. Create virtual environment:**
```bash
# Create environment
python -m venv venv312

# Activate (Windows)
venv312\Scripts\activate

# Activate (Linux/Mac)
source venv312/bin/activate
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

**4. Verify installation:**
```bash
python -c "import streamlit, pandas, sklearn, shap, mlxtend; print('All packages installed')"
```

**5. Optional - Install K-Modes:**
```bash
pip install kmodes
```

---

### Dashboard 

**Launch:**
```bash
python run_dashboard.py
# or
streamlit run dashboard/comprehensive_dashboard.py
```

**Steps:**
1. **Load Data**: Auto-loads CSV or upload custom file
2. **Run Analysis**: Click "Run Full Analysis" button (2-5 minutes)
3. **Explore Results**: Navigate through five tabs
4. **SHAP Analysis**: Select customer index, click "Show SHAP Explanation"
5. **Save Results**: Auto-cached in session, saved to `analysis/results/analyzer.pkl`


### Data Requirements

- **Format**: CSV file
- **Required**: 'Churn' column (target variable)
- **Optional**: 'customerID' (auto-dropped)
- **Missing Values**: Auto-handled (TotalCharges → 0)
- **Data Types**: Mixed (categorical and numerical)

### Model Configuration

- **Train-Test**: 80/20 stratified split
- **Random State**: 42 (reproducibility)
- **Cross-Validation**: 5-fold stratified
- **Scaling**: StandardScaler (mean=0, std=1)
- **Encoding**: LabelEncoder for categoricals

### Performance

- **Analysis Time**: 2-5 minutes (dataset dependent)
- **Memory**: Moderate (handles ~100K rows efficiently)
- **SHAP**: Computed on sample (100 test customers)

### File Formats

- **Models**: .pkl files (joblib)
- **Results**: Stored in analyzer object
- **Visualizations**: Generated on-the-fly (Plotly)

### Limitations

- Apriori slow with very low min_support
- SHAP limited to 100-customer sample
- Dashboard requires sufficient memory for large datasets

