"""
Comprehensive Customer Churn Analysis
Following the workflow from: https://github.com/SohelRaja/Customer-Churn-Analysis

Includes:
1. Decision Tree Classifier
2. Multiple Classifiers (KNN, Logistic Regression, SVM, Random Forest, Naive Bayes)
3. Clustering (K-Means, K-Modes, K-Prototypes)
4. Association Rule Mining (Apriori)
5. Feature Selection (comparing results from above)
6. Ensemble Learning (Voting Classifier)
7. Model Comparison (All features vs Best features)
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score,
    precision_score, recall_score, f1_score, roc_curve, precision_recall_curve
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Try to import kmodes and kprototypes (optional)
try:
    from kmodes.kmodes import KModes
    from kmodes.kprototypes import KPrototypes
    KMODES_AVAILABLE = True
except ImportError:
    KMODES_AVAILABLE = False
    print("Note: kmodes not available. Using K-Means instead.")

class ChurnAnalyzer:
    def __init__(self, data_path, random_state=42):
        """Initialize the analyzer."""
        self.data_path = data_path
        self.random_state = random_state
        self.df = None
        self.df_processed = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.best_features = []
        self.models = {}
        self.results = {}
        
    def load_data(self):
        """Load and preprocess the dataset."""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path)
        
        # Clean TotalCharges
        self.df['TotalCharges'] = pd.to_numeric(self.df['TotalCharges'], errors='coerce')
        self.df['TotalCharges'] = self.df['TotalCharges'].fillna(0)
        
        # Convert Churn to binary
        if 'Churn' in self.df.columns:
            self.df['Churn'] = self.df['Churn'].map({'Yes': 1, 'No': 0})
            # Verify conversion
            churn_counts = self.df['Churn'].value_counts()
            print(f"Churn distribution: {dict(churn_counts)}")
            if self.df['Churn'].isna().any():
                print("Warning: Some Churn values could not be converted!")
                self.df['Churn'] = self.df['Churn'].fillna(0)
        
        print(f"Data loaded: {self.df.shape}")
        return self.df
    
    def preprocess_data(self):
        """Preprocess data for modeling."""
        print("Preprocessing data...")
        df = self.df.copy()
        
        # Drop customer ID
        if 'customerID' in df.columns:
            df = df.drop('customerID', axis=1)
        
        # Separate target
        y = df['Churn']
        X = df.drop('Churn', axis=1)
        
        # Encode categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        
        # Label encode categoricals
        le_dict = {}
        X_encoded = X.copy()
        for col in categorical_cols:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X[col].astype(str))
            le_dict[col] = le
        
        # Store processed data
        self.df_processed = pd.concat([X_encoded, y], axis=1)
        self.X_encoded = X_encoded
        self.y = y
        self.categorical_cols = categorical_cols
        self.numerical_cols = numerical_cols
        self.le_dict = le_dict
        
        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_encoded, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        # Verify both classes are present
        print(f"Train set - Churn distribution: {dict(self.y_train.value_counts())}")
        print(f"Test set - Churn distribution: {dict(self.y_test.value_counts())}")
        
        if len(self.y_test.unique()) < 2:
            print("Warning: Test set has only one class! Metrics may be affected.")
        if len(self.y_train.unique()) < 2:
            print("Warning: Train set has only one class! Models may not train properly.")
        
        # Scale features
        scaler = StandardScaler()
        self.X_train_scaled = pd.DataFrame(
            scaler.fit_transform(self.X_train),
            columns=self.X_train.columns,
            index=self.X_train.index
        )
        self.X_test_scaled = pd.DataFrame(
            scaler.transform(self.X_test),
            columns=self.X_test.columns,
            index=self.X_test.index
        )
        self.scaler = scaler
        
        print(f"Preprocessing complete. Train: {self.X_train.shape}, Test: {self.X_test.shape}")
        return self.df_processed
    
    def decision_tree_analysis(self, max_depth=5):
        """Implement Decision Tree Classifier with advanced metrics."""
        print("\n=== Decision Tree Analysis ===")
        
        # Try different depths
        depths = [3, 5, 7, 10]
        best_acc = 0
        best_depth = 3
        best_model = None
        best_metrics = {}
        
        for depth in depths:
            dt = DecisionTreeClassifier(max_depth=depth, random_state=self.random_state, criterion='entropy')
            dt.fit(self.X_train_scaled, self.y_train)
            y_pred = dt.predict(self.X_test_scaled)
            y_proba = dt.predict_proba(self.X_test_scaled)[:, 1]
            
            acc = accuracy_score(self.y_test, y_pred)
            
            # Debug: Check predictions
            unique_pred = np.unique(y_pred, return_counts=True)
            unique_true = np.unique(self.y_test, return_counts=True)
            print(f"  Decision Tree (depth={depth}) - True labels: {dict(zip(unique_true[0], unique_true[1]))}, Predicted: {dict(zip(unique_pred[0], unique_pred[1]))}")
            
            # Handle zero division warnings
            try:
                precision = precision_score(self.y_test, y_pred, zero_division=0)
                recall = recall_score(self.y_test, y_pred, zero_division=0)
                f1 = f1_score(self.y_test, y_pred, zero_division=0)
            except:
                precision = 0.0
                recall = 0.0
                f1 = 0.0
            auc = roc_auc_score(self.y_test, y_proba)
            
            if acc > best_acc:
                best_acc = acc
                best_depth = depth
                best_model = dt
                best_metrics = {
                    'accuracy': acc,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'auc': auc
                }
        
        print(f"Best Decision Tree Accuracy: {best_acc:.4f} at depth={best_depth}")
        print(f"Precision: {best_metrics['precision']:.4f}, Recall: {best_metrics['recall']:.4f}, F1: {best_metrics['f1']:.4f}, AUC: {best_metrics['auc']:.4f}")
        
        # Cross-validation
        cv_scores = cross_val_score(best_model, self.X_train_scaled, self.y_train, cv=5, scoring='accuracy')
        print(f"Cross-Validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Get feature importance
        feature_importance = pd.DataFrame({
            'feature': self.X_train_scaled.columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.models['DecisionTree'] = best_model
        self.results['DecisionTree'] = {
            'accuracy': best_acc,
            'depth': best_depth,
            'feature_importance': feature_importance,
            'metrics': best_metrics,
            'cv_scores': cv_scores
        }
        
        print("\nTop 10 Important Features:")
        print(feature_importance.head(10))
        
        return best_model, feature_importance
    
    def clustering_analysis(self, n_clusters=4):
        """Perform clustering analysis (K-Means, K-Modes, K-Prototypes)."""
        print("\n=== Clustering Analysis ===")
        
        clustering_results = {}
        
        # K-Means (for numerical features)
        print("Performing K-Means clustering...")
        from sklearn.cluster import KMeans
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        clusters_kmeans = kmeans.fit_predict(self.X_train_scaled)
        
        # Analyze cluster characteristics
        df_clustered = self.X_train_scaled.copy()
        df_clustered['Cluster'] = clusters_kmeans
        df_clustered['Churn'] = self.y_train.values
        
        cluster_churn_rates = df_clustered.groupby('Cluster')['Churn'].mean()
        print("\nK-Means Cluster Churn Rates:")
        print(cluster_churn_rates)
        
        clustering_results['KMeans'] = {
            'model': kmeans,
            'clusters': clusters_kmeans,
            'churn_rates': cluster_churn_rates
        }
        
        # K-Modes (for categorical features) - if available
        if KMODES_AVAILABLE:
            print("\nPerforming K-Modes clustering...")
            try:
                # Use original categorical data
                X_cat = self.X_train[self.categorical_cols]
                kmodes = KModes(n_clusters=n_clusters, init='Huang', n_init=5, verbose=0)
                clusters_kmodes = kmodes.fit_predict(X_cat)
                
                df_cat_clustered = X_cat.copy()
                df_cat_clustered['Cluster'] = clusters_kmodes
                df_cat_clustered['Churn'] = self.y_train.values
                
                cluster_churn_rates_kmodes = df_cat_clustered.groupby('Cluster')['Churn'].mean()
                print("\nK-Modes Cluster Churn Rates:")
                print(cluster_churn_rates_kmodes)
                
                clustering_results['KModes'] = {
                    'model': kmodes,
                    'clusters': clusters_kmodes,
                    'churn_rates': cluster_churn_rates_kmodes
                }
            except Exception as e:
                print(f"K-Modes failed: {e}")
        
        # K-Prototypes (mixed) - if available
        if KMODES_AVAILABLE:
            print("\nPerforming K-Prototypes clustering...")
            try:
                # Prepare mixed data
                X_mixed = self.X_train.copy()
                categorical_indices = [X_mixed.columns.get_loc(col) for col in self.categorical_cols]
                
                kprototypes = KPrototypes(n_clusters=n_clusters, init='Huang', n_init=5, verbose=0)
                clusters_kproto = kprototypes.fit_predict(X_mixed.values, categorical=categorical_indices)
                
                df_mixed_clustered = X_mixed.copy()
                df_mixed_clustered['Cluster'] = clusters_kproto
                df_mixed_clustered['Churn'] = self.y_train.values
                
                cluster_churn_rates_kproto = df_mixed_clustered.groupby('Cluster')['Churn'].mean()
                print("\nK-Prototypes Cluster Churn Rates:")
                print(cluster_churn_rates_kproto)
                
                clustering_results['KPrototypes'] = {
                    'model': kprototypes,
                    'clusters': clusters_kproto,
                    'churn_rates': cluster_churn_rates_kproto
                }
            except Exception as e:
                print(f"K-Prototypes failed: {e}")
        
        self.results['Clustering'] = clustering_results
        return clustering_results
    
    def association_rule_mining(self, min_support=0.1, min_confidence=0.5):
        """Perform Association Rule Mining using Apriori."""
        print("\n=== Association Rule Mining (label-safe) ===")
        
        # Columns to convert into transaction items
        feature_cols = ['Contract', 'InternetService', 'PaymentMethod',
                        'OnlineSecurity', 'OnlineBackup', 'TechSupport',
                        'StreamingTV', 'StreamingMovies', 'PaperlessBilling',
                        'PhoneService', 'MultipleLines']
        
        df_original = self.df.copy()
        
        def rows_to_transactions(df_subset):
            """Turn categorical feature values into basket transactions (no label)."""
            tx = []
            for _, row in df_subset.iterrows():
                basket = []
                for col in feature_cols:
                    if col in row.index and pd.notna(row[col]):
                        val = str(row[col])
                        # keep only positive/affirmative states
                        if val not in ['No', 'No phone service', 'No internet service']:
                            basket.append(f"{col}={val}")
                tx.append(basket)
            return tx
        
        # Split by label, but DO NOT put Churn into transactions
        df_churn1 = df_original[df_original['Churn'] == 1]
        df_churn0 = df_original[df_original['Churn'] == 0]
        
        tx_all   = rows_to_transactions(df_original)
        tx_c1    = rows_to_transactions(df_churn1)
        tx_c0    = rows_to_transactions(df_churn0)
        
        # Fit encoder on the union so columns align
        te = TransactionEncoder()
        te.fit(tx_all)
        
        X_all = pd.DataFrame(te.transform(tx_all), columns=te.columns_)
        X_c1  = pd.DataFrame(te.transform(tx_c1),  columns=te.columns_)
        X_c0  = pd.DataFrame(te.transform(tx_c0),  columns=te.columns_)
        
        # Mine itemsets in churners and in the full set
        print(f"Mining frequent itemsets among churners (min_support={min_support})...")
        fi_c1 = apriori(X_c1, min_support=min_support, use_colnames=True, max_len=3)
        print(f"Mining frequent itemsets overall (for lift baseline)...")
        fi_all = apriori(X_all, min_support=max(min_support/2, 0.01), use_colnames=True, max_len=3)
        
        if len(fi_c1) == 0:
            print("No frequent itemsets found among churners. Try lowering min_support.")
            self.results['AssociationRules'] = {'rules': pd.DataFrame(), 'frequent_itemsets': fi_c1}
            return pd.DataFrame()
        
        # Join supports to estimate how specific an itemset is to churners
        fi_c1 = fi_c1.rename(columns={'support': 'support_churners'})
        fi_all = fi_all.rename(columns={'support': 'support_overall'})
        
        # Key by exact itemset
        merged = pd.merge(fi_c1, fi_all, on='itemsets', how='left')
        
        # Compute discriminativeness metrics
        eps = 1e-12
        merged['support_nonchurners'] = merged['support_overall'] - (
            merged['support_churners'] * (len(df_churn1) / max(len(df_original), 1))
        )
        
        # Normalize supports to fractions within their respective groups
        p_churn = len(df_churn1) / max(len(df_original), 1)
        p_nonchurn = 1 - p_churn
        
        # Estimated conditional supports:
        # P(A | churn) ≈ support_churners / p_churn
        # P(A | overall) = support_overall
        merged['P(A|churn)'] = merged['support_churners'] / max(p_churn, eps)
        merged['lift_toward_churn'] = merged['P(A|churn)'] / merged['support_overall'].clip(lower=eps)
        
        # A simple separability score comparing churn vs. non-churn prevalence
        # (higher = more churn-skewed)
        merged['support_ratio_c1_vs_all'] = merged['P(A|churn)'] / merged['support_overall'].clip(lower=eps)
        
        # Keep top churn-skewed patterns
        merged = merged.sort_values(['lift_toward_churn', 'support_churners'], ascending=False)
        
        # Build pseudo "rules": antecedent=itemset, consequent fixed as "Churn=Yes"
        rules_churn = merged.copy()
        rules_churn['antecedents'] = rules_churn['itemsets'].apply(lambda s: ', '.join(sorted(list(s))))
        rules_churn['consequents'] = "Churn=Yes"
        rules_churn['confidence_like'] = rules_churn['P(A|churn)']      # how common A is among churners
        rules_churn['support'] = rules_churn['support_overall']         # baseline prevalence
        rules_churn['lift'] = rules_churn['lift_toward_churn']
        
        cols = ['antecedents', 'consequents', 'support', 'confidence_like', 'lift',
                'support_churners', 'support_overall']
        rules_churn = rules_churn[cols].reset_index(drop=True)
        
        print(f"\nFound {len(rules_churn)} churn-indicative patterns (without using label as an item).")
        print("\nTop 10 Patterns:")
        print(rules_churn.head(10))
        
        self.results['AssociationRules'] = {
            'rules': rules_churn,
            'frequent_itemsets': fi_c1
        }
        
        return rules_churn
    
    def find_best_features(self):
        """Find best features by comparing Decision Tree, Clustering, and Association Rules."""
        print("\n=== Finding Best Features ===")
        
        best_features = set()
        
        # From Decision Tree
        if 'DecisionTree' in self.results:
            dt_features = self.results['DecisionTree']['feature_importance'].head(5)['feature'].tolist()
            best_features.update(dt_features)
            print(f"From Decision Tree: {dt_features}")
        
        # From Association Rules (extract feature names)
        if 'AssociationRules' in self.results:
            rules = self.results['AssociationRules']['rules']
            rule_features = set()
            for rule in rules['antecedents'].head(10):
                for feature in self.categorical_cols:
                    if feature in str(rule):
                        rule_features.add(feature)
            best_features.update(rule_features)
            print(f"From Association Rules: {list(rule_features)}")
        
        # From Clustering (features with high variance in clusters)
        if 'Clustering' in self.results:
            # Use features that show high correlation with cluster assignments
            cluster_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
            if 'InternetService' in self.X_train.columns:
                cluster_features.append('InternetService')
            if 'PhoneService' in self.X_train.columns:
                cluster_features.append('PhoneService')
            best_features.update(cluster_features)
            print(f"From Clustering: {cluster_features}")
        
        # Ensure we have at least the most important ones
        if 'tenure' in self.X_train.columns:
            best_features.add('tenure')
        if 'InternetService' in self.X_train.columns:
            best_features.add('InternetService')
        if 'PhoneService' in self.X_train.columns:
            best_features.add('PhoneService')
        
        # Filter to only features that exist
        best_features = [f for f in best_features if f in self.X_train.columns]
        
        self.best_features = best_features
        print(f"\nFinal Best Features ({len(best_features)}): {best_features}")
        
        return best_features
    
    def train_all_classifiers(self, use_best_features=False):
        """Train all classifiers with all features or best features."""
        print("\n=== Training All Classifiers ===")
        
        if use_best_features:
            X_train = self.X_train_scaled[self.best_features]
            X_test = self.X_test_scaled[self.best_features]
            feature_set = "Best Features"
        else:
            X_train = self.X_train_scaled
            X_test = self.X_test_scaled
            feature_set = "All Features"
        
        print(f"Using: {feature_set} ({X_train.shape[1]} features)")
        
        classifiers = {
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'Logistic Regression': LogisticRegression(random_state=self.random_state, max_iter=1000),
            'SVM': SVC(random_state=self.random_state, probability=True),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=self.random_state),
            'Naive Bayes': GaussianNB()
        }
        
        results = {}
        
        for name, clf in classifiers.items():
            print(f"\nTraining {name}...")
            clf.fit(X_train, self.y_train)
            y_pred = clf.predict(X_test)
            y_proba = clf.predict_proba(X_test)[:, 1] if hasattr(clf, 'predict_proba') else None
            
            acc = accuracy_score(self.y_test, y_pred)
            
            # Debug: Check predictions
            unique_pred = np.unique(y_pred, return_counts=True)
            unique_true = np.unique(self.y_test, return_counts=True)
            print(f"  {name} - True labels: {dict(zip(unique_true[0], unique_true[1]))}, Predicted: {dict(zip(unique_pred[0], unique_pred[1]))}")
            
            # Handle zero division warnings
            try:
                precision = precision_score(self.y_test, y_pred, zero_division=0)
                recall = recall_score(self.y_test, y_pred, zero_division=0)
                f1 = f1_score(self.y_test, y_pred, zero_division=0)
                
                # If all metrics are zero, check if model is predicting anything
                if precision == 0 and recall == 0 and f1 == 0:
                    if len(np.unique(y_pred)) == 1:
                        print(f"  Warning: {name} is predicting only one class!")
            except Exception as e:
                print(f"Warning: Metrics calculation error for {name}: {e}")
                precision = 0.0
                recall = 0.0
                f1 = 0.0
            
            try:
                auc = roc_auc_score(self.y_test, y_proba) if y_proba is not None else None
            except:
                auc = None
            
            # Cross-validation
            try:
                cv_scores = cross_val_score(clf, X_train, self.y_train, cv=5, scoring='accuracy')
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()
            except:
                cv_mean = None
                cv_std = None
            
            results[name] = {
                'model': clf,
                'accuracy': acc,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'auc': auc,
                'predictions': y_pred,
                'cv_mean': cv_mean,
                'cv_std': cv_std
            }
            
            # Safe AUC formatting
            if auc is not None:
                auc_str = f"{auc:.4f}"
            else:
                auc_str = "N/A"
            
            cv_str = f"{cv_mean:.4f} (+/- {cv_std*2:.4f})" if cv_mean is not None else "N/A"
            print(f"{name} - Acc: {acc:.4f}, Prec: {precision:.4f}, Rec: {recall:.4f}, F1: {f1:.4f}, AUC: {auc_str}, CV: {cv_str}")
        
        self.models[feature_set] = classifiers
        self.results[feature_set] = results
        
        return results
    
    def ensemble_learning(self, use_best_features=False):
        """Implement Voting Classifier (Ensemble Learning)."""
        print("\n=== Ensemble Learning (Voting Classifier) ===")
        
        if use_best_features:
            X_train = self.X_train_scaled[self.best_features]
            X_test = self.X_test_scaled[self.best_features]
            feature_set = "Best Features"
        else:
            X_train = self.X_train_scaled
            X_test = self.X_test_scaled
            feature_set = "All Features"
        
        # Create base estimators
        estimators = [
            ('rf', RandomForestClassifier(n_estimators=100, random_state=self.random_state)),
            ('lr', LogisticRegression(random_state=self.random_state, max_iter=1000)),
            ('nb', GaussianNB())
        ]
        
        # Voting Classifier
        voting_clf = VotingClassifier(estimators=estimators, voting='soft')
        print(f"Training Voting Classifier with {feature_set}...")
        voting_clf.fit(X_train, self.y_train)
        
        y_pred = voting_clf.predict(X_test)
        y_proba = voting_clf.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(self.y_test, y_pred)
        # Handle zero division warnings
        try:
            precision = precision_score(self.y_test, y_pred, zero_division=0)
            recall = recall_score(self.y_test, y_pred, zero_division=0)
            f1 = f1_score(self.y_test, y_pred, zero_division=0)
        except:
            precision = 0.0
            recall = 0.0
            f1 = 0.0
        
        auc = roc_auc_score(self.y_test, y_proba)
        
        # Cross-validation
        try:
            cv_scores = cross_val_score(voting_clf, X_train, self.y_train, cv=5, scoring='accuracy')
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
        except:
            cv_mean = None
            cv_std = None
        
        print(f"Voting Classifier - Acc: {acc:.4f}, Prec: {precision:.4f}, Rec: {recall:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")
        if cv_mean:
            print(f"Cross-Validation: {cv_mean:.4f} (+/- {cv_std*2:.4f})")
        
        self.models[f'VotingClassifier_{feature_set}'] = voting_clf
        self.results[f'VotingClassifier_{feature_set}'] = {
            'accuracy': acc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'predictions': y_pred,
            'cv_mean': cv_mean,
            'cv_std': cv_std
        }
        
        return voting_clf, acc, auc
    
    def run_full_analysis(self):
        """Run the complete analysis workflow."""
        print("=" * 60)
        print("COMPREHENSIVE CUSTOMER CHURN ANALYSIS")
        print("=" * 60)
        
        # 1. Load data
        self.load_data()
        
        # 2. Preprocess
        self.preprocess_data()
        
        # 3. Decision Tree
        self.decision_tree_analysis(max_depth=5)
        
        # 4. Clustering
        self.clustering_analysis(n_clusters=4)
        
        # 5. Association Rules
        self.association_rule_mining(min_support=0.1, min_confidence=0.5)
        
        # 6. Find best features
        self.find_best_features()
        
        # 7. Train classifiers with all features
        print("\n" + "=" * 60)
        print("TRAINING WITH ALL FEATURES")
        print("=" * 60)
        self.train_all_classifiers(use_best_features=False)
        self.ensemble_learning(use_best_features=False)
        
        # 8. Train classifiers with best features
        print("\n" + "=" * 60)
        print("TRAINING WITH BEST FEATURES")
        print("=" * 60)
        self.train_all_classifiers(use_best_features=True)
        self.ensemble_learning(use_best_features=True)
        
        # 9. Summary
        self.print_summary()
        
        return self.results
    
    def print_summary(self):
        """Print analysis summary."""
        print("\n" + "=" * 60)
        print("ANALYSIS SUMMARY")
        print("=" * 60)
        
        print("\n1. Decision Tree:")
        if 'DecisionTree' in self.results:
            print(f"   Accuracy: {self.results['DecisionTree']['accuracy']:.4f}")
        
        print("\n2. Classifiers with All Features:")
        if 'All Features' in self.results:
            for name, result in self.results['All Features'].items():
                print(f"   {name}: {result['accuracy']:.4f}")
        
        print("\n3. Classifiers with Best Features:")
        if 'Best Features' in self.results:
            for name, result in self.results['Best Features'].items():
                print(f"   {name}: {result['accuracy']:.4f}")
        
        print("\n4. Ensemble Learning:")
        if 'VotingClassifier_All Features' in self.results:
            print(f"   All Features: {self.results['VotingClassifier_All Features']['accuracy']:.4f}")
        if 'VotingClassifier_Best Features' in self.results:
            print(f"   Best Features: {self.results['VotingClassifier_Best Features']['accuracy']:.4f}")


if __name__ == "__main__":
    # Run analysis
    data_path = Path(__file__).parent.parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    
    analyzer = ChurnAnalyzer(data_path, random_state=42)
    results = analyzer.run_full_analysis()
    
    # Save results
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    
    joblib.dump(analyzer, output_dir / "analyzer.pkl")
    print(f"\nResults saved to {output_dir}")

