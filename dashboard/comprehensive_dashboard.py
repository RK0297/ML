"""
Comprehensive Churn Analysis Dashboard
Based on: https://github.com/SohelRaja/Customer-Churn-Analysis

Includes:
- Decision Tree Analysis
- Multiple Classifiers Comparison
- Clustering Analysis (K-Means, K-Modes, K-Prototypes)
- Association Rule Mining
- Feature Selection
- Ensemble Learning
- SHAP Explainability
- Comprehensive Visualizations
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import analysis module
try:
    from analysis.churn_analysis import ChurnAnalyzer
    from sklearn.ensemble import RandomForestClassifier
    ANALYSIS_AVAILABLE = True
except ImportError:
    ANALYSIS_AVAILABLE = False
    st.warning("Analysis module not found. Some features may be limited.")

# Page config
st.set_page_config(layout="wide", page_title="Comprehensive Churn Analysis Dashboard")

st.title("Comprehensive Customer Churn Analysis Dashboard")
st.markdown("""
**Complete ML Analysis Workflow**: Decision Trees | Multiple Classifiers | Clustering | Association Rules | SHAP
""")

# Paths
DEFAULT_CSV = Path(__file__).parent.parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RESULTS_DIR = Path(__file__).parent.parent / "analysis" / "results"

# ============================================================================
# SIDEBAR
# ============================================================================

st.sidebar.header("⚙️ Configuration")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=['csv'])
run_analysis = st.sidebar.button("🚀 Run Full Analysis", type="primary")
load_saved = st.sidebar.button("📂 Load Saved Analysis")

# ============================================================================
# DATA LOADING
# ============================================================================

@st.cache_data
def load_data(uploaded_file=None):
    """Load dataset."""
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    elif DEFAULT_CSV.exists():
        return pd.read_csv(DEFAULT_CSV)
    else:
        return None

# Load data
df_raw = load_data(uploaded_file)

if df_raw is not None:
    st.write("**Dataset Preview:**")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", f"{len(df_raw):,}")
    with col2:
        st.metric("Features", df_raw.shape[1])
    with col3:
        churn_rate = (df_raw['Churn'].map({'Yes': 1, 'No': 0}).mean() * 100) if 'Churn' in df_raw.columns else 0
        st.metric("Churn Rate", f"{churn_rate:.2f}%")
    
    st.dataframe(df_raw.head(10), use_container_width=True)
    st.markdown("---")
    
    # Initialize analyzer
    if 'analyzer' not in st.session_state or run_analysis:
        if run_analysis:
            with st.spinner("Running comprehensive analysis (this may take a few minutes)..."):
                try:
                    analyzer = ChurnAnalyzer(DEFAULT_CSV, random_state=42)
                    results = analyzer.run_full_analysis()
                    st.session_state.analyzer = analyzer
                    st.session_state.results = results
                    st.success("Analysis completed!")
                except Exception as e:
                    st.error(f"Analysis error: {str(e)}")
                    st.write("Please ensure all required packages are installed.")
        elif load_saved and RESULTS_DIR.exists() and (RESULTS_DIR / "analyzer.pkl").exists():
            try:
                analyzer = joblib.load(RESULTS_DIR / "analyzer.pkl")
                st.session_state.analyzer = analyzer
                st.success("Saved analysis loaded!")
            except:
                st.warning("Could not load saved analysis.")
    
    # Main tabs
    if 'analyzer' in st.session_state:
        analyzer = st.session_state.analyzer
        
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Overview & Summary",
            "Decision Tree",
            "Association Rules",
            "Clustering",
            "SHAP Explainability"
        ])
        
        # TAB 1: Overview & Summary
        with tab1:
            st.header("Analysis Overview & Summary")
            
            # Key metrics - All Model Accuracies
            st.subheader("All Model Accuracies")
            
            # Collect all model accuracies
            all_models = []
            best_models = []
            
            if 'DecisionTree' in analyzer.results:
                all_models.append({
                    'name': 'Decision Tree',
                    'accuracy': analyzer.results['DecisionTree']['accuracy']
                })
            
            if 'All Features' in analyzer.results:
                for name, result in analyzer.results['All Features'].items():
                    all_models.append({
                        'name': name,
                        'accuracy': result['accuracy']
                    })
            
            if 'Best Features' in analyzer.results:
                for name, result in analyzer.results['Best Features'].items():
                    best_models.append({
                        'name': name,
                        'accuracy': result['accuracy']
                    })
            
            # Display All Features models
            if all_models:
                st.write("**All Features Models:**")
                cols = st.columns(min(4, len(all_models)))
                for idx, model_info in enumerate(all_models):
                    with cols[idx % 4]:
                        st.metric(
                            model_info['name'], 
                            f"{model_info['accuracy']*100:.2f}%"
                        )
            
            # Display Best Features models
            if best_models:
                st.write("**Best Features Models:**")
                cols = st.columns(min(4, len(best_models)))
                for idx, model_info in enumerate(best_models):
                    with cols[idx % 4]:
                        st.metric(
                            model_info['name'], 
                            f"{model_info['accuracy']*100:.2f}%"
                        )
            
            st.markdown("---")
            
            # Best Features
            st.subheader("Selected Best Features")
            if analyzer.best_features:
                st.write(f"**{len(analyzer.best_features)} features selected:**")
                cols = st.columns(min(5, len(analyzer.best_features)))
                for i, feat in enumerate(analyzer.best_features):
                    with cols[i % 5]:
                        st.write(f"• {feat}")
            
            # Comparison chart
            st.markdown("---")
            st.subheader("Model Comparison")
            
            comparison_data = []
            
            # All features
            if 'All Features' in analyzer.results:
                for name, result in analyzer.results['All Features'].items():
                    comparison_data.append({
                        'Model': name,
                        'Accuracy': result['accuracy'],
                        'Feature Set': 'All Features'
                    })
            
            # Best features
            if 'Best Features' in analyzer.results:
                for name, result in analyzer.results['Best Features'].items():
                    comparison_data.append({
                        'Model': name,
                        'Accuracy': result['accuracy'],
                        'Feature Set': 'Best Features'
                    })
            
            if comparison_data:
                df_compare = pd.DataFrame(comparison_data)
                fig = px.bar(df_compare, x='Model', y='Accuracy', color='Feature Set',
                           barmode='group', title='Model Accuracy Comparison',
                           labels={'Accuracy': 'Accuracy', 'Model': 'Classifier'})
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
            
            # Detailed Results Table
            st.markdown("---")
            st.subheader("Detailed Classifier Results")
            
            if 'All Features' in analyzer.results:
                all_results = []
                for name, result in analyzer.results['All Features'].items():
                    auc_value = result.get('auc', 0)
                    if auc_value is None:
                        auc_value = 0
                    all_results.append({
                        'Classifier': name,
                        'Accuracy': result['accuracy'],
                        'Precision': result.get('precision', 0),
                        'Recall': result.get('recall', 0),
                        'F1-Score': result.get('f1', 0),
                        'AUC-ROC': auc_value,
                        'CV Accuracy': result.get('cv_mean', 0)
                    })
                
                df_all = pd.DataFrame(all_results)
                st.dataframe(df_all, use_container_width=True, hide_index=True)
            
            # ROC Curve visualization
            st.markdown("---")
            st.subheader("ROC Curves Comparison")
            from sklearn.metrics import roc_curve
            
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                                         name='Random Classifier', line=dict(dash='dash', color='gray')))
            
            # Plot ROC for all classifiers
            if 'All Features' in analyzer.results:
                for name, result in analyzer.results['All Features'].items():
                    model = result['model']
                    if hasattr(model, 'predict_proba'):
                        try:
                            y_proba = model.predict_proba(analyzer.X_test_scaled.values)[:, 1]
                            fpr, tpr, _ = roc_curve(analyzer.y_test, y_proba)
                            auc = result.get('auc', 0) or 0
                            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines',
                                                         name=f'{name} (AUC={auc:.3f})'))
                        except:
                            pass
            
            fig_roc.update_layout(
                title='ROC Curves - All Classifiers',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate',
                height=600)
            st.plotly_chart(fig_roc, use_container_width=True)
        
        # TAB 2: Decision Tree
        with tab2:
            st.header("Decision Tree Classifier Analysis")
            
            if 'DecisionTree' in analyzer.results:
                dt_result = analyzer.results['DecisionTree']
                
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.metric("Accuracy", f"{dt_result['accuracy']*100:.2f}%")
                with col2:
                    st.metric("Optimal Depth", dt_result['depth'])
                with col3:
                    if 'metrics' in dt_result:
                        st.metric("Precision", f"{dt_result['metrics']['precision']*100:.2f}%")
                with col4:
                    if 'metrics' in dt_result:
                        st.metric("Recall", f"{dt_result['metrics']['recall']*100:.2f}%")
                with col5:
                    if 'metrics' in dt_result:
                        st.metric("F1-Score", f"{dt_result['metrics']['f1']*100:.2f}%")
                
                if 'cv_scores' in dt_result:
                    cv_mean = dt_result['cv_scores'].mean()
                    cv_std = dt_result['cv_scores'].std()
                    st.write(f"**Cross-Validation Accuracy:** {cv_mean*100:.2f}% (±{cv_std*100:.2f}%)")
                
                st.markdown("---")
                
                # Decision tree visualization
                st.subheader("How Decision Trees Make Predictions")
                
                st.write("""
                **Understanding Decision Trees:**  
                A Decision Tree asks a series of YES/NO questions about customer features to predict churn.
                Think of it like a flowchart: each box asks a question, and based on the answer, 
                you follow a path until you reach a prediction.
                """)
                
                # Show decision path for sample predictions
                from sklearn.tree import plot_tree
                import matplotlib.pyplot as plt
                
                st.subheader("Decision Tree Structure (Simplified View)")
                st.caption("**Reading the Tree:** Start at the top → Follow the branches based on conditions → Reach a prediction (Orange=Churn, Blue=No Churn)")
                
                dt_model = analyzer.models['DecisionTree']
                fig, ax = plt.subplots(figsize=(20, 10))
                plot_tree(dt_model, max_depth=3, feature_names=analyzer.X_train_scaled.columns,
                         class_names=['No Churn', 'Churn'], filled=True, ax=ax, fontsize=10)
                plt.tight_layout()
                st.pyplot(fig)
                
                st.write("""
                **How to Read This:**
                - **Each Box** represents a decision point
                - **Top Line**: The condition/question (e.g., "tenure <= 10.5?")
                - **Gini**: Measure of impurity (lower = more confident)
                - **Samples**: Number of customers in that node
                - **Value**: [No Churn count, Churn count]
                - **Class**: Final prediction (No Churn or Churn)
                - **Colors**: Blue = More "No Churn", Orange = More "Churn"
                """)
                
                st.markdown("---")
                
                # Feature importance table (keep this)
                st.subheader("Most Important Features for Prediction")
                st.write("These features have the biggest impact on determining whether a customer will churn:")
                feature_imp = dt_result['feature_importance'].head(15)
                st.dataframe(feature_imp, use_container_width=True, hide_index=True)
            else:
                st.write("Run analysis to see Decision Tree results.")
        
        # TAB 3: Association Rules
        with tab3:
            st.header("Association Rule Mining - Patterns That Lead to Churn")
            
            st.write("""
            **What This Shows:** Discovers customer feature combinations that predict churn.  
            **Important:** These rules show "IF customer has [features] THEN they will churn"  
            Example: "IF Contract=Month-to-month AND InternetService=Fiber optic THEN Churn=Yes"
            """)
            
            if 'AssociationRules' in analyzer.results:
                rules = analyzer.results['AssociationRules']['rules']
                
                if len(rules) == 0:
                    st.warning("No association rules found. This could mean:")
                    st.write("- Minimum support/confidence thresholds are too high")
                    st.write("- Try lowering min_support in the analysis")
                    st.write("Run analysis to generate association rules.")
                else:
                    # Check if using new column name 'confidence_like' or old 'confidence'
                    conf_col = 'confidence_like' if 'confidence_like' in rules.columns else 'confidence'
                    
                    # Prepare data with better formatting
                    display_rules = rules[['antecedents', 'consequents', 'support', conf_col, 'lift']].head(20).copy()
                    
                    # Handle both old format (frozenset) and new format (string)
                    if isinstance(display_rules['antecedents'].iloc[0], str):
                        # New format: already a string
                        display_rules['Rule Description'] = display_rules['antecedents']
                    else:
                        # Old format: frozenset that needs parsing
                        display_rules['Rule Description'] = display_rules.apply(
                            lambda row: str(row['antecedents']).replace('frozenset({', '').replace('})', '').replace("'", ''),
                            axis=1
                        )
                    
                    display_rules['Confidence %'] = (display_rules[conf_col] * 100).round(1)
                    display_rules['Lift Score'] = display_rules['lift'].round(2)
                    
                    # Key Insights
                    st.subheader("Key Findings")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Patterns Found", len(rules), help="Number of feature combinations that predict churn")
                    with col2:
                        avg_confidence = rules[conf_col].mean() * 100
                        st.metric("Avg Confidence", f"{avg_confidence:.1f}%", help="Average probability of churn when pattern is present")
                    with col3:
                        max_lift = rules['lift'].max()
                        st.metric("Max Lift", f"{max_lift:.2f}x", help="Strongest churn predictor vs. baseline")
                    
                    st.markdown("---")
                    
                    # Top Rules Table (more readable)
                    st.subheader("Top 10 Feature Combinations That Predict Churn")
                    st.caption("All these patterns lead to Churn = Yes")
                    top_10 = display_rules.head(10).copy()
                    top_10['Rank'] = range(1, len(top_10) + 1)
                    top_10['IF Customer Has These Features'] = top_10.apply(
                        lambda row: row['Rule Description'], axis=1
                    )
                    top_10['THEN'] = '→ Churn = Yes'
                    
                    # Create readable table
                    readable_table = top_10[['Rank', 'IF Customer Has These Features', 'THEN', 'Confidence %', 'Lift Score']].copy()
                    st.dataframe(readable_table, use_container_width=True, hide_index=True)
                    
                    st.caption("**Reading this:** Each row shows: IF a customer has these features → THEN they will churn with X% confidence")
                
                # Visualizations
                st.markdown("---")
                st.subheader("Visual Analysis")                # Better organized visuals
                col1, col2 = st.columns(2)
                
                with col1:
                    # Confidence levels
                    top_15 = display_rules.head(15)
                    fig1 = go.Figure()
                    fig1.add_trace(go.Bar(
                        y=top_15['Rule Description'],
                        x=top_15['Confidence %'],
                        orientation='h',
                        marker=dict(
                            color=top_15['Confidence %'],
                            colorscale='Reds',
                            showscale=True,
                            colorbar=dict(title="Confidence %")
                        ),
                        text=top_15['Confidence %'].apply(lambda x: f"{x:.1f}%"),
                        textposition='auto',
                        hovertemplate='<b>Pattern:</b> %{y}<br><b>Confidence:</b> %{x:.1f}%<extra></extra>'
                    ))
                    fig1.update_layout(
                        title='Top 15 Patterns by Confidence',
                        xaxis_title='Confidence (%)',
                        yaxis_title='',
                        height=500,
                        yaxis={'categoryorder': 'total ascending'}
                    )
                    st.plotly_chart(fig1, use_container_width=True)
                
                with col2:
                    # Lift scores (strength indicator)
                    top_lift_15 = display_rules.nlargest(15, 'Lift Score')
                    fig2 = go.Figure()
                    fig2.add_trace(go.Bar(
                        y=top_lift_15['Rule Description'],
                        x=top_lift_15['Lift Score'],
                        orientation='h',
                        marker=dict(
                            color=top_lift_15['Lift Score'],
                            colorscale='Blues',
                            showscale=True,
                            colorbar=dict(title="Lift Score")
                        ),
                        text=top_lift_15['Lift Score'].apply(lambda x: f"{x:.2f}x"),
                        textposition='auto',
                        hovertemplate='<b>Pattern:</b> %{y}<br><b>Lift:</b> %{x:.2f}x<extra></extra>'
                    ))
                    fig2.update_layout(
                        title='Top 15 Patterns by Lift (Strength)',
                        xaxis_title='Lift Score (times more likely)',
                        yaxis_title='',
                        height=500,
                        yaxis={'categoryorder': 'total ascending'}
                    )
                    st.plotly_chart(fig2, use_container_width=True)
                
                # Rule Strength Matrix
                st.markdown("---")
                st.subheader("Rule Strength Matrix")
                st.write("**Interpretation:** Look for patterns in the top-right corner (high confidence + high lift)")
                
                top_20 = display_rules.head(20)
                fig3 = px.scatter(
                    top_20,
                    x='Confidence %',
                    y='Lift Score',
                    size='support',
                    color='Lift Score',
                    hover_data={'Rule Description': True, 'Confidence %': ':.1f', 'Lift Score': ':.2f'},
                    color_continuous_scale='RdYlGn',
                    title='Rule Strength: Confidence vs Lift (bubble size = frequency)',
                    labels={'Confidence %': 'Confidence (%)', 'Lift Score': 'Lift Score'}
                )
                fig3.update_layout(height=500)
                fig3.add_shape(
                    type="line", line=dict(dash="dash", color="gray"),
                    x0=top_20['Confidence %'].median(), x1=top_20['Confidence %'].median(),
                    y0=0, y1=top_20['Lift Score'].max()
                )
                fig3.add_shape(
                    type="line", line=dict(dash="dash", color="gray"),
                    x0=0, x1=100,
                    y0=top_20['Lift Score'].median(), y1=top_20['Lift Score'].median()
                )
                st.plotly_chart(fig3, use_container_width=True)
                
                # Explanation
                st.write("""
                **How to Read These Charts:**
                - **Confidence**: The probability that if a customer has these features, they will churn
                - **Lift**: How much more likely to churn compared to the average customer (>1 means higher risk)
                - **Support**: How frequently this pattern appears in the data (bubble size)
                """)
                
            else:
                st.write("Run analysis to see Association Rules.")
        
        # TAB 4: Clustering
        with tab4:
            st.header("Customer Segmentation - Risk Groups")
            
            st.write("""
            **What This Shows:** Groups customers into 3 risk categories (Low, Medium, High) based on their behavior patterns.  
            This helps identify which customer segments need attention to prevent churn.
            """)
            
            if 'Clustering' in analyzer.results:
                clustering = analyzer.results['Clustering']
                
                # K-Means
                if 'KMeans' in clustering:
                    kmeans_result = clustering['KMeans']
                    churn_rates = kmeans_result['churn_rates']
                    
                    # Prepare cluster data
                    df_clustered = analyzer.X_train_scaled.copy()
                    df_clustered['Cluster'] = kmeans_result['clusters']
                    df_clustered['Churn'] = analyzer.y_train.values
                    
                    # Map clusters to risk categories based on churn rate
                    cluster_churn_rates = []
                    for cluster_id in sorted(df_clustered['Cluster'].unique()):
                        cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
                        churn_rate = cluster_data['Churn'].mean() * 100
                        cluster_churn_rates.append((cluster_id, churn_rate))
                    
                    # Sort by churn rate and assign risk levels
                    cluster_churn_rates.sort(key=lambda x: x[1])
                    
                    # Create mapping: lowest churn = Low Risk, highest = High Risk
                    risk_mapping = {}
                    risk_labels = ['Low Risk', 'Medium Risk', 'High Risk']
                    risk_colors = ['#28a745', '#ffc107', '#dc3545']
                    
                    for idx, (cluster_id, _) in enumerate(cluster_churn_rates):
                        if len(cluster_churn_rates) == 3:
                            risk_mapping[cluster_id] = (risk_labels[idx], risk_colors[idx])
                        elif len(cluster_churn_rates) > 3:
                            # If more than 3 clusters, group them
                            if idx < len(cluster_churn_rates) // 3:
                                risk_mapping[cluster_id] = (risk_labels[0], risk_colors[0])
                            elif idx < 2 * len(cluster_churn_rates) // 3:
                                risk_mapping[cluster_id] = (risk_labels[1], risk_colors[1])
                            else:
                                risk_mapping[cluster_id] = (risk_labels[2], risk_colors[2])
                        else:
                            risk_mapping[cluster_id] = (risk_labels[min(idx, 2)], risk_colors[min(idx, 2)])
                    
                    # Build cluster information with risk categories
                    cluster_info = []
                    for cluster_id in sorted(df_clustered['Cluster'].unique()):
                        cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
                        churn_rate = cluster_data['Churn'].mean() * 100
                        risk_label, _ = risk_mapping[cluster_id]
                        
                        cluster_info.append({
                            'Risk Category': risk_label,
                            'Customers': f"{len(cluster_data):,}",
                            'Churn Rate': f"{churn_rate:.1f}%",
                            'Avg Tenure (months)': f"{cluster_data['tenure'].mean():.1f}" if 'tenure' in cluster_data.columns else "N/A",
                            'Avg Monthly Charges': f"${cluster_data['MonthlyCharges'].mean():.2f}" if 'MonthlyCharges' in cluster_data.columns else "N/A",
                            'Total Charges': f"${cluster_data['TotalCharges'].mean():.2f}" if 'TotalCharges' in cluster_data.columns else "N/A"
                        })
                    
                    # Summary Metrics
                    st.subheader("Customer Segmentation Overview")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        low_risk = [info for info in cluster_info if 'Low' in info['Risk Category']]
                        if low_risk:
                            low_count = int(low_risk[0]['Customers'].replace(',', ''))
                            st.metric("Low Risk Customers", low_count, 
                                     delta=f"{low_risk[0]['Churn Rate']} churn rate", delta_color="inverse")
                    
                    with col2:
                        med_risk = [info for info in cluster_info if 'Medium' in info['Risk Category']]
                        if med_risk:
                            med_count = int(med_risk[0]['Customers'].replace(',', ''))
                            st.metric("Medium Risk Customers", med_count,
                                     delta=f"{med_risk[0]['Churn Rate']} churn rate", delta_color="inverse")
                    
                    with col3:
                        high_risk = [info for info in cluster_info if 'High' in info['Risk Category']]
                        if high_risk:
                            high_count = int(high_risk[0]['Customers'].replace(',', ''))
                            st.metric("High Risk Customers", high_count,
                                     delta=f"{high_risk[0]['Churn Rate']} churn rate", delta_color="inverse")
                    
                    st.markdown("---")
                    
                    # Detailed Table
                    st.subheader("Risk Group Characteristics")
                    st.dataframe(pd.DataFrame(cluster_info), use_container_width=True, hide_index=True)
                    
                    st.caption("**Key Insight:** Focus retention efforts on High Risk customers, while maintaining satisfaction for Low Risk segments.")
                    
                    # Single comprehensive visualization
                    st.markdown("---")
                    st.subheader("Customer Segmentation Visualization")
                    
                    # Create organized cluster data for visualization
                    scatter_data = []
                    for cluster_id in sorted(df_clustered['Cluster'].unique()):
                        cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
                        risk_label, risk_color = risk_mapping[cluster_id]
                        
                        if 'tenure' in cluster_data.columns and 'MonthlyCharges' in cluster_data.columns:
                            scatter_data.append({
                                'Tenure': cluster_data['tenure'].values,
                                'MonthlyCharges': cluster_data['MonthlyCharges'].values,
                                'Risk': risk_label,  # Use the full label directly
                                'Color': risk_color,
                                'Churn': cluster_data['Churn'].values
                            })
                    
                    # Create single comprehensive scatter plot
                    fig = go.Figure()
                    for data in scatter_data:
                        fig.add_trace(go.Scatter(
                            x=data['Tenure'],
                            y=data['MonthlyCharges'],
                            mode='markers',
                            name=data['Risk'],
                            marker=dict(
                                color=data['Color'],
                                size=8,
                                opacity=0.7,
                                line=dict(width=1, color='white')
                            ),
                            text=[f"Churn: {'Yes' if c else 'No'}" for c in data['Churn']],
                            hovertemplate='<b>%{fullData.name}</b><br><b>%{text}</b><br>Tenure: %{x} months<br>Monthly Charges: $%{y:.2f}<extra></extra>'
                        ))
                    
                    fig.update_layout(
                        title='Customer Risk Groups: Tenure vs Monthly Charges',
                        xaxis_title='Customer Tenure (months)',
                        yaxis_title='Monthly Charges ($)',
                        height=600,
                        legend=dict(
                            title='Risk Category',
                            orientation='h',
                            yanchor='bottom',
                            y=1.02,
                            xanchor='right',
                            x=1
                        ),
                        hovermode='closest',
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)'
                    )
                    
                    # Add grid
                    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
                    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Clear interpretation guide
                    st.write("""
                    **How to Read This Chart:**
                    - Each **dot** represents a customer
                    - **X-axis**: How long they've been a customer (left = new, right = loyal)
                    - **Y-axis**: How much they pay monthly (bottom = low, top = high)
                    - **Colors**: Green = Low Risk | Yellow = Medium Risk | Red = High Risk
                    
                    **Key Patterns:**
                    - **High Risk (Red)**: Often new customers with high monthly charges - need immediate retention efforts
                    - **Medium Risk (Yellow)**: Mixed tenure and charges - candidates for proactive engagement
                    - **Low Risk (Green)**: Often longer tenure with stable charges - maintain satisfaction
                    """)
                    
            else:
                st.write("Run analysis to see Clustering results.")
        
        # TAB 5: SHAP Explainability
        with tab5:
            st.header("SHAP Model Explainability")
            
            # Model selection
            model_options = {}
            if 'All Features' in analyzer.models and 'Random Forest' in analyzer.models['All Features']:
                model_options['Random Forest (All Features)'] = ('All Features', 'Random Forest')
            if 'Best Features' in analyzer.models and 'Random Forest' in analyzer.models['Best Features']:
                model_options['Random Forest (Best Features)'] = ('Best Features', 'Random Forest')
            
            if model_options:
                selected_model_name = st.selectbox("Select Model for SHAP Analysis", list(model_options.keys()))
                model_key = model_options[selected_model_name]
                
                try:
                    import shap
                    shap.initjs()
                    
                    # Get model and data
                    feature_set, model_name = model_key
                    model = analyzer.models[feature_set][model_name]
                    if feature_set == 'Best Features':
                        X_sample = analyzer.X_test_scaled[analyzer.best_features].iloc[:100]
                        feature_names = list(analyzer.best_features)
                    else:
                        X_sample = analyzer.X_test_scaled.iloc[:100]
                        feature_names = list(analyzer.X_test_scaled.columns)
                    
                    with st.spinner("Computing SHAP values (this may take a moment)..."):
                        explainer = shap.TreeExplainer(model)
                        shap_values = explainer.shap_values(X_sample.values)
                        
                        if isinstance(shap_values, list):
                            shap_values = shap_values[1]
                        
                        shap_values = np.array(shap_values)
                        if len(shap_values.shape) == 1:
                            shap_values = shap_values.reshape(1, -1)
                    
                    st.subheader("Feature Importance (SHAP)")
                    st.write("SHAP values show how much each feature contributes to the model's predictions.")
                    
                    # Calculate mean absolute SHAP values
                    mean_shap = np.abs(shap_values).mean(axis=0)
                    mean_shap = np.array(mean_shap).flatten()
                    
                    # Get actual feature names from the data sample
                    actual_feature_names = list(X_sample.columns)
                    n_shap_features = len(mean_shap)
                    
                    # Use only the features that match
                    min_features = min(len(actual_feature_names), n_shap_features)
                    feature_names_aligned = actual_feature_names[:min_features]
                    mean_shap_aligned = mean_shap[:min_features]
                    
                    importance_df = pd.DataFrame({
                        'Feature': feature_names_aligned,
                        'Mean |SHAP Value|': mean_shap_aligned
                    }).sort_values('Mean |SHAP Value|', ascending=True)
                    
                    # Single SHAP feature importance graph
                    fig_shap = px.bar(
                        importance_df.tail(20),
                        x='Mean |SHAP Value|',
                        y='Feature',
                        orientation='h',
                        color='Mean |SHAP Value|',
                        color_continuous_scale='Reds',
                        title='Top 20 Features by SHAP Importance',
                        labels={'Mean |SHAP Value|': 'Mean |SHAP Value|', 'Feature': ''}
                    )
                    fig_shap.update_layout(height=600, yaxis={'categoryorder': 'total ascending'})
                    st.plotly_chart(fig_shap, use_container_width=True)
                    
                    # Individual customer explanation
                    st.markdown("---")
                    st.subheader("Individual Customer Explanation")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        idx = st.number_input('Select customer index', min_value=0, max_value=min(99, len(X_sample)-1), value=0)
                    with col2:
                        if st.button('Show SHAP Explanation', type="primary"):
                            st.session_state.show_shap = True
                    
                    if st.session_state.get('show_shap', False):
                        if idx < shap_values.shape[0]:
                            customer_shap = shap_values[idx, :]
                            
                            if customer_shap.ndim > 1:
                                customer_shap = customer_shap.flatten()
                            
                            # Handle base value correctly for binary classification
                            if isinstance(explainer.expected_value, (list, np.ndarray)):
                                if len(explainer.expected_value) > 1:
                                    base_value = float(explainer.expected_value[1])  # Class 1 (churn)
                                else:
                                    base_value = float(explainer.expected_value[0])
                            else:
                                base_value = float(explainer.expected_value)
                            
                            # Get actual customer data (original, not scaled)
                            customer_actual = analyzer.X_test.iloc[idx]
                            
                            # Use aligned feature names
                            n_feat = min(len(actual_feature_names), len(customer_shap))
                            contrib_df = pd.DataFrame({
                                'Feature': actual_feature_names[:n_feat],
                                'SHAP Value': customer_shap[:n_feat],
                                'Actual Value': [customer_actual[feat] if feat in customer_actual.index else 'N/A' 
                                               for feat in actual_feature_names[:n_feat]]
                            }).sort_values('SHAP Value', key=abs, ascending=False).head(10)
                            
                            st.write(f"**Customer {idx} - Churn Prediction Explanation**")
                            
                            # Show actual customer profile first
                            st.write("**Customer Profile:**")
                            profile_cols = st.columns(3)
                            with profile_cols[0]:
                                if 'tenure' in customer_actual.index:
                                    st.metric("Tenure", f"{customer_actual['tenure']} months")
                            with profile_cols[1]:
                                if 'MonthlyCharges' in customer_actual.index:
                                    st.metric("Monthly Charges", f"${customer_actual['MonthlyCharges']:.2f}")
                            with profile_cols[2]:
                                if 'Contract' in customer_actual.index:
                                    st.metric("Contract Type", customer_actual['Contract'])
                            
                            st.markdown("---")
                            
                            # Feature contributions table with actual values
                            st.write("**Top 10 Features Influencing This Prediction:**")
                            
                            display_contrib = contrib_df.copy()
                            display_contrib['Impact'] = display_contrib['SHAP Value'].apply(
                                lambda x: f"{'Increases' if x > 0 else 'Decreases'} churn risk"
                            )
                            display_contrib['SHAP Impact'] = display_contrib['SHAP Value'].apply(lambda x: f"{x:.4f}")
                            
                            st.dataframe(
                                display_contrib[['Feature', 'Actual Value', 'SHAP Impact', 'Impact']], 
                                use_container_width=True, 
                                hide_index=True
                            )
                            
                            # Waterfall chart
                            st.markdown("---")
                            st.write("**Prediction Breakdown (Waterfall Chart):**")
                            
                            fig_waterfall = go.Figure(go.Waterfall(
                                orientation="v",
                                measure=["absolute"] + ["relative"] * len(contrib_df) + ["total"],
                                x=["Base"] + [f"{row['Feature']}<br>({row['Actual Value']})" 
                                              for _, row in contrib_df.iterrows()] + ["Final"],
                                textposition="outside",
                                text=[f"{base_value:.3f}"] +
                                     [f"{val:+.3f}" for val in contrib_df['SHAP Value']] +
                                     [f"{base_value + contrib_df['SHAP Value'].sum():.3f}"],
                                y=[base_value] + contrib_df['SHAP Value'].tolist() + 
                                  [base_value + contrib_df['SHAP Value'].sum()],
                                connector={"line": {"color": "rgb(63, 63, 63)"}},
                            ))
                            fig_waterfall.update_layout(
                                title=f"How Features Affect Churn Prediction for Customer {idx}",
                                showlegend=False,
                                height=500,
                                xaxis_title="Features (with actual values)",
                                yaxis_title="Prediction Score"
                            )
                            st.plotly_chart(fig_waterfall, use_container_width=True)
                            
                            st.caption("**How to read:** Start from Base value → Each feature adds or subtracts from the score → Final prediction")
                            
                            # Prediction metrics
                            st.markdown("---")
                            proba = model.predict_proba(X_sample.iloc[idx:idx+1].values)[0, 1]
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Churn Probability", f"{proba * 100:.2f}%")
                            with col2:
                                risk = "High" if proba > 0.7 else "Medium" if proba > 0.4 else "Low"
                                st.metric("Risk Level", risk)
                            with col3:
                                st.metric("Base Value", f"{base_value:.3f}")
                
                except Exception as e:
                    st.error(f"SHAP error: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
                    st.write("Please ensure SHAP is installed: pip install shap")
            else:
                st.write("Please run analysis first to enable SHAP explainability.")
    
    else:
        st.write("Click 'Run Full Analysis' in the sidebar to start the comprehensive analysis.")

else:
    st.write("Please upload a CSV file or ensure the default dataset exists.")

