import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import io
import base64

# Page configuration
st.set_page_config(
    page_title="Random Forest - Renewable Energy Adoption Predictor",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2E8B57;
    }
    .prediction-box {
        background-color: #e8f5e8;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 2px solid #28a745;
        text-align: center;
    }
    .feature-importance {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
    }
    .model-comparison {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2196f3;
    }
</style>
""", unsafe_allow_html=True)

def load_data():
    """Load and prepare the dataset"""
    try:
        # Try to load from the parent directory
        data = pd.read_csv('../Renewable_Energy_Adoption.csv')
        return data
    except FileNotFoundError:
        try:
            # Try current directory
            data = pd.read_csv('Renewable_Energy_Adoption.csv')
            return data
        except FileNotFoundError:
            st.error("❌ CSV file not found! Please ensure 'Renewable_Energy_Adoption.csv' is accessible.")
            return None

def train_random_forest(data, n_estimators=100, max_depth=None, random_state=42):
    """Train the Random Forest model with hyperparameter tuning"""
    # Prepare features and target
    X = data[['carbon_emissions', 'energy_output', 'renewability_index', 'cost_efficiency']]
    y = data['adoption']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    
    # Create and train Random Forest model
    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    )
    
    # Train the model
    rf_model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = rf_model.predict(X_test)
    y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    
    return rf_model, X_train, X_test, y_train, y_test, y_pred, y_pred_proba, X.columns

def train_decision_tree(data, max_depth=3, random_state=42):
    """Train Decision Tree for comparison"""
    X = data[['carbon_emissions', 'energy_output', 'renewability_index', 'cost_efficiency']]
    y = data['adoption']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    
    dt_model = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    dt_model.fit(X_train, y_train)
    
    y_pred = dt_model.predict(X_test)
    y_pred_proba = dt_model.predict_proba(X_test)[:, 1]
    
    return dt_model, y_pred, y_pred_proba

def plot_confusion_matrix(y_test, y_pred, title="Confusion Matrix"):
    """Create confusion matrix plot using plotly"""
    cm = confusion_matrix(y_test, y_pred)
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Non-Adoption', 'Adoption'],
        y=['Non-Adoption', 'Adoption'],
        colorscale='Greens',
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 16},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Predicted",
        yaxis_title="Actual",
        width=500,
        height=400
    )
    
    return fig

def plot_feature_importance(model, feature_names, title="Feature Importance"):
    """Plot feature importance"""
    importance = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values('Importance', ascending=True)
    
    fig = px.bar(
        feature_importance_df,
        x='Importance',
        y='Feature',
        orientation='h',
        title=title,
        color='Importance',
        color_continuous_scale='viridis'
    )
    
    fig.update_layout(
        width=600,
        height=400,
        showlegend=False
    )
    
    return fig

def plot_roc_curve(y_test, y_pred_proba, title="ROC Curve"):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        name=f'ROC Curve (AUC = {roc_auc:.3f})',
        line=dict(color='#2E8B57', width=3)
    ))
    
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='red', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        width=500,
        height=400,
        showlegend=True
    )
    
    return fig, roc_auc

def plot_model_comparison(rf_accuracy, dt_accuracy, rf_auc, dt_auc):
    """Plot model comparison"""
    models = ['Random Forest', 'Decision Tree']
    accuracies = [rf_accuracy, dt_accuracy]
    aucs = [rf_auc, dt_auc]
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Accuracy Comparison', 'AUC Comparison'),
        specs=[[{"type": "bar"}, {"type": "bar"}]]
    )
    
    fig.add_trace(
        go.Bar(x=models, y=accuracies, name='Accuracy', marker_color=['#2E8B57', '#1f77b4']),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(x=models, y=aucs, name='AUC', marker_color=['#2E8B57', '#1f77b4']),
        row=1, col=2
    )
    
    fig.update_layout(
        title="Model Performance Comparison",
        width=800,
        height=400,
        showlegend=False
    )
    
    return fig

def plot_data_distribution(data):
    """Plot distribution of features"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Carbon Emissions', 'Energy Output', 'Renewability Index', 'Cost Efficiency'),
        specs=[[{"type": "histogram"}, {"type": "histogram"}],
               [{"type": "histogram"}, {"type": "histogram"}]]
    )
    
    fig.add_trace(go.Histogram(x=data['carbon_emissions'], name='Carbon Emissions'), row=1, col=1)
    fig.add_trace(go.Histogram(x=data['energy_output'], name='Energy Output'), row=1, col=2)
    fig.add_trace(go.Histogram(x=data['renewability_index'], name='Renewability Index'), row=2, col=1)
    fig.add_trace(go.Histogram(x=data['cost_efficiency'], name='Cost Efficiency'), row=2, col=2)
    
    fig.update_layout(
        title="Feature Distributions",
        width=800,
        height=600,
        showlegend=False
    )
    
    return fig

def main():
    # Header
    st.markdown('<h1 class="main-header">🌲 Random Forest - Renewable Energy Adoption Predictor</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar for model parameters
    st.sidebar.header("🌲 Model Parameters")
    n_estimators = st.sidebar.slider("Number of Trees", 50, 200, 100, 10)
    max_depth = st.sidebar.slider("Max Depth", 3, 10, 5, 1)
    random_state = st.sidebar.number_input("Random State", value=42, min_value=1, max_value=100)
    
    # Load data
    with st.spinner("Loading data..."):
        data = load_data()
    
    if data is None:
        return
    
    # Display dataset info
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", len(data))
    with col2:
        st.metric("Features", len(data.columns) - 1)
    with col3:
        adoption_rate = (data['adoption'].sum() / len(data)) * 100
        st.metric("Adoption Rate", f"{adoption_rate:.1f}%")
    with col4:
        st.metric("Non-Adoption Rate", f"{100 - adoption_rate:.1f}%")
    
    st.markdown("---")
    
    # Train models
    with st.spinner("Training Random Forest model..."):
        rf_model, X_train, X_test, y_train, y_test, y_pred, y_pred_proba, feature_names = train_random_forest(
            data, n_estimators, max_depth, random_state
        )
    
    with st.spinner("Training Decision Tree for comparison..."):
        dt_model, dt_y_pred, dt_y_pred_proba = train_decision_tree(data, max_depth, random_state)
    
    # Model Performance Section
    st.header("📊 Model Performance")
    
    # Calculate metrics
    rf_accuracy = accuracy_score(y_test, y_pred)
    dt_accuracy = accuracy_score(y_test, dt_y_pred)
    
    # ROC curves
    rf_fig, rf_auc = plot_roc_curve(y_test, y_pred_proba, "Random Forest ROC Curve")
    dt_fig, dt_auc = plot_roc_curve(y_test, dt_y_pred_proba, "Decision Tree ROC Curve")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Random Forest Metrics
        st.markdown(f"""
        <div class="metric-card">
            <h3>🌲 Random Forest Performance</h3>
            <h2 style="color: #2E8B57;">Accuracy: {rf_accuracy:.2%}</h2>
            <p><strong>AUC:</strong> {rf_auc:.3f}</p>
            <p><strong>Trees:</strong> {n_estimators}</p>
            <p><strong>Max Depth:</strong> {max_depth}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Random Forest Confusion Matrix
        st.subheader("Random Forest Confusion Matrix")
        cm_fig = plot_confusion_matrix(y_test, y_pred, "Random Forest Confusion Matrix")
        st.plotly_chart(cm_fig, use_container_width=True)
    
    with col2:
        # Decision Tree Metrics
        st.markdown(f"""
        <div class="metric-card">
            <h3>🌳 Decision Tree Performance</h3>
            <h2 style="color: #1f77b4;">Accuracy: {dt_accuracy:.2%}</h2>
            <p><strong>AUC:</strong> {dt_auc:.3f}</p>
            <p><strong>Max Depth:</strong> {max_depth}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Decision Tree Confusion Matrix
        st.subheader("Decision Tree Confusion Matrix")
        dt_cm_fig = plot_confusion_matrix(y_test, dt_y_pred, "Decision Tree Confusion Matrix")
        st.plotly_chart(dt_cm_fig, use_container_width=True)
    
    # Model Comparison
    st.markdown("---")
    st.header("🔄 Model Comparison")
    
    comparison_fig = plot_model_comparison(rf_accuracy, dt_accuracy, rf_auc, dt_auc)
    st.plotly_chart(comparison_fig, use_container_width=True)
    
    # ROC Curves Comparison
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(rf_fig, use_container_width=True)
    with col2:
        st.plotly_chart(dt_fig, use_container_width=True)
    
    st.markdown("---")
    
    # Feature Analysis Section
    st.header("🔍 Feature Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Random Forest Feature Importance
        st.subheader("Random Forest Feature Importance")
        importance_fig = plot_feature_importance(rf_model, feature_names, "Random Forest Feature Importance")
        st.plotly_chart(importance_fig, use_container_width=True)
    
    with col2:
        # Decision Tree Feature Importance
        st.subheader("Decision Tree Feature Importance")
        dt_importance_fig = plot_feature_importance(dt_model, feature_names, "Decision Tree Feature Importance")
        st.plotly_chart(dt_importance_fig, use_container_width=True)
    
    # Data Distribution
    st.subheader("Feature Distributions")
    dist_fig = plot_data_distribution(data)
    st.plotly_chart(dist_fig, use_container_width=True)
    
    st.markdown("---")
    
    # Prediction Section
    st.header("🎯 Make Predictions")
    
    st.markdown("""
    Enter the values for the renewable energy project to predict adoption likelihood using Random Forest:
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        carbon_emissions = st.slider(
            "Carbon Emissions (tons CO2/year)",
            min_value=float(data['carbon_emissions'].min()),
            max_value=float(data['carbon_emissions'].max()),
            value=float(data['carbon_emissions'].mean()),
            step=0.1
        )
        
        energy_output = st.slider(
            "Energy Output (MWh/year)",
            min_value=float(data['energy_output'].min()),
            max_value=float(data['energy_output'].max()),
            value=float(data['energy_output'].mean()),
            step=0.1
        )
    
    with col2:
        renewability_index = st.slider(
            "Renewability Index (0-1)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )
        
        cost_efficiency = st.slider(
            "Cost Efficiency (ratio)",
            min_value=float(data['cost_efficiency'].min()),
            max_value=float(data['cost_efficiency'].max()),
            value=float(data['cost_efficiency'].mean()),
            step=0.01
        )
    
    # Make predictions
    if st.button("🚀 Predict Adoption (Random Forest)", type="primary"):
        # Prepare input
        input_data = np.array([[carbon_emissions, energy_output, renewability_index, cost_efficiency]])
        
        # Random Forest prediction
        rf_prediction = rf_model.predict(input_data)[0]
        rf_prediction_proba = rf_model.predict_proba(input_data)[0]
        
        # Decision Tree prediction for comparison
        dt_prediction = dt_model.predict(input_data)[0]
        dt_prediction_proba = dt_model.predict_proba(input_data)[0]
        
        # Display Random Forest result
        if rf_prediction == 1:
            st.markdown(f"""
            <div class="prediction-box">
                <h2>✅ Random Forest: Adoption Recommended!</h2>
                <p>This renewable energy project has a <strong>{rf_prediction_proba[1]:.1%}</strong> chance of successful adoption.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="prediction-box">
                <h2>❌ Random Forest: Adoption Not Recommended</h2>
                <p>This renewable energy project has a <strong>{rf_prediction_proba[0]:.1%}</strong> chance of non-adoption.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Show both models' predictions
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🌲 Random Forest")
            st.metric("Non-Adoption Probability", f"{rf_prediction_proba[0]:.1%}")
            st.metric("Adoption Probability", f"{rf_prediction_proba[1]:.1%}")
        
        with col2:
            st.subheader("🌳 Decision Tree")
            st.metric("Non-Adoption Probability", f"{dt_prediction_proba[0]:.1%}")
            st.metric("Adoption Probability", f"{dt_prediction_proba[1]:.1%}")
        
        # Model agreement
        if rf_prediction == dt_prediction:
            st.success("🎯 Both models agree on the prediction!")
        else:
            st.warning("⚠️ Models disagree on the prediction. Random Forest is generally more reliable.")
    
    st.markdown("---")
    
    # Data Explorer Section
    st.header("📋 Data Explorer")
    
    # Show sample data
    st.subheader("Sample Data")
    st.dataframe(data.head(10), use_container_width=True)
    
    # Data statistics
    st.subheader("Data Statistics")
    st.dataframe(data.describe(), use_container_width=True)
    
    # Download data
    st.subheader("Download Data")
    csv = data.to_csv(index=False)
    st.download_button(
        label="📥 Download CSV",
        data=csv,
        file_name="renewable_energy_adoption_data.csv",
        mime="text/csv"
    )
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        🌲 Built with Streamlit | Random Forest Renewable Energy Adoption Model
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
