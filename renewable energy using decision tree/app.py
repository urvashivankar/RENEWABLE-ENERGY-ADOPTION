import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import io
import base64

# Page configuration
st.set_page_config(
    page_title="Renewable Energy Adoption Predictor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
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
</style>
""", unsafe_allow_html=True)

def load_data():
    """Load and prepare the dataset"""
    try:
        data = pd.read_csv('Renewable_Energy_Adoption.csv')
        return data
    except FileNotFoundError:
        st.error("❌ CSV file not found! Please ensure 'Renewable_Energy_Adoption.csv' is in the same directory.")
        return None

def train_model(data):
    """Train the Decision Tree model"""
    # Prepare features and target
    X = data[['carbon_emissions', 'energy_output', 'renewability_index', 'cost_efficiency']]
    y = data['adoption']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train the model
    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    return model, X_train, X_test, y_train, y_test, y_pred, X.columns

def plot_confusion_matrix(y_test, y_pred):
    """Create confusion matrix plot using plotly"""
    cm = confusion_matrix(y_test, y_pred)
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Non-Adoption', 'Adoption'],
        y=['Non-Adoption', 'Adoption'],
        colorscale='Blues',
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 16},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        width=500,
        height=400
    )
    
    return fig

def plot_feature_importance(model, feature_names):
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
        title="Feature Importance",
        color='Importance',
        color_continuous_scale='viridis'
    )
    
    fig.update_layout(
        width=600,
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

def plot_adoption_by_features(data):
    """Plot adoption patterns by different features"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Adoption by Carbon Emissions', 'Adoption by Energy Output', 
                       'Adoption by Renewability Index', 'Adoption by Cost Efficiency'),
        specs=[[{"type": "scatter"}, {"type": "scatter"}],
               [{"type": "scatter"}, {"type": "scatter"}]]
    )
    
    # Carbon Emissions vs Adoption
    fig.add_trace(
        go.Scatter(
            x=data[data['adoption']==0]['carbon_emissions'],
            y=data[data['adoption']==0]['energy_output'],
            mode='markers',
            name='Non-Adoption',
            marker=dict(color='red', size=8, opacity=0.7)
        ), row=1, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=data[data['adoption']==1]['carbon_emissions'],
            y=data[data['adoption']==1]['energy_output'],
            mode='markers',
            name='Adoption',
            marker=dict(color='green', size=8, opacity=0.7)
        ), row=1, col=1
    )
    
    # Energy Output vs Renewability Index
    fig.add_trace(
        go.Scatter(
            x=data[data['adoption']==0]['energy_output'],
            y=data[data['adoption']==0]['renewability_index'],
            mode='markers',
            name='Non-Adoption',
            marker=dict(color='red', size=8, opacity=0.7),
            showlegend=False
        ), row=1, col=2
    )
    fig.add_trace(
        go.Scatter(
            x=data[data['adoption']==1]['energy_output'],
            y=data[data['adoption']==1]['renewability_index'],
            mode='markers',
            name='Adoption',
            marker=dict(color='green', size=8, opacity=0.7),
            showlegend=False
        ), row=1, col=2
    )
    
    # Renewability Index vs Cost Efficiency
    fig.add_trace(
        go.Scatter(
            x=data[data['adoption']==0]['renewability_index'],
            y=data[data['adoption']==0]['cost_efficiency'],
            mode='markers',
            name='Non-Adoption',
            marker=dict(color='red', size=8, opacity=0.7),
            showlegend=False
        ), row=2, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=data[data['adoption']==1]['renewability_index'],
            y=data[data['adoption']==1]['cost_efficiency'],
            mode='markers',
            name='Adoption',
            marker=dict(color='green', size=8, opacity=0.7),
            showlegend=False
        ), row=2, col=1
    )
    
    # Cost Efficiency vs Carbon Emissions
    fig.add_trace(
        go.Scatter(
            x=data[data['adoption']==0]['cost_efficiency'],
            y=data[data['adoption']==0]['carbon_emissions'],
            mode='markers',
            name='Non-Adoption',
            marker=dict(color='red', size=8, opacity=0.7),
            showlegend=False
        ), row=2, col=2
    )
    fig.add_trace(
        go.Scatter(
            x=data[data['adoption']==1]['cost_efficiency'],
            y=data[data['adoption']==1]['carbon_emissions'],
            mode='markers',
            name='Adoption',
            marker=dict(color='green', size=8, opacity=0.7),
            showlegend=False
        ), row=2, col=2
    )
    
    fig.update_layout(
        title="Adoption Patterns by Features",
        width=800,
        height=600
    )
    
    return fig

def main():
    # Header
    st.markdown('<h1 class="main-header">🌱 Renewable Energy Adoption Predictor</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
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
    
    # Train model
    with st.spinner("Training Decision Tree model..."):
        model, X_train, X_test, y_train, y_test, y_pred, feature_names = train_model(data)
    
    # Model Performance Section
    st.header("📊 Model Performance")
    
    col1, col2 = st.columns(2)
    
    with col1:
        accuracy = accuracy_score(y_test, y_pred)
        st.markdown(f"""
        <div class="metric-card">
            <h3>Model Accuracy</h3>
            <h2 style="color: #28a745;">{accuracy:.2%}</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Classification Report
        st.subheader("Classification Report")
        report = classification_report(y_test, y_pred, target_names=['Non-Adoption', 'Adoption'], output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df, use_container_width=True)
    
    with col2:
        # Confusion Matrix
        st.subheader("Confusion Matrix")
        cm_fig = plot_confusion_matrix(y_test, y_pred)
        st.plotly_chart(cm_fig, use_container_width=True)
    
    st.markdown("---")
    
    # Feature Analysis Section
    st.header("🔍 Feature Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Feature Importance
        st.subheader("Feature Importance")
        importance_fig = plot_feature_importance(model, feature_names)
        st.plotly_chart(importance_fig, use_container_width=True)
    
    with col2:
        # Data Distribution
        st.subheader("Feature Distributions")
        dist_fig = plot_data_distribution(data)
        st.plotly_chart(dist_fig, use_container_width=True)
    
    # Adoption Patterns
    st.subheader("Adoption Patterns by Features")
    pattern_fig = plot_adoption_by_features(data)
    st.plotly_chart(pattern_fig, use_container_width=True)
    
    st.markdown("---")
    
    # Prediction Section
    st.header("🎯 Make Predictions")
    
    st.markdown("""
    Enter the values for the renewable energy project to predict adoption likelihood:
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
    
    # Make prediction
    if st.button("🚀 Predict Adoption", type="primary"):
        # Prepare input
        input_data = np.array([[carbon_emissions, energy_output, renewability_index, cost_efficiency]])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        
        # Display result
        if prediction == 1:
            st.markdown(f"""
            <div class="prediction-box">
                <h2>✅ Adoption Recommended!</h2>
                <p>This renewable energy project has a <strong>{prediction_proba[1]:.1%}</strong> chance of successful adoption.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="prediction-box">
                <h2>❌ Adoption Not Recommended</h2>
                <p>This renewable energy project has a <strong>{prediction_proba[0]:.1%}</strong> chance of non-adoption.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Show probabilities
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Non-Adoption Probability", f"{prediction_proba[0]:.1%}")
        with col2:
            st.metric("Adoption Probability", f"{prediction_proba[1]:.1%}")
    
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
        🌱 Built with Streamlit | Renewable Energy Adoption Decision Tree Model
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
