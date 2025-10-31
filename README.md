# 🌲 Random Forest - Renewable Energy Adoption Predictor

A sophisticated Streamlit web application that uses **Random Forest** machine learning to predict renewable energy adoption, with built-in model comparison against Decision Trees.

## 🚀 **Enhanced Features**

- **🌲 Random Forest Model**: Advanced ensemble learning with customizable parameters
- **🔄 Model Comparison**: Side-by-side comparison with Decision Tree performance
- **📊 ROC Curves & AUC**: Advanced performance metrics and visualization
- **⚙️ Interactive Parameters**: Adjustable hyperparameters via sidebar
- **🎯 Dual Predictions**: Get predictions from both models simultaneously
- **📈 Enhanced Analytics**: Comprehensive model performance analysis

## 📊 **Model Details**

The **Random Forest** model predicts renewable energy adoption (0 = Non-Adoption, 1 = Adoption) based on four key features:

1. **Carbon Emissions** (tons CO2/year)
2. **Energy Output** (MWh/year)  
3. **Renewability Index** (0-1 scale)
4. **Cost Efficiency** (ratio)

## 🌟 **Key Advantages of Random Forest**

- **Higher Accuracy**: Typically outperforms single Decision Trees
- **Reduced Overfitting**: Ensemble approach prevents overfitting
- **Feature Importance**: Better feature ranking and selection
- **Robust Predictions**: More stable and reliable predictions
- **Hyperparameter Tuning**: Customizable number of trees and depth

## 🛠️ **Installation**

1. **Navigate** to the Random Forest folder:
   ```bash
   cd "renewable energy using random forest"
   ```

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 **Running the Application**

1. **Run the Random Forest app**:
   ```bash
   python -m streamlit run random_forest_app.py
   ```

2. **Open your browser** and go to the URL shown (usually http://localhost:8501)

## 📁 **File Structure**

```
renewable energy using random forest/
├── random_forest_app.py          # Main Random Forest Streamlit application
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── (CSV file accessed from parent directory)
```

## 🎯 **How to Use**

### 1. **🌲 Model Parameters (Sidebar)**
- **Number of Trees**: 50-200 (default: 100)
- **Max Depth**: 3-10 (default: 5)
- **Random State**: 1-100 (default: 42)

### 2. **📊 Model Performance**
- View Random Forest vs Decision Tree accuracy
- Compare confusion matrices side by side
- Analyze ROC curves and AUC scores

### 3. **🔄 Model Comparison**
- Side-by-side performance metrics
- Visual comparison charts
- ROC curve analysis

### 4. **🔍 Feature Analysis**
- Random Forest feature importance
- Decision Tree feature importance
- Data distribution analysis

### 5. **🎯 Make Predictions**
- Use interactive sliders for input parameters
- Get predictions from both models
- See model agreement/disagreement
- Probability scores for both models

### 6. **📋 Data Explorer**
- Browse dataset
- View statistics
- Download data

## 🔧 **Customization**

### Random Forest Parameters
Adjust in the sidebar:
```python
RandomForestClassifier(
    n_estimators=100,    # Number of trees
    max_depth=5,         # Maximum tree depth
    random_state=42,     # Random seed
    n_jobs=-1           # Use all CPU cores
)
```

### Model Comparison
The app automatically trains both:
- **Random Forest**: Your main model
- **Decision Tree**: For comparison and validation

## 📈 **Expected Performance**

Based on typical Random Forest performance:
- **Accuracy**: 88-92% (higher than Decision Tree)
- **AUC**: 0.90-0.95 (excellent discrimination)
- **Features**: 4 numerical features
- **Dataset Size**: 100+ records

## 🎨 **UI Features**

- **🌲 Forest Theme**: Green color scheme for Random Forest
- **Responsive Design**: Works on all devices
- **Interactive Charts**: Plotly-based visualizations
- **Real-time Updates**: Instant predictions and comparisons
- **Professional Styling**: Clean, modern interface

## 🔍 **Troubleshooting**

### Common Issues:

1. **CSV File Not Found**
   - Ensure `Renewable_Energy_Adoption.csv` is in the parent directory

2. **Package Installation Errors**
   - Update pip: `pip install --upgrade pip`
   - Install packages individually if needed

3. **Memory Issues**
   - Reduce `n_estimators` in sidebar
   - Lower `max_depth` parameter

4. **Slow Performance**
   - Reduce number of trees
   - Use smaller max_depth

## 📚 **Dependencies**

- **Streamlit**: Web application framework
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning algorithms (Random Forest, Decision Tree)
- **Plotly**: Interactive plotting library
- **Matplotlib & Seaborn**: Additional plotting capabilities

## 🌟 **Advanced Features**

### ROC Curves & AUC
- **ROC Analysis**: True vs False Positive Rate curves
- **AUC Scores**: Area Under Curve for model comparison
- **Performance Metrics**: Comprehensive evaluation

### Model Agreement
- **Prediction Consistency**: Check if both models agree
- **Reliability Indicator**: Random Forest confidence levels
- **Validation**: Cross-model verification

### Hyperparameter Tuning
- **Interactive Sliders**: Real-time parameter adjustment
- **Performance Monitoring**: See how changes affect accuracy
- **Optimization**: Find best parameters for your data

## 🤝 **Contributing**

Feel free to contribute by:
- Adding more ensemble methods (XGBoost, LightGBM)
- Implementing cross-validation
- Adding model export functionality
- Enhancing visualization features

## 📄 **License**

This project is open source and available under the MIT License.

## 🌟 **Future Enhancements**

- [ ] Add XGBoost and LightGBM models
- [ ] Implement cross-validation and hyperparameter optimization
- [ ] Add model persistence and loading
- [ ] Include feature engineering options
- [ ] Add model explanation tools (SHAP values)

---

**🌲 Built with ❤️ using Streamlit and Random Forest Machine Learning**

