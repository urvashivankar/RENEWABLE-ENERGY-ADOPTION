# 🌱 Renewable Energy Adoption Predictor

A comprehensive Streamlit web application that uses a Decision Tree machine learning model to predict renewable energy adoption based on project characteristics.

## 🚀 Features

- **Automatic Model Training**: Loads CSV data and trains a Decision Tree model automatically
- **Interactive Predictions**: Make predictions using sliders for input parameters
- **Model Performance Analysis**: View accuracy, confusion matrix, and classification report
- **Feature Analysis**: Explore feature importance and data distributions
- **Data Visualization**: Interactive plots using Plotly for better insights
- **Data Explorer**: Browse and download the dataset

## 📊 Model Details

The Decision Tree model predicts renewable energy adoption (0 = Non-Adoption, 1 = Adoption) based on four key features:

1. **Carbon Emissions** (tons CO2/year)
2. **Energy Output** (MWh/year)  
3. **Renewability Index** (0-1 scale)
4. **Cost Efficiency** (ratio)

## 🛠️ Installation

1. **Clone or download** the project files to your local machine
2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Running the Application

1. **Navigate** to the project directory
2. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```
3. **Open your browser** and go to the URL shown in the terminal (usually http://localhost:8501)

## 📁 File Structure

```
RENEWABLE ENERGY ADOPTION/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                      # This file
├── destioin_tree.ipynb           # Original Jupyter notebook
├── random_forest_tree.ipynb      # Random Forest notebook
└── Renewable_Energy_Adoption.csv # Dataset
```

## 🎯 How to Use

### 1. **Model Performance**
- View the model's accuracy and performance metrics
- Analyze the confusion matrix and classification report

### 2. **Feature Analysis**
- Explore feature importance rankings
- View data distributions for each feature
- Analyze adoption patterns across different feature combinations

### 3. **Make Predictions**
- Use the interactive sliders to input project parameters
- Get instant predictions with probability scores
- Understand whether adoption is recommended

### 4. **Data Explorer**
- Browse the dataset
- View statistical summaries
- Download the data for further analysis

## 🔧 Customization

### Model Parameters
You can modify the Decision Tree parameters in the `train_model()` function:
```python
model = DecisionTreeClassifier(
    max_depth=3,           # Maximum tree depth
    random_state=42,       # Random seed for reproducibility
    # Add other parameters as needed
)
```

### Features
To add or remove features, update the feature selection in the `train_model()` function:
```python
X = data[['feature1', 'feature2', 'feature3', 'feature4']]
```

## 📈 Model Performance

Based on the current dataset:
- **Accuracy**: ~85%
- **Features**: 4 numerical features
- **Dataset Size**: 100+ records
- **Target**: Binary classification (Adoption/Non-Adoption)

## 🎨 UI Features

- **Responsive Design**: Works on desktop and mobile devices
- **Interactive Charts**: Plotly-based visualizations with zoom and hover capabilities
- **Modern Styling**: Clean, professional interface with custom CSS
- **Real-time Updates**: Instant predictions and model training

## 🔍 Troubleshooting

### Common Issues:

1. **CSV File Not Found**
   - Ensure `Renewable_Energy_Adoption.csv` is in the same directory as `app.py`

2. **Package Installation Errors**
   - Try updating pip: `pip install --upgrade pip`
   - Install packages individually if needed

3. **Streamlit Not Found**
   - Install Streamlit: `pip install streamlit`

4. **Memory Issues with Large Datasets**
   - Consider reducing the dataset size or optimizing the code

## 📚 Dependencies

- **Streamlit**: Web application framework
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning algorithms
- **Plotly**: Interactive plotting library
- **Matplotlib & Seaborn**: Additional plotting capabilities

## 🤝 Contributing

Feel free to contribute by:
- Improving the UI/UX
- Adding new visualization features
- Optimizing the model performance
- Adding new machine learning algorithms

## 📄 License

This project is open source and available under the MIT License.

## 🌟 Future Enhancements

- [ ] Add more machine learning models (Random Forest, SVM, etc.)
- [ ] Implement model comparison tools
- [ ] Add data preprocessing options
- [ ] Include model export functionality
- [ ] Add user authentication
- [ ] Implement model retraining capabilities

---

**Built with ❤️ using Streamlit and Machine Learning**
