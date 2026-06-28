# 🍬 Nassau Candy Distributor — Factory Optimization System

## Project Overview
An end-to-end Decision Intelligence system that predicts shipping lead times,
clusters shipping routes by performance, and recommends optimal factory-product
assignments to reduce operational costs for Nassau Candy Distributor.

## 📊 Dataset
- 10,194 orders | 15 products | 5 factories | 4 regions
- Fields: Order Date, Ship Date, Ship Mode, Region, Product, Sales, Profit

## 🔬 Methodology
1. Exploratory Data Analysis (Jupyter Notebook)
2. Lead Time Prediction (Linear Regression, Random Forest, Gradient Boosting)
3. Route Clustering (KMeans) to identify slow and high risk routes
4. Scenario Simulation Engine for factory reassignment
5. Streamlit Dashboard with 5 interactive modules

## 📈 Key Results
- Best Model: Random Forest Regressor
- Key Finding: Hair Toffee has the highest avg lead time of 1,455 days
- Key Finding: Chocolate division has highest profit margin at 67.4%
- Opportunity: Sugar Shack products show highest reassignment potential

## 🚀 Run Locally
1. Clone the repository
2. Install dependencies:
   pip install -r requirements.txt
3. Run the Streamlit app:
   cd app
   streamlit run streamlit_app.py

## 📁 Project Structure
- data/        — Dataset CSV files
- notebooks/   — EDA, ML Models, Clustering notebooks
- models/      — Saved model .pkl files
- app/         — Streamlit dashboard
- reports/     — Charts and visualizations

## 🛠️ Technologies Used
- Python 3.11
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn, Plotly
- Streamlit
- Jupyter Notebook
- Git & GitHub