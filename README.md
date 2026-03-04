Global Tourism & Hospitality Industry Analysis 
Project Overview
This project provides a comprehensive analysis of the tourism and hospitality sector using Python. By analyzing historical travel data, I identify seasonal trends, top-performing destinations, and spending behaviors. The project culminates in a Predictive Revenue Forecast using Linear Regression to assist stakeholders in future resource allocation.

Tech Stack
Language: Python
Libraries:
Data Manipulation: Pandas, NumPy
Visualization: Matplotlib, Seaborn, Plotly Express (Interactive Treemaps)
Machine Learning: Scikit-Learn (Linear Regression)

Data Engineering & Cleaning
To ensure the data was "analysis-ready," I performed the following:
Memory Optimization: Converted Country and City to categorical types.
Feature Extraction: Extracted numeric values from Hotel Rating and created a hotels_unrated flag to prevent bias in earnings analysis.
Metric Creation: Engineered a Spending_per_visitor column to measure economic impact per tourist.

Key Insights & Visualizations
1. Seasonal Volatility
Finding: June is the peak month (>6.5M tourists), while November sees a 48% drop in arrivals.
Insight: Marketing efforts should target the "shoulder seasons" to stabilize revenue year-round.

2. Top Destinations
Top Performers: Johannesburg and Luxor lead globally with over 2.3M arrivals each.
Educational Hubs: Sentosa Island and Johannesburg are the primary destinations for educational travelers.

4. Spending Behavior (Treemap Analysis)
High Value: Business and Educational travelers are the "Big Spenders."
Budget Focused: Family and Religious travel show the lowest spending, likely due to low-cost accommodation preferences.

5. Year-over-Year (YoY) Growth
Identified a significant 17.8% drop in 2024 arrivals, indicating a need for a shift in current tourism strategies despite previous rebounds in 2022/2023.

Predictive Modeling (Revenue Forecasting)
I implemented a Linear Regression model incorporating seasonality (using one-hot encoding for months) to forecast revenue for the first half of 2025.
Result: Despite past volatility, the model predicts a steady positive growth trend for early 2025.
