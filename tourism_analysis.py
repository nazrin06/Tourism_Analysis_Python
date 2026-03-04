# %%
#LOAD AND INSPECT DATA
import ast
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt 
df = pd.read_csv('Tourism_Hospitality_Industry_Analysis.csv')
df.head()
df.info()
df.describe()
df.duplicated()
df.isna().sum()
print(df.dtypes)

# %%
#DATA CLEANING
#Country and City are converted to categorical variables to optimize memory and prepare for encoding. 

df['Country'] = df['Country'].astype('category')
df['City'] = df['City'].astype('category')

# Hotel Rating is converted to numeric format to preserve its ordinal nature for analysis and modeling

df['Hotel_Rating']= df['Hotel_Rating'].astype(str)

df['Hotel_Rating']= df['Hotel_Rating'].str.extract('(\d)').astype(float)
# A separate flag is created for better analyzing unrated hotels(such as earnings and customer preference) and to avoid biased analysis

df['hotels_unrated'] = df['Hotel_Rating'].isna().astype(int)
df['Spending_per_visitor']= round(df['Tourism_Revenue_USD'] / df['Number_of_Tourists'],2)

df.to_csv('Tourism_analysis.csv')

df.to_csv('Tourism_analysis.csv')

# %%
# 📊 Market Analysis: Identify travel trends and popular destinations.

import matplotlib.ticker as ticker


plt.figure(figsize=(10, 6))
ax = df.groupby('Month')['Number_of_Tourists'].sum().plot(kind='line', marker='o')


plt.title('Total Monthly Tourist Arrivals', fontsize=14, pad=15)
plt.xlabel('Month', fontsize=12)
plt.ylabel('Total Tourists', fontsize=12)


ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: format(int(x), ',')))


plt.xticks(range(1, 13))

plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

"""The graph illustrates a highly volatile seasonal pattern in tourist arrivals over a 12-month period.
June is the busiest month, reaching an annual high of over 6.5 million tourists. 
This suggests a strong "summer" or "high season" appeal
November is the quietest month of the year, with arrivals plummeting to roughly 3.4 million representing 48% drop from the June peak"""

# %%
#IDENTIFYING THE TOP 10 TOURIST DESTINATIONS
df.groupby('City')['Number_of_Tourists'].sum().sort_values(ascending=False).head(10)

""" Johannesburg and Luxor are the top destinations, 
both raking in over 2.3 million tourists.
 The bottom three cities (Frankfurt, Sentosa Island, and Rome) 
are separated by fewer than 300 tourists. 
This suggests they are essentially equal in popularity"""

# %%
#VISUALIZING THE TOP 10 TOURIST DESTINATIONS
import matplotlib.pyplot as plt
import seaborn as sns

cities = ['Johannesburg', 'Luxor', 'Beijing', 'Manchester', 'Rio de Janeiro', 
          'Cape Town', 'Mumbai', 'Frankfurt', 'Sentosa Island', 'Rome']
tourists = [2333148, 2300312, 1946442, 1731576, 1687820, 
            1674675, 1571673, 1520560, 1520403, 1520283]
plt.figure(figsize=(12,7))
ax = sns.barplot(x=tourists,y=cities,palette='viridis')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: format(int(x), ',')))

plt.title('Top 10 Most Visited Cities', fontsize=16, pad=20)
plt.xlabel('Total Number of Tourists', fontsize=12)
plt.ylabel('City', fontsize=12)

for i, v in enumerate(tourists):
    ax.text(v + 30000, i, format(v, ','), color='black', va='center', fontweight='bold')

plt.tight_layout()
plt.show()

# %%
# IDENTIFYING THE TOP PERFORMING LOCATIONS FOR EDUCATIONAL TRAVELERS

edu_df = df[df['Purpose_of_Visit'] == 'Educational']


city_counts = edu_df['City'].value_counts().head(5)


plt.figure(figsize=(10, 6))
city_counts.plot(kind='bar', color='#1a5276') 

plt.title('Top 5 Cities for Educational Travelers', fontsize=14)
plt.ylabel('Number of Tourists', fontsize=12)
plt.xlabel('City', fontsize=12)
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

"""Sentosa Island and Johannesburg top the chart as the primary hub 
for educational travellers which helps us understand that the majority of 
travellers choose these destinations for educational purposes as can be seen
 from the "Top 10 most visited cities" bar chart"""

# %%
#PREDICTIVE MODELLING
#CREATIING A TIME STEP

import pandas as pd
from sklearn.linear_model import LinearRegression


df = df.sort_values(['Year', 'Month'])


df['Time_Step'] = range(len(df))


month_dummies = pd.get_dummies(df['Month'], prefix='Month', drop_first=True).astype(int)


X = pd.concat([df[['Time_Step']], month_dummies], axis=1)
y = df['Tourism_Revenue_USD']


model = LinearRegression().fit(X, y)






# %%

last_step = df['Time_Step'].max()
last_month = df['Month'].iloc[-1]
last_year = df['Year'].iloc[-1]


future_months = []
curr_m, curr_y = last_month, last_year

for i in range(1, 7):
    curr_m += 1
    if curr_m > 12:
        curr_m = 1
        curr_y += 1
    future_months.append({'Year': curr_y, 'Month': curr_m, 'Time_Step': last_step + i})

future_df = pd.DataFrame(future_months)


future_dummies = pd.get_dummies(future_df['Month'], prefix='Month').astype(int)


for col in month_dummies.columns:
    if col not in future_dummies.columns:
        future_dummies[col] = 0


X_future = pd.concat([future_df[['Time_Step']], future_dummies[month_dummies.columns]], axis=1)


future_df['Predicted_Revenue'] = model.predict(X_future)

print(future_df[['Year', 'Month', 'Predicted_Revenue']])


# %%
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
df = pd.read_csv('Tourism_analysis.csv')


history_dates = pd.to_datetime(df[['Year', 'Month']].assign(Day=1))
future_dates = pd.date_range(start=history_dates.max() + pd.DateOffset(months=1), periods=6, freq='MS')
df['Date'] = pd.to_datetime(df[['Year', 'Month']].assign(DAY=1))

df.resample('MS', on='Date')['Tourism_Revenue_USD'].mean().plot(figsize=(12, 6))



plt.plot(history_dates, df['Tourism_Revenue_USD'], label='Historical Revenue', color='blue', linewidth=2)


plt.plot(future_dates, future_df['Predicted_Revenue'], label='6-Month Forecast', color='orange', linestyle='--', marker='o')
plt.xlim(left=datetime(2020, 1, 1), right=datetime(2025, 6, 1))


plt.title('Tourism Revenue Forecast (Linear Regression with Seasonality)')
plt.xlabel('Date')
     
plt.ylabel('Revenue_USD')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

"""Despite extreme month-to-month fluctuations
in the past four years, the model predicts a steady, 
positive growth trend for the first half of 2025"""

# %%
#Spending by travel type

import pandas as pd
import plotly.express as px

# 1. Load your data correctly first
# If using a CSV:
df = pd.read_csv('Tourism_analysis.csv')

# 2. Verify column names (optional but helpful)
print(df.columns)

# 3. Run your treemap code
fig = px.treemap(df, 
                 path=['Purpose_of_Visit'], 
                 values='Tourist_Spending_USD',
                 color='Tourist_Spending_USD', 
                 color_continuous_scale='RdBu',
                 title='Tourist Spending by Travel Type')
fig.update_traces(textinfo="label+value")

fig.show()
"""The Big Spenders: Educational and Business travellers- Businesses should prioritize this type of travellers in order to maximize revenue.
Low Spenders: Family and religious travels. This can be attributed to low-cost accomodation preferences or staying with relatives"""


# %%
# TOURISM GROWTH RATE YEAR OVER YEAR
df.groupby(df['Year'])['Number_of_Tourists'].sum().pct_change()

# %%
# # TOURISM GROWTH RATE YEAR OVER YEAR -- VISUALIZED

yoy_growth = df.groupby('Year')['Number_of_Tourists'].sum().pct_change() * 100


plt.figure(figsize=(10, 6))
colors = ['grey' if pd.isna(x) else ('#27ae60' if x > 0 else '#c0392b') for x in yoy_growth]
ax = yoy_growth.plot(kind='bar', color=colors)


plt.title('Year-over-Year (YoY) Growth in Tourist Arrivals', fontsize=14)
plt.ylabel('Growth Percentage (%)')
plt.axhline(0, color='black', linewidth=1) 


for i, v in enumerate(yoy_growth):
    if not pd.isna(v):
        ax.text(i, v + (1 if v > 0 else -3), f"{v:.1f}%", ha='center', fontweight='bold')

plt.show()

"""While the destination successfully rebounded in 2022 and 2023 with double-digit growth, 
it is currently facing a growth crisis in 2024. 
The 17.8% drop in arrivals is the largest decline in the five-year period,
 suggesting that current strategies are no longer effective at attracting or retaining visitors"""


# %%
#MACHINE LEARNING APPLICATIONS-PREDICTIVE BUILDING
#PREDICTING VISITOR DEMAND

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


median_score = df['Hotel_Rating'].median()
df['Is_Satisfied'] = (df['Hotel_Rating'] >= median_score).astype(int)

df_encoded = pd.get_dummies(df, columns=['Purpose_of_Visit', 'City'], drop_first=True)


X = df_encoded.drop(['Is_Satisfied', 'Hotel_Rating',
                     'Spending_per_visitor', 'Unnamed: 0', 'Unnamed: 0.1'], 
                    axis=1, errors='ignore')


X = X.select_dtypes(include=['number'])

y = df_encoded['Is_Satisfied']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)


y_pred = clf.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print("\nDetailed Report:\n", classification_report(y_test, y_pred))

""" INSIGHTS
The Random Forest model achieved 69% accuracy. It shows high sensitivity (83% recall) for satisfied guests,
 though it is more conservative in identifying unsatisfied guests. 
This suggests that while 'Purpose of Visit' and 'City' are strong indicators of a positive stay, 
negative experiences may be driven by factors not present in the dataset 
 (like specific staff interactions or weather)"""


# %%
import matplotlib.pyplot as plt
import seaborn as sns


feature_imp = pd.DataFrame({'Feature': X.columns, 'Importance': clf.feature_importances_})


feature_imp = feature_imp.sort_values(by='Importance', ascending=False).head(5)

# 3. Plot
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_imp, palette='viridis', legend=False)
plt.title('Top Features Predicting Tourist Satisfaction')
plt.xlabel('Importance Score')
plt.ylabel('Feature Name')
plt.show()

""""Feature importance analysis reveals that the number of unrated hotels is the primary driver with a score of around 0.135 
which surpasses the following features by a large margin, The dominance of the 'unrated' feature suggests that
   unconventional or boutique accommodations may play a 
disproportionate role in determining tourist satisfaction compared to traditional metrics 
like airport traffic or online review volume.""""


# %%
#Overlaying tourist arrivals with satisfaction scores
import matplotlib.pyplot as plt


monthly_data = df.groupby('Month').agg({
    'Number_of_Tourists': 'sum',
    'Tourist_Satisfaction_Score': 'mean'
}).reset_index()


fig, ax1 = plt.subplots(figsize=(12, 6))

color_arrivals = '#3498db'
ax1.set_xlabel('Month', fontsize=12)
ax1.set_ylabel('Total Tourists', color=color_arrivals, fontsize=12)
bars = ax1.bar(monthly_data['Month'], monthly_data['Number_of_Tourists'], 
               color=color_arrivals, alpha=0.3, label='Total Arrivals')
ax1.tick_params(axis='y', labelcolor=color_arrivals)


ax2 = ax1.twinx()
color_sat = '#e74c3c' 
ax2.set_ylabel('Mean Satisfaction Score', color=color_sat, fontsize=12)
ax2.plot(monthly_data['Month'], monthly_data['Tourist_Satisfaction_Score'], 
         color=color_sat, marker='o', linewidth=3, label='Avg Satisfaction')
ax2.tick_params(axis='y', labelcolor=color_sat)


plt.title('Tourist Arrivals vs. Satisfaction Trends', fontsize=15, pad=20)
plt.xticks(range(1, 13))
ax1.grid(axis='y', linestyle='--', alpha=0.5)


lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax2.legend(lines + lines2, labels + labels2, loc='upper left')

plt.tight_layout()
plt.show()

#It can be inferred from the graph that high crowds lead to low satisfaction.
#This suggests that infrastructure (like hotels and transport) might be struggling to handle the peak volume.


# %%



