# QUESTION: Can we use past weather data to predict future weather conditions?

# Answer : Yes! I Successfully built a weather prediction model
# that can forecast temperature and other weather conditions based on historical data. While it's not as advanced as professional
# meteorlogy models, it gives us a strong foundation in data science,
# machine learning, and predictive analytics

# Step 1: Load the Weather Dataset

import pandas as pd
df = pd.read_csv("weather_predicition_dataset.csv")

# Display the first few rows of dataset
print(df.head())

# Display Basic Info On The Dataset
df.info()

# Display Summary Statistics
print(df.describe())

# Step 2: Check Missing Values
print(df.isnull().sum())

# Step 3 : Data Preprocessing
# 1.Handle missing Values
df=df.dropna()
# 2. Perform on-hot encoding on categorical variables 
df=pd.get_dummies(df, drop_first=True)
# 3. Feature Selection
# Define features and target variable

X = df.drop('BASEL_temp_mean', axis=1)
y = df['BASEL_temp_mean']
# Step 4: Split the data
from sklearn.model_selection import train_test_split

#Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Build and Train The Model
from sklearn.linear_model import LinearRegression

# Initialize the model
model = LinearRegression()

# Train the Model
model.fit(X_train, y_train)
# Step 6: Evaluate the Model
from sklearn.metrics import mean_squared_error, r2_score

# Make Prediction
y_pred = model.predict(X_test)

# Calculate Mean Squared Error
mse = mean_squared_error(y_test, y_pred)
print(f'Mean Squared Error: {mse}')  # THE LESS THE BETTER ACCUARCY

# Calculate R-Squared Score
r2 = r2_score(y_test, y_pred)
print(f'R-Squared Score {r2}')

# Step 7: Visualize th Results
import matplotlib.pyplot as plt

# Plot actual vs. predicted values
plt.scatter(y_test, y_pred)
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Actual Vs. Predicted Weather Conditions')
plt.show()