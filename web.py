import numpy as np
import pandas as pd
import pickle  
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Sample dataset with multiple features
data = {
    'Square_Feet': [750, 800, 850, 900, 950, 1000, 1100, 1200, 1300, 1400],
    'Bedrooms': [1, 2, 2, 3, 3, 3, 4, 4, 4, 5],
    'Bathrooms': [1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
    'Floors': [1, 1, 1, 2, 2, 2, 3, 3, 3, 3],
    'Location': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],  # 1 = Urban, 0 = Rural
    'Price': [150000, 160000, 170000, 180000, 190000, 200000, 220000, 240000, 260000, 280000]
}

df = pd.DataFrame(data)

# Split dataset
X = df[['Square_Feet', 'Bedrooms', 'Bathrooms', 'Floors', 'Location']]  # Use all 5 features
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Save the trained model
with open("house_price_model.pkl", "wb") as model_file:
    pickle.dump(model, model_file)

print("✅ Model saved as 'house_price_model.pkl'")

# Check model accuracy
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("📊 Mean Absolute Error:", mae)
print("📊 Root Mean Squared Error:", rmse)


# Check shape of X_train
print("Shape of X_train:", X_train.shape)  # Should be (samples, 5)
print("Expected input shape:", model.coef_.shape)
