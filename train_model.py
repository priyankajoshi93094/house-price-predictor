import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("house_data_with_price.csv")  

# Remove duplicates
df.drop_duplicates(inplace=True)

# Handle missing values
df.fillna({
    'Square_Feet': df['Square_Feet'].mean(),
    'Bedrooms': df['Bedrooms'].mode()[0],
    'Bathrooms': df['Bathrooms'].mode()[0],  
    'Floors': df['Floors'].mode()[0],  
    'Price': df['Price'].mean()
}, inplace=True)

# Encode Location & Save LabelEncoder
encoder = LabelEncoder()
df['Location'] = encoder.fit_transform(df['Location'])

# Save LabelEncoder for later use
with open("location_encoder.pkl", "wb") as enc_file:
    pickle.dump(encoder, enc_file)

# Select features (✅ Matches app.py and web.py)
X = df[['Square_Feet', 'Bedrooms', 'Bathrooms', 'Floors', 'Location']]
y = df['Price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save trained model
with open("house_price_model.pkl", "wb") as model_file:
    pickle.dump(model, model_file)

# Evaluate model
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"Model Trained ✅ | MAE: {mae:.2f} | RMSE: {rmse:.2f}")
print("Model saved as 'house_price_model.pkl'")
print("Location Encoder saved as 'location_encoder.pkl'")
