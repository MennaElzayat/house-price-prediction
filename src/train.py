# House Price Training Script
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import pickle

def train_house_model():
    # Create mock dataset
    np.random.seed(42)
    data = pd.DataFrame({
        'GrLivArea': np.random.randint(800, 4000, 500),
        'OverallQual': np.random.randint(1, 11, 500),
        'GarageCars': np.random.randint(0, 5, 500),
        'YearBuilt': np.random.randint(1950, 2026, 500),
        'SalePrice': np.random.uniform(50000, 500000, 500)
    })
    
    # Feature scaling
    X = data.drop('SalePrice', axis=1)
    y = np.log1p(data['SalePrice']) # Log transform target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_split=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = GradientBoostingRegressor(random_state=42)
    model.fit(X_train_scaled, y_train)
    
    preds = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    
    print(f"Test RMSE (Log): {rmse:.4f}")
    print(f"Test R2 Score: {r2:.4f}")
    
    # Save artifacts
    with open('models/house_model.pkl', 'wb') as f:
        pickle.dump((scaler, model), f)
    print("Model & Scaler saved to models/house_model.pkl")

if __name__ == '__main__':
    train_house_model()
