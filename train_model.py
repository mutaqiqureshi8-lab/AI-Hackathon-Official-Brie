"""
MARKETING AI - MODEL TRAINING
Fixed Version with PKR Support & Realistic Data
Ready to Run - Copy Paste and Execute
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os
import logging
from datetime import datetime

# ======================
# LOGGING CONFIGURATION
# ======================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ======================
# CONSTANTS - PKR BASED
# ======================
PKR_CONFIG = {
    'min_order_value': 2000,
    'max_order_value': 50000,
    'min_tenure': 1,
    'max_tenure': 60,
    'min_visits': 1,
    'max_visits': 50,
    'min_age': 18,
    'max_age': 70
}

def create_marketing_dataset(n_samples=1000):
    """Generate realistic marketing dataset with PKR values"""
    np.random.seed(42)
    
    # Age distribution
    age = np.random.normal(35, 12, n_samples)
    age = np.clip(age, 18, 70).astype(int)
    
    # Tenure distribution
    tenure = np.random.randint(1, 60, n_samples)
    
    # Order value in PKR
    avg_order_value = np.random.gamma(5, 800, n_samples)
    avg_order_value = np.clip(avg_order_value, 2000, 50000)
    avg_order_value = np.round(avg_order_value / 100) * 100
    
    # Purchase frequency
    purchase_frequency = np.random.gamma(2, 1.5, n_samples)
    purchase_frequency = np.clip(purchase_frequency, 0.5, 10.0)
    purchase_frequency = np.round(purchase_frequency, 1)
    
    # Engagement metrics
    email_engagement = np.random.beta(2, 5, n_samples)
    email_engagement = np.clip(email_engagement, 0.1, 0.9)
    email_engagement = np.round(email_engagement, 2)
    
    social_media_engagement = np.random.beta(3, 4, n_samples)
    social_media_engagement = np.clip(social_media_engagement, 0.1, 0.9)
    social_media_engagement = np.round(social_media_engagement, 2)
    
    website_visits = np.random.poisson(8, n_samples)
    website_visits = np.clip(website_visits, 1, 50)
    
    # Risk metrics
    cart_abandonment_rate = np.random.beta(2, 5, n_samples) * 0.6 + 0.2
    cart_abandonment_rate = np.clip(cart_abandonment_rate, 0.1, 0.8)
    cart_abandonment_rate = np.round(cart_abandonment_rate, 2)
    
    discount_sensitivity = np.random.beta(3, 4, n_samples) * 0.7 + 0.2
    discount_sensitivity = np.clip(discount_sensitivity, 0.1, 0.9)
    discount_sensitivity = np.round(discount_sensitivity, 2)
    
    # Create DataFrame
    df = pd.DataFrame({
        'age': age,
        'avg_order_value': avg_order_value,
        'purchase_frequency': purchase_frequency,
        'email_engagement': email_engagement,
        'social_media_engagement': social_media_engagement,
        'website_visits_per_month': website_visits,
        'customer_tenure_months': tenure,
        'cart_abandonment_rate': cart_abandonment_rate,
        'discount_sensitivity': discount_sensitivity
    })
    
    # Calculate CLV in PKR
    base_clv = (df['avg_order_value'] * df['purchase_frequency'] * 
                df['customer_tenure_months'])
    
    engagement_multiplier = (1 + df['email_engagement'] * 0.25 + 
                           df['social_media_engagement'] * 0.15)
    
    risk_penalty = (1 - df['cart_abandonment_rate'] * 0.3 - 
                   df['discount_sensitivity'] * 0.1)
    
    age_factor = 1 - 0.005 * ((df['age'] - 35) ** 2) / 100
    
    df['clv'] = base_clv * engagement_multiplier * risk_penalty * age_factor
    df['clv'] = df['clv'] * np.random.normal(1, 0.1, len(df))
    df['clv'] = np.maximum(df['clv'], 1000)
    df['clv'] = np.round(df['clv'] / 1000) * 1000
    
    return df

def train_model():
    """Train and save CLV prediction model"""
    logger.info("=" * 50)
    logger.info("STARTING MODEL TRAINING")
    logger.info("=" * 50)
    
    # Generate dataset
    logger.info("Generating synthetic marketing dataset...")
    df = create_marketing_dataset(2000)
    logger.info(f"Dataset created with {len(df)} samples")
    logger.info(f"CLV Range: ₨{df['clv'].min():,.0f} - ₨{df['clv'].max():,.0f}")
    
    # Prepare features
    X = df.drop('clv', axis=1)
    y = df['clv']
    feature_names = X.columns.tolist()
    logger.info(f"Features: {feature_names}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    logger.info("Training Gradient Boosting Regressor...")
    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        min_samples_split=20,
        min_samples_leaf=10,
        subsample=0.8,
        random_state=42
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    
    # Cross validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    # Log metrics
    logger.info("=" * 50)
    logger.info("MODEL PERFORMANCE")
    logger.info("=" * 50)
    logger.info(f"Train R² Score: {train_score:.3f}")
    logger.info(f"Test R² Score: {test_score:.3f}")
    logger.info(f"Cross-Validation R²: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
    logger.info(f"Mean Absolute Error: ₨{mae:,.0f}")
    logger.info(f"Root Mean Squared Error: ₨{rmse:,.0f}")
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    logger.info("\nTop 5 Important Features:")
    for idx, row in importance.head().iterrows():
        logger.info(f"  {row['feature']}: {row['importance']:.3f}")
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Save artifacts
    logger.info("\nSaving model artifacts...")
    joblib.dump(model, 'models/clv_model.pkl')
    joblib.dump(scaler, 'models/clv_scaler.pkl')
    joblib.dump(feature_names, 'models/clv_features.pkl')
    
    # Save metrics
    metrics = {
        'train_r2': train_score,
        'test_r2': test_score,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'mae': mae,
        'rmse': rmse,
        'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    joblib.dump(metrics, 'models/model_metrics.pkl')
    
    # Save dataset
    df.to_csv('data/marketing_data_pkr.csv', index=False)
    
    logger.info("=" * 50)
    logger.info("✅ MODEL TRAINING COMPLETED SUCCESSFULLY!")
    logger.info(f"Model saved in 'models/' directory")
    logger.info("=" * 50)
    
    return model, scaler, feature_names, metrics

def main():
    """Main execution function"""
    try:
        train_model()
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

# ======================
# THIS IS IMPORTANT - RUNS WHEN SCRIPT IS EXECUTED
# ======================
if __name__ == "__main__":
    main()