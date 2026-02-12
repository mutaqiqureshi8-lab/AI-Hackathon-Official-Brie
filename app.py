"""
MARKETING AI - CLV PREDICTOR (PKR)
Flask Version - Complete Web Application
FIXED: generate_recommendations function
"""

from flask import Flask, render_template, request, jsonify, send_file
import joblib
import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')  # For server
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import io
import base64
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-this'

# ======================
# CONSTANTS
# ======================
MODEL_DIR = 'models'
CLV_THRESHOLDS = {
    'high_value': 50000,
    'medium_value': 20000,
    'low_value': 0
}

# ======================
# MODEL LOADING
# ======================
def load_model_assets():
    """Load model, scaler, and features"""
    try:
        model = joblib.load(os.path.join(MODEL_DIR, 'clv_model.pkl'))
        scaler = joblib.load(os.path.join(MODEL_DIR, 'clv_scaler.pkl'))
        feature_names = joblib.load(os.path.join(MODEL_DIR, 'clv_features.pkl'))
        
        metrics_path = os.path.join(MODEL_DIR, 'model_metrics.pkl')
        metrics = joblib.load(metrics_path) if os.path.exists(metrics_path) else None
        
        return model, scaler, feature_names, metrics
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None, None, None

# Load model at startup
model, scaler, FEATURE_NAMES, MODEL_METRICS = load_model_assets()

# ======================
# HELPER FUNCTIONS
# ======================
def validate_inputs(age, avg_order, purchase_freq, tenure):
    """Validate user inputs"""
    warnings = []
    if avg_order < 2000:
        warnings.append("Average order value seems too low for Pakistan market")
    if avg_order > 100000:
        warnings.append("Average order value unusually high")
    if purchase_freq > 8:
        warnings.append("Purchase frequency unusually high")
    if tenure > 60:
        warnings.append("Tenure exceeds maximum range")
    return warnings

def generate_clv_plot(clv_value):
    """Generate CLV distribution plot and return as base64"""
    np.random.seed(42)
    ref_clv = np.random.gamma(2, 15000, 1000)
    
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.histplot(ref_clv, bins=50, kde=True, color='#4CAF50', alpha=0.6, ax=ax)
    ax.axvline(clv_value, color='red', linestyle='--', linewidth=2.5, 
               label=f'Your Customer: PKR {clv_value:,.0f}')
    ax.set_xlabel('Customer Lifetime Value (PKR)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Customer Lifetime Value Distribution', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Calculate percentile
    percentile = (ref_clv < clv_value).mean() * 100
    ax.text(0.98, 0.95, f'Percentile: {percentile:.0f}th', 
            transform=ax.transAxes, ha='right', fontsize=11,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    
    # Convert plot to base64
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url, percentile

# ======================
# FIXED: generate_recommendations FUNCTION
# ======================
def generate_recommendations(email_eng, social_eng, discount_sens, cart_abandon, budget, clv):
    """Generate AI-powered recommendations - FIXED VERSION"""
    recommendations = []
    
    # 1. Email Marketing (ALWAYS ADD)
    if email_eng > 0.5:
        recommendations.append({
            'channel': '📧 Email Marketing',
            'budget': int(budget * 0.35),
            'roi': '220-280%',
            'reason': f'High email engagement ({email_eng:.0%}) - segment and personalize',
            'action': 'Create segmented campaigns with personalized product recommendations',
            'priority': 'High',
            'icon': 'envelope'
        })
    else:
        recommendations.append({
            'channel': '📧 Email Marketing',
            'budget': int(budget * 0.25),
            'roi': '150-200%',
            'reason': 'Build email engagement through welcome series',
            'action': 'Start with re-engagement campaign',
            'priority': 'Medium',
            'icon': 'envelope'
        })
    
    # 2. Social Media (ALWAYS ADD)
    if social_eng > 0.45:
        recommendations.append({
            'channel': '📱 Social Media Ads',
            'budget': int(budget * 0.30),
            'roi': '180-240%',
            'reason': f'Strong social engagement ({social_eng:.0%})',
            'action': 'Run retargeting campaigns with lookalike audiences',
            'priority': 'High',
            'icon': 'share'
        })
    else:
        recommendations.append({
            'channel': '📱 Social Media Ads',
            'budget': int(budget * 0.20),
            'roi': '120-160%',
            'reason': 'Build brand awareness through targeted ads',
            'action': 'Start with small budget test campaigns',
            'priority': 'Medium',
            'icon': 'share'
        })
    
    # 3. Discount Recommendation (INDEPENDENT CONDITION)
    if discount_sens > 0.6:
        recommendations.append({
            'channel': '💰 Targeted Discounts',
            'budget': int(budget * 0.25),
            'roi': '150-200%',
            'reason': f'High discount sensitivity ({discount_sens:.0%})',
            'action': 'Limited-time offers with urgency messaging',
            'priority': 'Medium',
            'icon': 'tag'
        })
    
    # 4. Cart Abandonment (INDEPENDENT CONDITION)
    if cart_abandon > 0.4:
        recommendations.append({
            'channel': '🛒 Abandoned Cart',
            'budget': int(budget * 0.20),
            'roi': '250-320%',
            'reason': f'High abandonment rate ({cart_abandon:.0%})',
            'action': '3-step email sequence with 10% discount',
            'priority': 'High',
            'icon': 'cart'
        })
    
    # 5. SEO/Content (FALLBACK)
    if len(recommendations) < 3:
        recommendations.append({
            'channel': '🔍 SEO/Content',
            'budget': int(budget * 0.20),
            'roi': '200-250%',
            'reason': 'Long-term organic growth strategy',
            'action': 'Blog posts and product guides',
            'priority': 'Medium',
            'icon': 'search'
        })
    
    # 6. Retargeting (FALLBACK)
    if len(recommendations) < 3:
        recommendations.append({
            'channel': '📱 Retargeting Ads',
            'budget': int(budget * 0.15),
            'roi': '180-220%',
            'reason': 'Re-engage website visitors',
            'action': 'Dynamic product ads on Facebook/Google',
            'priority': 'Medium',
            'icon': 'arrow-repeat'
        })
    
    return recommendations[:3]  # Always return top 3

def get_segment(clv):
    """Get customer segment based on CLV"""
    if clv > CLV_THRESHOLDS['high_value']:
        return '💎 High Value', 'high'
    elif clv > CLV_THRESHOLDS['medium_value']:
        return '⭐ Medium Value', 'medium'
    else:
        return '🌱 New Prospect', 'low'

# ======================
# ROUTES
# ======================

@app.route('/')
def index():
    """Home page with input form"""
    if model is None:
        return render_template('error.html', 
                             message="Model not loaded. Please train the model first.",
                             command="python train_model.py")
    
    return render_template('index.html', 
                         metrics=MODEL_METRICS)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        # Get form data
        age = int(request.form.get('age', 35))
        tenure = int(request.form.get('tenure', 12))
        avg_order = float(request.form.get('avg_order', 8500))
        purchase_freq = float(request.form.get('purchase_freq', 2.5))
        email_eng = float(request.form.get('email_eng', 0.4))
        social_eng = float(request.form.get('social_eng', 0.3))
        website_visits = int(request.form.get('website_visits', 8))
        cart_abandon = float(request.form.get('cart_abandon', 0.35))
        discount_sens = float(request.form.get('discount_sens', 0.6))
        budget = int(request.form.get('budget', 2500000))
        target_segment = request.form.get('target_segment', 'New Customers')
        optimize_for = request.form.get('optimize_for', 'Maximize Revenue')
        
        # Validate inputs
        warnings = validate_inputs(age, avg_order, purchase_freq, tenure)
        
        # Prepare input data
        input_data = pd.DataFrame([{
            'age': age,
            'avg_order_value': avg_order,
            'purchase_frequency': purchase_freq,
            'email_engagement': email_eng,
            'social_media_engagement': social_eng,
            'website_visits_per_month': website_visits,
            'customer_tenure_months': tenure,
            'discount_sensitivity': discount_sens,
            'cart_abandonment_rate': cart_abandon
        }])
        
        # Ensure correct feature order
        input_data = input_data[FEATURE_NAMES]
        
        # Scale and predict
        input_scaled = scaler.transform(input_data)
        clv_prediction = float(model.predict(input_scaled)[0])
        
        # Calculate ROI
        roi_potential = min(350, (clv_prediction / budget * 1000))
        
        # Get segment
        segment, segment_class = get_segment(clv_prediction)
        
        # Generate plot
        plot_url, percentile = generate_clv_plot(clv_prediction)
        
        # Generate recommendations - USING FIXED FUNCTION
        recommendations = generate_recommendations(
            email_eng, social_eng, discount_sens, cart_abandon, budget, clv_prediction
        )
        
        # Get model confidence
        confidence = min(95, int(MODEL_METRICS['test_r2'] * 100)) if MODEL_METRICS else 85
        
        # Prepare context for template
        context = {
            'clv': f"{clv_prediction:,.0f}",
            'roi': f"{roi_potential:.0f}",
            'segment': segment,
            'segment_class': segment_class,
            'percentile': f"{percentile:.0f}",
            'confidence': confidence,
            'plot_url': plot_url,
            'recommendations': recommendations,
            'warnings': warnings,
            'budget': f"{budget:,.0f}",
            'input_data': {
                'age': age,
                'tenure': tenure,
                'avg_order': f"{avg_order:,.0f}",
                'purchase_freq': purchase_freq,
                'email_eng': f"{email_eng:.0%}",
                'social_eng': f"{social_eng:.0%}",
                'website_visits': website_visits,
                'cart_abandon': f"{cart_abandon:.0%}",
                'discount_sens': f"{discount_sens:.0%}"
            },
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return render_template('result.html', **context)
        
    except Exception as e:
        return render_template('error.html', 
                             message=f"Prediction failed: {str(e)}",
                             command="Check your inputs and try again")

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """REST API endpoint for predictions"""
    try:
        data = request.get_json()
        
        # Extract features
        input_data = pd.DataFrame([{
            'age': data.get('age', 35),
            'avg_order_value': data.get('avg_order_value', 8500),
            'purchase_frequency': data.get('purchase_frequency', 2.5),
            'email_engagement': data.get('email_engagement', 0.4),
            'social_media_engagement': data.get('social_media_engagement', 0.3),
            'website_visits_per_month': data.get('website_visits_per_month', 8),
            'customer_tenure_months': data.get('customer_tenure_months', 12),
            'discount_sensitivity': data.get('discount_sensitivity', 0.6),
            'cart_abandonment_rate': data.get('cart_abandonment_rate', 0.35)
        }])
        
        input_data = input_data[FEATURE_NAMES]
        input_scaled = scaler.transform(input_data)
        clv_prediction = float(model.predict(input_scaled)[0])
        
        return jsonify({
            'success': True,
            'prediction': clv_prediction,
            'prediction_formatted': f"PKR {clv_prediction:,.0f}",
            'segment': get_segment(clv_prediction)[0],
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })

# ======================
# ERROR HANDLERS
# ======================
@app.errorhandler(404)
def not_found_error(error):
    return render_template('error.html', 
                         message="Page not found",
                         command="Return to home page"), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('error.html', 
                         message="Internal server error",
                         command="Please try again later"), 500

if __name__ == '__main__':
    # Check if model exists
    if model is None:
        print("\n" + "="*50)
        print("❌ MODEL NOT FOUND!")
        print("="*50)
        print("\nPlease train the model first:")
        print("  python train_model.py\n")
    else:
        print("\n" + "="*50)
        print("✅ MARKETING AI - FLASK APP RUNNING")
        print("="*50)
        print(f"\n📍 Local: http://localhost:5000")
        print(f"📍 API:   http://localhost:5000/api/predict")
        print(f"📍 Health: http://localhost:5000/health\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)