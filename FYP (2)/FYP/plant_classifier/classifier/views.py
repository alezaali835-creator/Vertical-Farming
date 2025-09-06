
import os
import joblib
import numpy as np
from django.shortcuts import render
from django.conf import settings
from django.core.cache import cache

# Global variables to store models (loaded once)
MODELS = None
LABEL_ENCODER = None
SCALER = None

def load_models():
    """Load the pre-trained models, label encoder, and scaler."""
    global MODELS, LABEL_ENCODER, SCALER
    if MODELS is None or LABEL_ENCODER is None or SCALER is None:
        try:
            label_encoder_path = os.path.join( 'C:/Users/aleza/Desktop/FYP (2)/FYP/plant_classifier/plant_classifier/label_encoder.pkl')
            scaler_path = os.path.join('C:/Users/aleza/Desktop/FYP (2)/FYP/plant_classifier/plant_classifier/scaler.pkl')

            if not os.path.exists(label_encoder_path):
                raise FileNotFoundError(f"Label encoder file not found at {label_encoder_path}")
            if not os.path.exists(scaler_path):
                raise FileNotFoundError(f"Scaler file not found at {scaler_path}")
                
            LABEL_ENCODER = joblib.load(label_encoder_path)
            SCALER = joblib.load(scaler_path)
            
            MODELS = {}
            model_files = {
                'svm': 'svm_model.pkl',
                'random_forest': 'random_forest_model.pkl',
                'xgboost': 'xgboost_model.pkl',
                'logistic_regression': 'logistic_regression_model.pkl'
            }
            
            for model_name, model_file in model_files.items():
                model_path = os.path.join('C:/Users/aleza/Desktop/FYP (2)/FYP/plant_classifier/plant_classifier', 'models', model_file)
                if not os.path.exists(model_path):
                    raise FileNotFoundError(f"Model file not found at {model_path}")
                MODELS[model_name] = joblib.load(model_path)
                
        except Exception as e:
            raise Exception(f"Error loading models: {str(e)}")
    return MODELS, LABEL_ENCODER, SCALER

def index(request):
    """Render the dashboard."""
    return render(request, 'index.html')

def predict(request, model_name):
    """Handle prediction requests for a specific model."""
    if request.method == 'POST':
        try:
            # Load models and preprocessors
            models, label_encoder, scaler = load_models()

            # Validate model name
            if model_name not in models:
                return render(request, f'{model_name}.html', {
                    'error': 'Invalid model selected.',
                    'model_name': model_name.replace('_', ' ').title()
                })

            # Get input features from form
            feature_names = ['nitrogen', 'phosphorus', 'potassium', 'temperature', 'humidity', 'rainfall']
            features = []
            for feature in feature_names:
                value = request.POST.get(feature, '').strip()
                if not value:
                    return render(request, f'{model_name}.html', {
                        'error': f'Missing {feature.replace("_", " ").title()}.',
                        'model_name': model_name.replace('_', ' ').title()
                    })
                try:
                    value = float(value)
                    if value < 0:
                        return render(request, f'{model_name}.html', {
                            'error': f'{feature.replace("_", " ").title()} cannot be negative.',
                            'model_name': model_name.replace('_', ' ').title()
                        })
                    features.append(value)
                except ValueError:
                    return render(request, f'{model_name}.html', {
                        'error': f'{feature.replace("_", " ").title()} must be a valid number.',
                        'model_name': model_name.replace('_', ' ').title()
                    })

            # Load feature ranges from cache or dataset analysis
            ranges = cache.get('feature_ranges')
            if not ranges:
                # Example ranges (replace with your dataset's min/max from Kaggle EDA)
                ranges = {
                    'nitrogen': (0, 200),
                    'phosphorus': (0, 150),
                    'potassium': (0, 300),
                    'temperature': (0, 50),
                    'humidity': (0, 100),
                    'rainfall': (0, 3000)
                }
                cache.set('feature_ranges', ranges, timeout=3600)  # Cache for 1 hour

            # Validate feature ranges
            for i, feature in enumerate(feature_names):
                min_val, max_val = ranges[feature]
                if not (min_val <= features[i] <= max_val):
                    return render(request, f'{model_name}.html', {
                        'error': f'{feature.replace("_", " ").title()} must be between {min_val} and {max_val}.',
                        'model_name': model_name.replace('_', ' ').title()
                    })

            # Preprocess input
            features = np.array(features).reshape(1, -1)
            features_scaled = scaler.transform(features)

            # Make prediction with the selected model
            model = models[model_name]
            pred = model.predict(features_scaled)
            prediction = label_encoder.inverse_transform(pred)[0]

            return render(request, f'{model_name}.html', {
                'prediction': prediction,
                'model_name': model_name.replace('_', ' ').title(),
                'input_values': dict(zip(feature_names, features[0]))
            })
        except Exception as e:
            return render(request, f'{model_name}.html', {
                'error': f'Error: {str(e)}',
                'model_name': model_name.replace('_', ' ').title()
            })
    return render(request, f'{model_name}.html', {
        'model_name': model_name.replace('_', ' ').title()
    })



def compare(request):
    """Compare predictions from all models for the same input."""
    if request.method == 'POST':
        try:
            models, label_encoder, scaler = load_models()
            feature_names = ['nitrogen', 'phosphorus', 'potassium', 'temperature', 'humidity', 'rainfall']
            features = []
            for feature in feature_names:
                value = request.POST.get(feature, '').strip()
                if not value:
                    return render(request, 'compare.html', {'error': f'Missing {feature.replace("_", " ").title()}.'})
                try:
                    value = float(value)
                    if value < 0:
                        return render(request, 'compare.html', {'error': f'{feature.replace("_", " ").title()} cannot be negative.'})
                    features.append(value)
                except ValueError:
                    return render(request, 'compare.html', {'error': f'{feature.replace("_", " ").title()} must be a valid number.'})

            ranges = cache.get('feature_ranges')
            if not ranges:
                ranges = {
                    'nitrogen': (0, 200),
                    'phosphorus': (0, 150),
                    'potassium': (0, 300),
                    'temperature': (0, 50),
                    'humidity': (0, 100),
                    'rainfall': (0, 3000)
                }
                cache.set('feature_ranges', ranges, timeout=3600)

            for i, feature in enumerate(feature_names):
                min_val, max_val = ranges[feature]
                if not (min_val <= features[i] <= max_val):
                    return render(request, 'compare.html', {
                        'error': f'{feature.replace("_", " ").title()} must be between {min_val} and {max_val}.'
                    })

            features = np.array(features).reshape(1, -1)
            features_scaled = scaler.transform(features)
            predictions = {}
            for model_name, model in models.items():
                pred = model.predict(features_scaled)
                predictions[model_name.replace('_', ' ').title()] = label_encoder.inverse_transform(pred)[0]

            return render(request, 'compare.html', {
                'predictions': predictions,
                'input_values': dict(zip(feature_names, features[0]))
            })
        except Exception as e:
            return render(request, 'compare.html', {'error': f'Error: {str(e)}'})
    return render(request, 'compare.html')
