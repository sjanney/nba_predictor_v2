"""
Ensemble Model - Combines multiple ML models for NBA game prediction
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
import joblib
import os
import config


class NBAEnsemble:
    """Ensemble of multiple models for NBA game winner prediction"""
    
    def __init__(self):
        self.models = {}
        self.ensemble = None
        self.feature_names = None
        self.is_trained = False
        
    def create_models(self):
        """Create individual models"""
        self.models = {
            'random_forest': RandomForestClassifier(
                **config.MODEL_PARAMS['random_forest']
            ),
            'xgboost': XGBClassifier(
                **config.MODEL_PARAMS['xgboost'],
                eval_metric='logloss'
            ),
            'gradient_boosting': GradientBoostingClassifier(
                **config.MODEL_PARAMS['gradient_boosting']
            ),
            'neural_network': MLPClassifier(
                **config.MODEL_PARAMS['neural_network']
            )
        }
        
        # Create voting ensemble with soft voting
        self.ensemble = VotingClassifier(
            estimators=[
                ('rf', self.models['random_forest']),
                ('xgb', self.models['xgboost']),
                ('gb', self.models['gradient_boosting']),
                ('nn', self.models['neural_network'])
            ],
            voting='soft'
        )
    
    def train(self, X, y, progress=None, task=None):
        """Train all models"""
        if self.ensemble is None:
            self.create_models()
        
        self.feature_names = list(X.columns)
        
        if progress is not None and task is not None:
            progress.update(task, advance=1, description="[cyan]Training Random Forest...")
        else:
            print("Training Random Forest...")
        
        # Train ensemble (trains all individual models)
        self.ensemble.fit(X.values, y.values)
        
        # Train individual models separately for feature importance
        model_names = {
            'xgboost': 'XGBoost',
            'gradient_boosting': 'Gradient Boosting',
            'neural_network': 'Neural Network'
        }
        for name, model in self.models.items():
            if name != 'random_forest':  # Already trained in ensemble
                display_name = model_names.get(name, name.replace('_', ' ').title())
                if progress is not None and task is not None:
                    progress.update(task, advance=1, description=f"[cyan]Training {display_name}...")
                else:
                    print(f"Training {display_name}...")
                model.fit(X.values, y.values)
        
        self.is_trained = True
        
        if progress is not None and task is not None:
            progress.update(task, completed=True, description="[green]All models trained")
        else:
            print("Training complete!")
    
    def predict(self, X):
        """Get ensemble prediction"""
        if not self.is_trained:
            raise ValueError("Models must be trained before prediction")
        
        return self.ensemble.predict(X.values)
    
    def predict_proba(self, X):
        """Get ensemble prediction probabilities"""
        if not self.is_trained:
            raise ValueError("Models must be trained before prediction")
        
        return self.ensemble.predict_proba(X.values)
    
    def get_individual_predictions(self, X):
        """Get predictions from each individual model"""
        if not self.is_trained:
            raise ValueError("Models must be trained before prediction")
        
        predictions = {}
        probabilities = {}
        
        # Get fitted models from the ensemble
        fitted_models = {}
        for name, estimator in self.ensemble.named_estimators_.items():
            # Map ensemble names to our model names
            if name == 'rf':
                fitted_models['random_forest'] = estimator
            elif name == 'xgb':
                fitted_models['xgboost'] = estimator
            elif name == 'gb':
                fitted_models['gradient_boosting'] = estimator
            elif name == 'nn':
                fitted_models['neural_network'] = estimator
        
        # Use fitted models from ensemble, fallback to self.models if not found
        for name, model in self.models.items():
            # Prefer fitted model from ensemble
            if name in fitted_models:
                model = fitted_models[name]
            
            try:
                pred = model.predict(X.values)
                proba = model.predict_proba(X.values)
                
                predictions[name] = pred[0] if len(pred) == 1 else pred
                probabilities[name] = proba[0] if len(proba) == 1 else proba
            except Exception as e:
                # If model not fitted, skip it
                print(f"Warning: {name} model not available for prediction: {e}")
                continue
        
        return predictions, probabilities
    
    def get_feature_importance(self):
        """Get feature importance from tree-based models"""
        if not self.is_trained:
            raise ValueError("Models must be trained before getting feature importance")
        
        importance = {}
        
        # Random Forest feature importance
        if hasattr(self.models['random_forest'], 'feature_importances_'):
            importance['random_forest'] = dict(zip(
                self.feature_names,
                self.models['random_forest'].feature_importances_
            ))
        
        # XGBoost feature importance
        if hasattr(self.models['xgboost'], 'feature_importances_'):
            importance['xgboost'] = dict(zip(
                self.feature_names,
                self.models['xgboost'].feature_importances_
            ))
        
        # Gradient Boosting feature importance
        if hasattr(self.models['gradient_boosting'], 'feature_importances_'):
            importance['gradient_boosting'] = dict(zip(
                self.feature_names,
                self.models['gradient_boosting'].feature_importances_
            ))
        
        # Average feature importance
        if importance:
            avg_importance = {}
            for feature in self.feature_names:
                values = [imp.get(feature, 0) for imp in importance.values()]
                avg_importance[feature] = np.mean(values) if values else 0
            importance['average'] = avg_importance
        
        return importance
    
    def save(self, filepath):
        """Save trained models"""
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        joblib.dump({
            'ensemble': self.ensemble,
            'models': self.models,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }, filepath)
        print(f"Models saved to {filepath}")
    
    def load(self, filepath):
        """Load trained models"""
        data = joblib.load(filepath)
        self.ensemble = data['ensemble']
        self.models = data['models']
        self.feature_names = data['feature_names']
        self.is_trained = data['is_trained']
        print(f"Models loaded from {filepath}")


if __name__ == "__main__":
    from data.preprocessor import NBADataPreprocessor
    from data.collector import NBADataCollector
    
    print("Testing ensemble model...")
    collector = NBADataCollector()
    games = collector.collect_historical_data(["2023-24"])
    
    preprocessor = NBADataPreprocessor()
    X, y = preprocessor.prepare_training_data(games)
    
    ensemble = NBAEnsemble()
    ensemble.train(X, y)
    
    # Test prediction
    test_pred = ensemble.predict_proba(X.head(1))
    print(f"Test prediction: {test_pred}")
    
    # Get feature importance
    importance = ensemble.get_feature_importance()
    print("\nTop 5 Features (Average):")
    sorted_features = sorted(importance['average'].items(), key=lambda x: x[1], reverse=True)
    for feature, score in sorted_features[:5]:
        print(f"  {feature}: {score:.4f}")

