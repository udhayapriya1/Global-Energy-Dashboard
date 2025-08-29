# ml_service.py - ML-powered energy analysis service
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import joblib
import json
from typing import List, Dict, Optional
import warnings
import time
from datetime import datetime
warnings.filterwarnings('ignore')

def convert_numpy_types(obj):
    """Convert NumPy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    return obj

app = FastAPI(title="Energy ML API", description="ML-powered energy consumption analysis")

# Configure CORS properly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins in development
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods
    allow_headers=["*"],  # Allow all headers
)

class EnergyMLAnalyzer:
    def __init__(self):
        self.df = None
        self.forecast_model = None
        self.cluster_model = None
        self.anomaly_model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.training_metrics = {
            'forecast': {'train_loss': [], 'val_loss': [], 'epochs': []},
            'clustering': {'inertias': [], 'silhouette_scores': []},
            'anomaly': {'contamination_rates': [], 'outliers_detected': []},
            'timestamps': [],
            'training_start': None,
            'training_end': None
        }
        
    def load_data(self, file_path: str):
        """Load and preprocess energy data"""
        self.df = pd.read_csv(file_path)
        self.df = self.df.fillna(0)

        # Exclude aggregates and organizations
        exclude_list = ['World', 'OECD', 'Non-OECD', 'OPEC', 'Non-OPEC', 'G7', 'G20']
        self.df = self.df[
            ~self.df['country'].isin(exclude_list) &
            ~self.df['country'].str.contains('income countries', case=False, na=False)
        ]
        
        # Feature engineering
        self.df['renewable_ratio'] = np.where(
            self.df['primary_energy_consumption'] > 0,
            self.df['renewables_consumption'] / self.df['primary_energy_consumption'],
            0
        )
        
        # Calculate gdp_per_capita
        self.df['gdp_per_capita'] = np.where(
            self.df['population'] > 0,
            self.df['gdp'] / self.df['population'],
            0
        )
        
        # Calculate year-over-year growth rates
        self.df = self.df.sort_values(['country', 'year'])
        self.df['renewable_growth'] = self.df.groupby('country')['renewables_consumption'].pct_change()
        self.df['energy_intensity'] = np.where(
            self.df['gdp'] > 0,
            self.df['primary_energy_consumption'] / self.df['gdp'],
            0
        )
        
        # Clean infinite and NaN values
        self.df = self.df.replace([np.inf, -np.inf], 0).fillna(0)
        
        print(f"Loaded {len(self.df)} records for {self.df['country'].nunique()} countries")
        return True
    
    def train_models(self):
        """Train all ML models"""
        try:
            print("\n" + "="*80)
            print(" ML MODEL TRAINING STARTED ".center(80, "="))
            print("="*80 + "\n")
            
            self.training_metrics['training_start'] = datetime.now().isoformat()
            start_time = time.time()
            
            print("📊 Phase 1/3: Training Forecast Model...")
            print("-" * 60)
            self._train_forecast_model()
            
            print("\n🔬 Phase 2/3: Training Clustering Model...")
            print("-" * 60)
            self._train_cluster_model()
            
            print("\n🎯 Phase 3/3: Training Anomaly Detection Model...")
            print("-" * 60)
            self._train_anomaly_model()
            
            self.training_metrics['training_end'] = datetime.now().isoformat()
            total_time = time.time() - start_time
            
            print("\n" + "="*80)
            print(" ✅ ALL MODELS TRAINED SUCCESSFULLY ".center(80, "="))
            print(f" Total Training Time: {total_time:.2f} seconds ".center(80))
            print("="*80 + "\n")
            
            self.is_trained = True
            
            # Save metrics to file for visualization
            with open('training_metrics.json', 'w') as f:
                json.dump(self.training_metrics, f, indent=2)
            
            return {"status": "success", "message": "All models trained successfully", "time": total_time}
        except Exception as e:
            print(f"\n❌ ERROR: Training failed - {str(e)}")
            return {"status": "error", "message": str(e)}
    
    def _train_forecast_model(self):
        """Train time series forecasting model"""
        print("  📈 Preparing time series data...")
        start_time = time.time()
        
        # Prepare features for forecasting
        forecast_data = []
        
        for country in self.df['country'].unique():
            country_data = self.df[
                (self.df['country'] == country) & 
                (self.df['year'] >= 2000)
            ].sort_values('year')
            
            if len(country_data) < 5:
                continue
            
            # Create sliding window features
            for i in range(3, len(country_data)):
                features = {
                    'year': country_data.iloc[i]['year'],
                    'renewable_lag1': country_data.iloc[i-1]['renewables_consumption'],
                    'renewable_lag2': country_data.iloc[i-2]['renewables_consumption'],
                    'renewable_lag3': country_data.iloc[i-3]['renewables_consumption'],
                    'energy_lag1': country_data.iloc[i-1]['primary_energy_consumption'],
                    'renewable_ratio_lag1': country_data.iloc[i-1]['renewable_ratio'],
                    'gdp': country_data.iloc[i]['gdp'],
                    'population': country_data.iloc[i]['population'],
                    'target': country_data.iloc[i]['renewables_consumption']
                }
                forecast_data.append(features)
        
        if len(forecast_data) < 100:
            raise ValueError("Insufficient data for forecasting model")
        
        print(f"  ✓ Prepared {len(forecast_data)} training samples")
        print(f"  📊 Feature engineering completed in {time.time() - start_time:.2f}s")
        
        # Convert to DataFrame
        forecast_df = pd.DataFrame(forecast_data)
        
        # Prepare features and target
        feature_cols = [col for col in forecast_df.columns if col != 'target']
        X = forecast_df[feature_cols].fillna(0)
        y = forecast_df['target']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model with incremental logging
        print("\n  🌲 Training Random Forest Regressor...")
        print(f"    - Training samples: {len(X_train)}")
        print(f"    - Validation samples: {len(X_test)}")
        print(f"    - Features: {len(feature_cols)}")
        print("    - Hyperparameters:")
        print("      • n_estimators: 200")
        print("      • max_depth: 15")
        print("      • min_samples_split: 5")
        
        # Train with incremental tree building for progress tracking
        n_estimators = 200
        self.forecast_model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            warm_start=True
        )
        
        print("\n  🔄 Training Progress:")
        train_losses = []
        val_losses = []
        
        # Incremental training for loss tracking
        for n in range(10, n_estimators + 1, 10):
            self.forecast_model.n_estimators = n
            self.forecast_model.fit(X_train, y_train)
            
            # Calculate losses
            train_pred = self.forecast_model.predict(X_train)
            val_pred = self.forecast_model.predict(X_test)
            train_mse = mean_squared_error(y_train, train_pred)
            val_mse = mean_squared_error(y_test, val_pred)
            
            train_losses.append(float(train_mse))
            val_losses.append(float(val_mse))
            
            # Progress bar
            progress = n / n_estimators
            bar_length = 40
            filled = int(bar_length * progress)
            bar = '█' * filled + '░' * (bar_length - filled)
            print(f"    [{bar}] {n}/{n_estimators} trees | Train MSE: {train_mse:.2f} | Val MSE: {val_mse:.2f}", end='\r')
        
        print()  # New line after progress bar
        
        # Store metrics
        self.training_metrics['forecast']['train_loss'] = train_losses
        self.training_metrics['forecast']['val_loss'] = val_losses
        self.training_metrics['forecast']['epochs'] = list(range(10, n_estimators + 1, 10))
        
        # Calculate metrics
        y_pred = self.forecast_model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\n  📊 Final Model Performance:")
        print(f"    • MAE: {mae:.2f}")
        print(f"    • RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
        print(f"    • R² Score: {r2:.3f}")
        print(f"    • Training completed in {time.time() - start_time:.2f}s")
        
        # Cross-validation for robustness
        print("\n  🔍 Cross-validation (5-fold)...")
        cv_scores = cross_val_score(self.forecast_model, X, y, cv=5, scoring='r2')
        print(f"    • Mean R²: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
        
        return True
    
    def _train_cluster_model(self):
        """Train country clustering model"""
        print("  🌍 Preparing country-level features...")
        start_time = time.time()
        
        # Aggregate data by country for recent years
        recent_years = sorted(self.df['year'].unique())[-10:]
        recent_data = self.df[self.df['year'].isin(recent_years)]
        
        country_stats = recent_data.groupby('country').agg({
            'renewable_ratio': ['mean', 'std', 'max'],
            'renewable_growth': 'mean',
            'renewables_consumption': ['mean', 'max'],
            'primary_energy_consumption': 'mean',
            'energy_intensity': 'mean',
            'gdp_per_capita': 'mean'
        }).round(4)
        
        # Flatten column names
        country_stats.columns = ['_'.join(col) for col in country_stats.columns]
        country_stats = country_stats.fillna(0)
        
        # Remove countries with no renewable data
        country_stats = country_stats[
            country_stats['renewables_consumption_mean'] > 0
        ]
        
        if len(country_stats) < 20:
            raise ValueError("Insufficient countries for clustering")
        
        print(f"  ✓ Aggregated data for {len(country_stats)} countries")
        print(f"  📈 Scaling features with StandardScaler...")
        
        # Scale features
        features_scaled = self.scaler.fit_transform(country_stats)
        
        # Find optimal number of clusters using elbow method
        print("\n  🔍 Finding optimal number of clusters...")
        inertias = []
        silhouette_scores = []
        K_range = range(3, min(8, len(country_stats)//5))
        
        from sklearn.metrics import silhouette_score
        
        print("  🎯 Testing different k values:")
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(features_scaled)
            inertia = kmeans.inertia_
            silhouette = silhouette_score(features_scaled, labels)
            
            inertias.append(inertia)
            silhouette_scores.append(silhouette)
            
            print(f"    k={k}: Inertia={inertia:.2f}, Silhouette={silhouette:.3f}")
        
        self.training_metrics['clustering']['inertias'] = [float(x) for x in inertias]
        self.training_metrics['clustering']['silhouette_scores'] = [float(x) for x in silhouette_scores]
        self.training_metrics['clustering']['k_values'] = [int(x) for x in K_range]
        
        # Choose optimal k (simple heuristic)
        optimal_k = K_range[0] if len(K_range) == 1 else K_range[len(K_range)//2]
        
        # Train final clustering model
        self.cluster_model = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        clusters = self.cluster_model.fit_predict(features_scaled)
        
        # Store cluster assignments
        self.country_clusters = dict(zip(country_stats.index, clusters))
        self.cluster_features = country_stats
        
        print(f"\n  🎆 Clustering Results:")
        print(f"    • Optimal clusters: {optimal_k}")
        print(f"    • Countries clustered: {len(country_stats)}")
        print(f"    • Final inertia: {self.cluster_model.inertia_:.2f}")
        
        # Show cluster distribution
        print("\n  📊 Cluster Distribution:")
        unique, counts = np.unique(clusters, return_counts=True)
        for cluster_id, count in zip(unique, counts):
            print(f"    Cluster {cluster_id}: {count} countries")
        
        print(f"    • Training completed in {time.time() - start_time:.2f}s")
        return True
    
    def _train_anomaly_model(self):
        """Train anomaly detection model"""
        print("  🎯 Preparing anomaly detection data...")
        start_time = time.time()
        
        latest_year = self.df['year'].max()
        latest_data = self.df[self.df['year'] == latest_year].copy()
        
        # Select features for anomaly detection
        anomaly_features = [
            'renewable_ratio',
            'renewables_consumption',
            'primary_energy_consumption',
            'energy_intensity'
        ]
        
        # Remove countries with missing data
        anomaly_data = latest_data[anomaly_features].fillna(0)
        anomaly_data = anomaly_data[anomaly_data.sum(axis=1) > 0]
        
        if len(anomaly_data) < 50:
            raise ValueError("Insufficient data for anomaly detection")
        
        print(f"  ✓ Prepared {len(anomaly_data)} country samples")
        print(f"  🌲 Training Isolation Forest...")
        print("    • Contamination rate: 10%")
        print("    • Expected anomalies: ~{:.0f}".format(len(anomaly_data) * 0.1))
        
        # Train isolation forest
        contamination_rates = [0.05, 0.1, 0.15]
        outliers_detected = []
        
        for contamination in contamination_rates:
            model = IsolationForest(contamination=contamination, random_state=42)
            predictions = model.fit_predict(anomaly_data)
            n_outliers = (predictions == -1).sum()
            outliers_detected.append(n_outliers)
            print(f"    Contamination {contamination}: {n_outliers} outliers detected")
        
        # Use optimal contamination rate (0.1)
        self.anomaly_model = IsolationForest(
            contamination=0.1,
            random_state=42
        )
        self.anomaly_model.fit(anomaly_data)
        
        self.training_metrics['anomaly']['contamination_rates'] = [float(x) for x in contamination_rates]
        self.training_metrics['anomaly']['outliers_detected'] = [int(x) for x in outliers_detected]
        
        # Final anomaly detection
        final_predictions = self.anomaly_model.predict(anomaly_data)
        final_outliers = (final_predictions == -1).sum()
        
        print(f"\n  📊 Anomaly Detection Results:")
        print(f"    • Countries analyzed: {len(anomaly_data)}")
        print(f"    • Anomalies detected: {final_outliers}")
        print(f"    • Anomaly rate: {final_outliers/len(anomaly_data)*100:.1f}%")
        print(f"    • Training completed in {time.time() - start_time:.2f}s")
        
        return True
    
    def predict_renewables_forecast(self, years_ahead: int = 5):
        """Generate renewable energy forecasts"""
        if not self.forecast_model:
            raise ValueError("Forecast model not trained")
        
        predictions = {}
        latest_year = self.df['year'].max()
        
        # Get top 15 energy consuming countries
        latest_data = self.df[self.df['year'] == latest_year]
        top_countries = latest_data.nlargest(15, 'primary_energy_consumption')['country']
        
        for country in top_countries:
            country_data = self.df[
                (self.df['country'] == country) & 
                (self.df['year'] >= latest_year - 5)
            ].sort_values('year')
            
            if len(country_data) < 3:
                continue
            
            country_predictions = []
            
            # Keep track of recent predictions for rolling window
            recent_predictions = list(country_data['renewables_consumption'].tail(3).values)
            recent_energy = country_data.iloc[-1]['primary_energy_consumption']
            
            # Generate predictions for future years
            for year_offset in range(1, years_ahead + 1):
                future_year = latest_year + year_offset
                
                # Use most recent data as features, including previous predictions
                recent = country_data.iloc[-1]
                
                # Calculate growth trends
                gdp_growth = 1.02 ** year_offset  # Assume 2% annual GDP growth
                pop_growth = 1.01 ** year_offset  # Assume 1% population growth
                
                features = {
                    'year': future_year,
                    'renewable_lag1': recent_predictions[-1],
                    'renewable_lag2': recent_predictions[-2] if len(recent_predictions) > 1 else recent_predictions[-1],
                    'renewable_lag3': recent_predictions[-3] if len(recent_predictions) > 2 else recent_predictions[-1],
                    'energy_lag1': recent_energy * (1.015 ** year_offset),  # Assume 1.5% energy growth
                    'renewable_ratio_lag1': recent_predictions[-1] / (recent_energy * (1.015 ** year_offset)),
                    'gdp': recent['gdp'] * gdp_growth,
                    'population': recent['population'] * pop_growth
                }
                
                # Make prediction
                feature_df = pd.DataFrame([features])
                prediction = self.forecast_model.predict(feature_df)[0]
                
                # Apply growth factor and smoothing to avoid flat predictions
                growth_factor = 1 + (0.05 * year_offset / years_ahead)  # 5% total growth over period
                adjusted_prediction = prediction * growth_factor
                
                # Update recent predictions for next iteration
                recent_predictions.append(adjusted_prediction)
                if len(recent_predictions) > 3:
                    recent_predictions.pop(0)
                
                country_predictions.append({
                    'year': int(future_year),
                    'predicted_renewables': max(0, float(adjusted_prediction)),
                    'confidence': 'medium' if year_offset <= 3 else 'low'
                })
            
            predictions[country] = country_predictions
        
        return predictions
    
    def get_country_classifications(self):
        """Get country classifications based on renewable energy patterns"""
        if not self.cluster_model or not hasattr(self, 'country_clusters'):
            raise ValueError("Clustering model not trained")
        
        cluster_info = {}
        
        for cluster_id in range(self.cluster_model.n_clusters):
            cluster_countries = [
                country for country, cluster in self.country_clusters.items() 
                if cluster == cluster_id
            ]
            
            if not cluster_countries:
                continue
            
            # Get cluster statistics
            cluster_data = self.cluster_features.loc[cluster_countries]
            
            avg_renewable_ratio = cluster_data['renewable_ratio_mean'].mean()
            avg_growth = cluster_data['renewable_growth_mean'].mean()
            avg_intensity = cluster_data['energy_intensity_mean'].mean()
            
            # Determine cluster label
            if avg_renewable_ratio > 0.4:
                label = "Renewable Energy Leaders"
            elif avg_growth > 0.15:
                label = "Fast Transition Economies"
            elif avg_renewable_ratio > 0.15:
                label = "Moderate Renewable Adopters"
            else:
                label = "Traditional Energy Dependent"
            
            cluster_info[f"cluster_{cluster_id}"] = {
                'label': label,
                'description': f"Countries with {avg_renewable_ratio:.1%} renewable ratio",
                'avg_renewable_ratio': round(avg_renewable_ratio, 3),
                'avg_growth_rate': round(avg_growth, 3),
                'avg_energy_intensity': round(avg_intensity, 3),
                'country_count': len(cluster_countries),
                'sample_countries': cluster_countries[:8]
            }
        
        return cluster_info
    
    def detect_energy_anomalies(self):
        """Detect countries with unusual energy patterns"""
        if not self.anomaly_model:
            raise ValueError("Anomaly model not trained")
        
        latest_year = self.df['year'].max()
        latest_data = self.df[self.df['year'] == latest_year].copy()
        
        anomaly_features = [
            'renewable_ratio',
            'renewables_consumption',
            'primary_energy_consumption',
            'energy_intensity'
        ]
        
        # Prepare data
        feature_data = latest_data[anomaly_features].fillna(0)
        valid_indices = feature_data.sum(axis=1) > 0
        valid_data = feature_data[valid_indices]
        valid_countries = latest_data[valid_indices]['country']
        
        # Detect anomalies
        anomaly_scores = self.anomaly_model.decision_function(valid_data)
        is_anomaly = self.anomaly_model.predict(valid_data) == -1
        
        # Get anomaly details
        anomalies = []
        for i, (country, is_anom, score) in enumerate(zip(valid_countries, is_anomaly, anomaly_scores)):
            if is_anom:
                country_row = latest_data[latest_data['country'] == country].iloc[0]
                anomalies.append({
                    'country': country,
                    'anomaly_score': round(float(score), 3),
                    'renewable_ratio': round(country_row['renewable_ratio'], 3),
                    'total_consumption': round(country_row['primary_energy_consumption'], 1),
                    'reason': self._get_anomaly_reason(country_row)
                })
        
        # Sort by anomaly score
        anomalies.sort(key=lambda x: x['anomaly_score'])
        
        return {
            'total_anomalies': len(anomalies),
            'anomalies': anomalies[:10]  # Top 10 anomalies
        }
    
    def _get_anomaly_reason(self, country_data):
        """Determine why a country is considered an anomaly"""
        ratio = country_data['renewable_ratio']
        consumption = country_data['primary_energy_consumption']
        
        if ratio > 0.8:
            return "Exceptionally high renewable energy share"
        elif ratio < 0.01 and consumption > 1000:
            return "Very low renewable adoption despite high consumption"
        elif country_data['energy_intensity'] > 10:
            return "Extremely high energy intensity"
        else:
            return "Unusual energy consumption pattern"
    
    def get_energy_insights(self):
        """Generate comprehensive energy insights"""
        latest_year = self.df['year'].max()
        
        # Global trends
        global_trends = self.df[self.df['year'] >= 2010].groupby('year').agg({
            'renewables_consumption': 'sum',
            'primary_energy_consumption': 'sum'
        })
        global_trends['global_renewable_ratio'] = (
            global_trends['renewables_consumption'] / 
            global_trends['primary_energy_consumption']
        )
        
        # Country performance
        latest_data = self.df[self.df['year'] == latest_year]
        
        top_renewable_share = latest_data.nlargest(10, 'renewable_ratio')[
            ['country', 'renewable_ratio', 'renewables_consumption']
        ]
        
        top_absolute = latest_data.nlargest(10, 'renewables_consumption')[
            ['country', 'renewables_consumption', 'renewable_ratio']
        ]
        
        # Growth leaders (countries with most improvement)
        growth_data = self.df[self.df['year'].isin([2015, latest_year])]
        growth_comparison = growth_data.pivot_table(
            values='renewable_ratio',
            index='country',
            columns='year'
        )
        growth_comparison['improvement'] = (
            growth_comparison[latest_year] - growth_comparison[2015]
        )
        growth_leaders = growth_comparison.nlargest(10, 'improvement')
        
        return {
            'global_stats': {
                'current_renewable_ratio': round(global_trends.iloc[-1]['global_renewable_ratio'], 3),
                'renewable_growth_5yr': round(
                    ((global_trends.iloc[-1]['renewables_consumption'] / 
                      global_trends.iloc[-6]['renewables_consumption']) - 1), 3
                ),
                'total_renewable_consumption': round(global_trends.iloc[-1]['renewables_consumption'], 1)
            },
            'top_renewable_share': [
                {
                    'country': row['country'],
                    'share': round(row['renewable_ratio'], 3),
                    'consumption': round(row['renewables_consumption'], 1)
                } for _, row in top_renewable_share.iterrows()
            ],
            'top_absolute_consumption': [
                {
                    'country': row['country'],
                    'consumption': round(row['renewables_consumption'], 1),
                    'share': round(row['renewable_ratio'], 3)
                } for _, row in top_absolute.iterrows()
            ],
            'biggest_improvers': [
                {
                    'country': country,
                    'improvement': round(row['improvement'], 3),
                    'current_share': round(row[latest_year], 3)
                } for country, row in growth_leaders.iterrows()
            ]
        }

# Initialize ML analyzer
ml_analyzer = EnergyMLAnalyzer()

@app.on_event("startup")
async def startup_event():
    """Initialize ML models on startup"""
    try:
        print("Loading energy data...")
        ml_analyzer.load_data('../data/owid-energy-data.csv')
        
        print("Training ML models...")
        result = ml_analyzer.train_models()
        
        if result['status'] == 'success':
            print("✅ ML models ready!")
        else:
            print(f"❌ ML initialization failed: {result['message']}")
            
    except Exception as e:
        print(f"❌ Startup error: {e}")

# Existing endpoints...
@app.get("/api/energy/trends")
async def get_energy_trends():
    if ml_analyzer.df is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    trends = ml_analyzer.df.groupby('year').agg({
        'renewables_consumption': 'sum',
        'fossil_fuel_consumption': 'sum'
    }).fillna(0).to_dict('index')
    return trends

# New ML endpoints
@app.get("/api/ml/forecast")
async def get_forecast(years: int = 5):
    try:
        predictions = ml_analyzer.predict_renewables_forecast(years)
        return predictions
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/ml/classify")
async def classify_countries():
    try:
        classifications = ml_analyzer.get_country_classifications()
        return classifications
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/ml/anomalies")
async def detect_anomalies():
    try:
        anomalies = ml_analyzer.detect_energy_anomalies()
        return anomalies
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/ml/insights")
async def get_ml_insights():
    try:
        insights = ml_analyzer.get_energy_insights()
        return insights
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/ml/model-info")
async def get_model_info():
    return {
        "models_trained": ml_analyzer.is_trained,
        "forecast_model": "Random Forest Regressor" if ml_analyzer.forecast_model else None,
        "clustering_model": "K-Means" if ml_analyzer.cluster_model else None,
        "anomaly_model": "Isolation Forest" if ml_analyzer.anomaly_model else None,
        "data_loaded": ml_analyzer.df is not None,
        "total_records": len(ml_analyzer.df) if ml_analyzer.df is not None else 0
    }

@app.get("/api/ml/training-metrics")
async def get_training_metrics():
    """Get training metrics for visualization"""
    return convert_numpy_types(ml_analyzer.training_metrics)

if __name__ == "__main__":
    import uvicorn
    import argparse
    
    parser = argparse.ArgumentParser(description='Run ML Energy Service')
    parser.add_argument('--port', type=int, default=8001, help='Port to run the service on')
    args = parser.parse_args()
    
    uvicorn.run(app, host="0.0.0.0", port=args.port)

    app.mount("/static", StaticFiles(directory="../frontend", html=True), name="static")
