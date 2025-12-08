# Flask Backend API for Smart Traffic Management System
# This connects the ML models with the dashboard

from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import threading
import time
from datetime import datetime
import numpy as np

# Import our traffic management system
# from traffic_system import SmartTrafficManagementSystem (uncomment when you have the file)

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Global variables
traffic_system = None
is_monitoring = False

# =====================================================
# INITIALIZATION
# =====================================================

def initialize_system():
    """Initialize the traffic management system"""
    global traffic_system
    
    # API Keys
    MAPBOX_API_KEY = "pk.eyJ1Ijoic2FydmVzaDI0IiwiYSI6ImNtOHF0cDRtZzBvODkyaXM1ZXJnYzRhM3MifQ.LcyoDnr6d08N8i1YSSAUxQ"  # Changed from Google
    WEATHER_API_KEY = "d07809a683942f08bc3099640e936e1a"
    
    from traffic_system import SmartTrafficManagementSystem
    traffic_system = SmartTrafficManagementSystem(
        MAPBOX_API_KEY,  # Changed parameter
        WEATHER_API_KEY,
        model_type='lstm'
    )
    
    traffic_system.prediction_model.load_model("models/traffic_model")
    
    print("Traffic Management System initialized!")

# =====================================================
# API ENDPOINTS
# =====================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'system_ready': traffic_system is not None
    })

@app.route('/api/predict', methods=['POST'])
def predict_traffic():
    """Real-time traffic prediction endpoint"""
    try:
        data = request.json
        origin = data.get('origin')
        destination = data.get('destination')
        city = data.get('city')
        
        if not all([origin, destination, city]):
            return jsonify({'error': 'Missing required parameters'}), 400
        
        # Get predictions from the system
        # Uncomment when system is initialized
        routes, predictions = traffic_system.predict_real_time(origin, destination, city)
        
        avg_speed = None
        if routes:
            # km / (min/60) = km/h
            rt = routes[0].get('duration_traffic') or routes[0].get('currentTime')
            dist = routes[0].get('distance_km') or routes[0].get('distance')
            if rt and dist:
                avg_speed = round(dist / (rt/60.0), 1)

        result = {
            "origin": origin,
            "destination": destination,
            "timestamp": datetime.now().isoformat(),
            "routes": routes,                    # keep as-is (route_name, duration_traffic, etc.)
            "predictions": predictions,          # list of {time, congestion, confidence}
            "currentTraffic": (predictions[0]["congestion"] if predictions else None),
            "avgSpeed": avg_speed,
            "weather": traffic_system.collector.get_weather_data(city),
            "incidents": [],                      # ensure exists to avoid frontend errors
        }

        return jsonify(result)

        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/routes', methods=['POST'])
def get_route_recommendations():
    """Get optimized route recommendations"""
    try:
        data = request.json
        origin = data.get('origin')
        destination = data.get('destination')
        city = data.get('city')
        incidents = data.get('incidents', [])
        
        # Uncomment when system is initialized
        # recommendations = traffic_system.get_route_recommendations(
        #     origin, destination, city, incidents
        # )
        
        # Mock data
        recommendations = [
            {
                'route_name': 'Downtown Express',
                'distance_km': 22.1,
                'normal_time': 32,
                'current_time': 35,
                'predicted_congestion': 45,
                'optimization_score': 85,
                'time_savings': 7,
                'recommended': True
            },
            {
                'route_name': 'Coastal Route',
                'distance_km': 28.7,
                'normal_time': 35,
                'current_time': 38,
                'predicted_congestion': 35,
                'optimization_score': 82,
                'time_savings': 4,
                'recommended': True
            },
            {
                'route_name': 'I-95 Highway',
                'distance_km': 25.3,
                'normal_time': 28,
                'current_time': 42,
                'predicted_congestion': 75,
                'optimization_score': 55,
                'time_savings': 0,
                'recommended': False
            }
        ]
        
        return jsonify({'recommendations': recommendations})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/incidents', methods=['GET'])
def get_incidents():
    """Get active traffic incidents"""
    try:
        city = request.args.get('city', 'New York')
        
        # In production, fetch from real-time incident APIs
        incidents = [
            {
                'id': 1,
                'type': 'accident',
                'severity': 'High',
                'location': 'I-95 Exit 23',
                'impact': 'Major delays expected',
                'timestamp': datetime.now().isoformat(),
                'distance_km': 1.5
            },
            {
                'id': 2,
                'type': 'construction',
                'severity': 'Medium',
                'location': 'Main St & 5th Ave',
                'impact': 'Lane closure',
                'timestamp': datetime.now().isoformat(),
                'distance_km': 0.8
            }
        ]
        
        return jsonify({'incidents': incidents})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/weather', methods=['GET'])
def get_weather():
    """Get current weather data"""
    try:
        city = request.args.get('city', 'New York')
        
        # Uncomment when collector is initialized
        # weather = traffic_system.collector.get_weather_data(city)
        
        weather = {
            'temperature': 22,
            'humidity': 65,
            'pressure': 1013,
            'weather_condition': 'Clear',
            'weather_description': 'clear sky',
            'wind_speed': 3.5,
            'visibility': 10,
            'clouds': 20,
            'rain': 0,
            'snow': 0,
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(weather)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/train', methods=['POST'])
def train_model():
    """Train or retrain the model with new data"""
    try:
        data = request.json
        origin = data.get('origin')
        destination = data.get('destination')
        city = data.get('city')
        days = data.get('days', 30)
        epochs = data.get('epochs', 50)
        
        # Start training in background thread
        def train_background():
            global traffic_system
            # Uncomment when system is initialized
            # history = traffic_system.collect_and_train(
            #     origin, destination, city, days, epochs
            # )
            # traffic_system.save_system('models/traffic_model')
            socketio.emit('training_complete', {'status': 'success'})
        
        thread = threading.Thread(target=train_background)
        thread.start()
        
        return jsonify({
            'status': 'training_started',
            'message': 'Model training initiated in background'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/historical', methods=['GET'])
def get_historical_data():
    """Get historical traffic data for analysis"""
    try:
        route = request.args.get('route')
        days = int(request.args.get('days', 7))
        
        # Generate mock historical data
        historical = []
        for day in range(days):
            for hour in range(24):
                congestion = 30 + np.random.normal(0, 15)
                if hour in [8, 9, 17, 18, 19]:  # Rush hours
                    congestion += 30
                
                historical.append({
                    'timestamp': (datetime.now() - timedelta(days=day, hours=24-hour)).isoformat(),
                    'hour': hour,
                    'day': day,
                    'congestion': max(0, min(100, congestion)),
                    'speed': max(20, 80 - congestion * 0.6)
                })
        
        return jsonify({'historical_data': historical})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/analytics', methods=['GET'])
def get_analytics():
    """Get traffic analytics and statistics"""
    try:
        # Calculate analytics from historical data
        analytics = {
            'peak_hours': [8, 9, 17, 18, 19],
            'avg_congestion': 55,
            'total_routes_analyzed': 3,
            'prediction_accuracy': 87.5,
            'avg_time_saved': 12,
            'incidents_today': 5,
            'weather_impact_score': 40,
            'rush_hour_prediction': 85,
            'off_peak_prediction': 25
        }
        
        return jsonify(analytics)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# =====================================================
# WEBSOCKET EVENTS FOR REAL-TIME UPDATES
# =====================================================

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print('Client connected')
    emit('connection_response', {'status': 'connected'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print('Client disconnected')

@socketio.on('start_monitoring')
def start_monitoring(data):
    """Start real-time traffic monitoring"""
    global is_monitoring
    is_monitoring = True
    
    origin = data.get('origin')
    destination = data.get('destination')
    city = data.get('city')
    
    def monitor_traffic():
        while is_monitoring:
            try:
                # Get real-time updates
                # Uncomment when system is ready
                # routes, predictions = traffic_system.predict_real_time(
                #     origin, destination, city
                # )
                
                # Mock real-time data
                update = {
                    'timestamp': datetime.now().isoformat(),
                    'congestion': 75 + np.random.normal(0, 5),
                    'speed': 35 + np.random.normal(0, 3),
                    'incidents': np.random.randint(0, 3)
                }
                
                socketio.emit('traffic_update', update)
                time.sleep(30)  # Update every 30 seconds
                
            except Exception as e:
                print(f"Monitoring error: {e}")
                break
    
    thread = threading.Thread(target=monitor_traffic)
    thread.start()
    
    emit('monitoring_started', {'status': 'success'})

@socketio.on('stop_monitoring')
def stop_monitoring():
    """Stop real-time traffic monitoring"""
    global is_monitoring
    is_monitoring = False
    emit('monitoring_stopped', {'status': 'success'})

# =====================================================
# MAIN
# =====================================================

if __name__ == '__main__':
    print("=" * 60)
    print("SMART TRAFFIC MANAGEMENT SYSTEM - BACKEND API")
    print("=" * 60)
    
    # Initialize system
    initialize_system()
    
    print("\nAPI Endpoints:")
    print("  POST /api/predict - Get traffic predictions")
    print("  POST /api/routes - Get route recommendations")
    print("  GET  /api/incidents - Get active incidents")
    print("  GET  /api/weather - Get weather data")
    print("  POST /api/train - Train/retrain model")
    print("  GET  /api/historical - Get historical data")
    print("  GET  /api/analytics - Get analytics")
    print("\nWebSocket Events:")
    print("  start_monitoring - Start real-time updates")
    print("  stop_monitoring - Stop real-time updates")
    print("\nServer starting on http://localhost:5000")
    print("=" * 60)
    
    # Run server
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)