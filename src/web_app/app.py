#!/usr/bin/env python3
"""
Web interface for Multi-Modal Fake Profile Detection System.
"""

import os
import sys
import json
import logging
from pathlib import Path
from datetime import datetime

# Fix the import path - add the project root to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'src'))

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

# Now import our modules
try:
    from fusion.multimodal_detector import MultiModalDetector
    from utils.config import get_default_config
    from utils.logger import setup_logger
    print("✓ All modules imported successfully")
except ImportError as e:
    print(f"✗ Import error: {e}")
    sys.exit(1)

app = Flask(__name__)
app.secret_key = 'fake_profile_detection_secret_key_2024'
CORS(app)

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Initialize detector
try:
    config = get_default_config()
    detector = MultiModalDetector(config)
    print("✓ Multi-modal detector initialized successfully")
except Exception as e:
    print(f"✗ Error initializing detector: {e}")
    detector = None

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect_fake_profile():
    """API endpoint for fake profile detection."""
    if detector is None:
        return jsonify({
            'success': False,
            'error': 'Detector not initialized'
        }), 500
    
    try:
        # Get form data
        profile_data = {
            'id': request.form.get('profile_id', 'unknown'),
            'username': request.form.get('username', ''),
            'bio': request.form.get('bio', ''),
            'posts': request.form.get('posts', '').split('\n') if request.form.get('posts') else [],
            'comments': request.form.get('comments', '').split('\n') if request.form.get('comments') else [],
            'profile_picture': '',
            'activity_data': {
                'posts_per_day': int(request.form.get('posts_per_day', 0)),
                'comments_per_day': int(request.form.get('comments_per_day', 0)),
                'likes_per_day': int(request.form.get('likes_per_day', 0)),
                'shares_per_day': int(request.form.get('shares_per_day', 0)),
                'account_age_days': int(request.form.get('account_age_days', 1)),
                'last_active_days': int(request.form.get('last_active_days', 0)),
                'followers_count': int(request.form.get('followers_count', 0)),
                'following_count': int(request.form.get('following_count', 0)),
                'friends_count': int(request.form.get('friends_count', 0)),
                'profile_completeness': float(request.form.get('profile_completeness', 0.5)),
                'verified_status': request.form.get('verified_status') == 'true',
                'rapid_following': request.form.get('rapid_following') == 'true',
                'suspicious_activity': request.form.get('suspicious_activity') == 'true',
                'activity_history': [int(x) for x in request.form.get('activity_history', '').split(',') if x.strip()],
                'avg_response_time_hours': float(request.form.get('avg_response_time_hours', 24)),
                'response_consistency': float(request.form.get('response_consistency', 0.5))
            }
        }
        
        # Handle profile picture upload
        if 'profile_picture' in request.files:
            file = request.files['profile_picture']
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                profile_data['profile_picture'] = filepath
        
        print(f"Processing profile: {profile_data['id']}")
        
        # Perform detection
        results = detector.detect_fake_profile(profile_data)
        
        # Add timestamp
        results['timestamp'] = datetime.now().isoformat()
        
        print(f"Detection completed. Score: {results.get('overall_score', 0):.3f}")
        
        return jsonify({
            'success': True,
            'results': results
        })
        
    except Exception as e:
        print(f"Error in detection: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/detect', methods=['POST'])
def api_detect():
    """REST API endpoint for programmatic access."""
    if detector is None:
        return jsonify({'error': 'Detector not initialized'}), 500
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        results = detector.detect_fake_profile(data)
        results['timestamp'] = datetime.now().isoformat()
        
        return jsonify(results)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/history')
def history():
    """Show detection history."""
    # In a real app, you'd store this in a database
    return render_template('history.html')

if __name__ == '__main__':
    print("🚀 Starting Fake Profile Detection Web Interface...")
    print(f"📁 Project root: {project_root}")
    print(f"🌐 Server will be available at: http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)