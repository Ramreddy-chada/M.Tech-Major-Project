"""
Image-based fake profile detection using computer vision techniques.
"""

import cv2
import numpy as np
from PIL import Image
import os
from typing import Dict, List, Any, Tuple
from pathlib import Path

from utils.logger import get_logger

class ImageDetector:
    """
    Image-based fake profile detector using various computer vision techniques.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize image detector.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = get_logger("image_detector")
        self.model = None
        self.image_size = tuple(config.get('image_size', [224, 224]))
        
        # Load model if available
        self._load_model()
    
    def _load_model(self):
        """Load pre-trained model if available."""
        model_path = self.config.get('model_path', 'models/image_detector.h5')
        try:
            # For now, we'll use rule-based detection
            # In a real implementation, you would load a trained model here
            self.logger.info("Using rule-based image detection")
        except FileNotFoundError:
            self.logger.warning(f"Model not found at {model_path}, using rule-based detection")
    
    def extract_features(self, image_path: str) -> Dict[str, float]:
        """
        Extract visual features from image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary of extracted features
        """
        if not image_path or not os.path.exists(image_path):
            return self._get_default_features()
        
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return self._get_default_features()
            
            # Convert to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Basic image statistics
            features = {
                'image_width': image.shape[1],
                'image_height': image.shape[0],
                'aspect_ratio': image.shape[1] / image.shape[0],
                'total_pixels': image.shape[0] * image.shape[1]
            }
            
            # Color analysis
            features.update(self._analyze_colors(image_rgb))
            
            # Face detection
            features.update(self._detect_faces(image))
            
            # Image quality analysis
            features.update(self._analyze_image_quality(image))
            
            # Metadata analysis
            features.update(self._analyze_metadata(image_path))
            
            return features
            
        except Exception as e:
            self.logger.error(f"Error processing image {image_path}: {e}")
            return self._get_default_features()
    
    def _analyze_colors(self, image: np.ndarray) -> Dict[str, float]:
        """Analyze color characteristics."""
        # Convert to different color spaces
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Color statistics
        features = {
            'mean_brightness': np.mean(gray),
            'std_brightness': np.std(gray),
            'color_variety': len(np.unique(image.reshape(-1, 3), axis=0)),
            'saturation_mean': np.mean(hsv[:, :, 1]),
            'saturation_std': np.std(hsv[:, :, 1]),
            'hue_mean': np.mean(hsv[:, :, 0]),
            'hue_std': np.std(hsv[:, :, 0])
        }
        
        return features
    
    def _detect_faces(self, image: np.ndarray) -> Dict[str, float]:
        """Detect faces in the image."""
        # Load face detection cascade
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        features = {
            'face_count': len(faces),
            'face_area_ratio': 0.0,
            'multiple_faces': 1.0 if len(faces) > 1 else 0.0
        }
        
        if len(faces) > 0:
            # Calculate total face area
            total_face_area = sum(w * h for (x, y, w, h) in faces)
            image_area = image.shape[0] * image.shape[1]
            features['face_area_ratio'] = total_face_area / image_area
        
        return features
    
    def _analyze_image_quality(self, image: np.ndarray) -> Dict[str, float]:
        """Analyze image quality indicators."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Blur detection using Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Noise estimation
        noise_level = np.std(gray)
        
        # Edge density
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        features = {
            'blur_level': 1.0 / (1.0 + laplacian_var),  # Higher blur = lower variance
            'noise_level': noise_level / 255.0,
            'edge_density': edge_density,
            'contrast': np.std(gray) / 255.0
        }
        
        return features
    
    def _analyze_metadata(self, image_path: str) -> Dict[str, float]:
        """Analyze image metadata."""
        try:
            with Image.open(image_path) as img:
                # Check if image has EXIF data
                exif = img._getexif()
                
                features = {
                    'has_exif': 1.0 if exif else 0.0,
                    'format_standard': 1.0 if img.format in ['JPEG', 'PNG'] else 0.0,
                    'file_size_ratio': os.path.getsize(image_path) / (img.width * img.height)
                }
                
                return features
        except Exception:
            return {
                'has_exif': 0.0,
                'format_standard': 0.0,
                'file_size_ratio': 0.0
            }
    
    def _get_default_features(self) -> Dict[str, float]:
        """Get default feature values for missing/invalid images."""
        return {
            'image_width': 0,
            'image_height': 0,
            'aspect_ratio': 0,
            'total_pixels': 0,
            'mean_brightness': 0,
            'std_brightness': 0,
            'color_variety': 0,
            'saturation_mean': 0,
            'saturation_std': 0,
            'hue_mean': 0,
            'hue_std': 0,
            'face_count': 0,
            'face_area_ratio': 0,
            'multiple_faces': 0,
            'blur_level': 0,
            'noise_level': 0,
            'edge_density': 0,
            'contrast': 0,
            'has_exif': 0,
            'format_standard': 0,
            'file_size_ratio': 0
        }
    
    def detect_fake(self, profile_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect fake profile based on image analysis.
        
        Args:
            profile_data: Profile data containing image path
            
        Returns:
            Detection results
        """
        self.logger.info("Starting image-based fake profile detection")
        
        # Extract image path
        image_path = profile_data.get('profile_picture', '')
        
        # Extract features
        features = self.extract_features(image_path)
        
        # Calculate fake probability
        fake_probability = self._calculate_fake_probability(features)
        
        # Generate risk factors
        risk_factors = self._identify_risk_factors(features)
        
        self.logger.info(f"Image analysis completed. Fake probability: {fake_probability:.3f}")
        
        return {
            'fake_probability': fake_probability,
            'features': features,
            'risk_factors': risk_factors,
            'confidence': self._calculate_confidence(features)
        }
    
    def _calculate_fake_probability(self, features: Dict[str, float]) -> float:
        """Calculate fake probability based on features."""
        score = 0.0
        
        # Face-related indicators
        if features['face_count'] == 0:
            score += 0.3  # No face detected
        elif features['face_count'] > 1:
            score += 0.2  # Multiple faces
        
        # Image quality indicators
        if features['blur_level'] > 0.8:
            score += 0.15  # Very blurry image
        
        if features['noise_level'] > 0.3:
            score += 0.1  # High noise
        
        # Metadata indicators
        if features['has_exif'] == 0:
            score += 0.1  # No EXIF data
        
        if features['format_standard'] == 0:
            score += 0.05  # Non-standard format
        
        # Size indicators
        if features['total_pixels'] < 10000:
            score += 0.2  # Very small image
        
        return min(1.0, score)
    
    def _identify_risk_factors(self, features: Dict[str, float]) -> List[str]:
        """Identify risk factors based on features."""
        risk_factors = []
        
        if features['face_count'] == 0:
            risk_factors.append("No face detected in profile picture")
        
        if features['face_count'] > 1:
            risk_factors.append("Multiple faces detected in profile picture")
        
        if features['blur_level'] > 0.8:
            risk_factors.append("Very blurry profile picture")
        
        if features['noise_level'] > 0.3:
            risk_factors.append("High noise in profile picture")
        
        if features['has_exif'] == 0:
            risk_factors.append("No EXIF metadata in image")
        
        if features['total_pixels'] < 10000:
            risk_factors.append("Very low resolution profile picture")
        
        return risk_factors
    
    def _calculate_confidence(self, features: Dict[str, float]) -> float:
        """Calculate confidence in the detection result."""
        # Higher confidence for more extreme feature values
        confidence_factors = [
            features['face_count'] / 10.0,  # Normalize face count
            features['blur_level'],
            features['noise_level'],
            1.0 - features['has_exif']  # No EXIF is suspicious
        ]
        
        return min(1.0, np.mean(confidence_factors) * 2) 