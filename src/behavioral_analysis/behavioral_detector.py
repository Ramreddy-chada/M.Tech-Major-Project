"""
Behavioral analysis for fake profile detection.
"""

import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Tuple
import re

from utils.logger import get_logger

class BehavioralDetector:
    """
    Behavioral-based fake profile detector using activity patterns.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize behavioral detector.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = get_logger("behavioral_detector")
        self.model = None
        
        # Load model if available
        self._load_model()
    
    def _load_model(self):
        """Load pre-trained model if available."""
        model_path = self.config.get('model_path', 'models/behavioral_detector.pkl')
        try:
            # For now, we'll use rule-based detection
            self.logger.info("Using rule-based behavioral detection")
        except FileNotFoundError:
            self.logger.warning(f"Model not found at {model_path}, using rule-based detection")
    
    def extract_features(self, activity_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Extract behavioral features from activity data.
        
        Args:
            activity_data: User activity data
            
        Returns:
            Dictionary of extracted features
        """
        if not activity_data:
            return self._get_default_features()
        
        features = {}
        
        # Activity frequency features
        features.update(self._analyze_activity_frequency(activity_data))
        
        # Temporal patterns
        features.update(self._analyze_temporal_patterns(activity_data))
        
        # Interaction patterns
        features.update(self._analyze_interaction_patterns(activity_data))
        
        # Account characteristics
        features.update(self._analyze_account_characteristics(activity_data))
        
        return features
    
    def _analyze_activity_frequency(self, activity_data: Dict[str, Any]) -> Dict[str, float]:
        """Analyze activity frequency patterns."""
        posts_per_day = activity_data.get('posts_per_day', 0)
        comments_per_day = activity_data.get('comments_per_day', 0)
        likes_per_day = activity_data.get('likes_per_day', 0)
        shares_per_day = activity_data.get('shares_per_day', 0)
        
        total_activity_per_day = posts_per_day + comments_per_day + likes_per_day + shares_per_day
        
        features = {
            'posts_per_day': posts_per_day,
            'comments_per_day': comments_per_day,
            'likes_per_day': likes_per_day,
            'shares_per_day': shares_per_day,
            'total_activity_per_day': total_activity_per_day,
            'activity_intensity': total_activity_per_day / 24.0,  # Activity per hour
            'post_comment_ratio': posts_per_day / max(1, comments_per_day),
            'engagement_rate': (likes_per_day + shares_per_day) / max(1, posts_per_day)
        }
        
        return features
    
    def _analyze_temporal_patterns(self, activity_data: Dict[str, Any]) -> Dict[str, float]:
        """Analyze temporal activity patterns."""
        account_age_days = activity_data.get('account_age_days', 1)
        last_active_days = activity_data.get('last_active_days', 0)
        
        # Activity consistency
        activity_history = activity_data.get('activity_history', [])
        if activity_history:
            activity_variance = np.var(activity_history) if len(activity_history) > 1 else 0
            activity_consistency = 1.0 / (1.0 + activity_variance)
        else:
            activity_consistency = 0.5
        
        features = {
            'account_age_days': account_age_days,
            'last_active_days': last_active_days,
            'activity_consistency': activity_consistency,
            'activity_frequency': len(activity_history) / max(1, account_age_days),
            'recent_activity': 1.0 if last_active_days <= 1 else 0.0
        }
        
        return features
    
    def _analyze_interaction_patterns(self, activity_data: Dict[str, Any]) -> Dict[str, float]:
        """Analyze interaction patterns."""
        followers_count = activity_data.get('followers_count', 0)
        following_count = activity_data.get('following_count', 0)
        friends_count = activity_data.get('friends_count', 0)
        
        # Network characteristics
        follower_following_ratio = followers_count / max(1, following_count)
        friends_followers_ratio = friends_count / max(1, followers_count)
        
        # Interaction patterns
        avg_response_time = activity_data.get('avg_response_time_hours', 24)
        response_consistency = activity_data.get('response_consistency', 0.5)
        
        features = {
            'followers_count': followers_count,
            'following_count': following_count,
            'friends_count': friends_count,
            'follower_following_ratio': follower_following_ratio,
            'friends_followers_ratio': friends_followers_ratio,
            'avg_response_time_hours': avg_response_time,
            'response_consistency': response_consistency,
            'network_density': friends_count / max(1, followers_count + following_count)
        }
        
        return features
    
    def _analyze_account_characteristics(self, activity_data: Dict[str, Any]) -> Dict[str, float]:
        """Analyze account characteristics."""
        account_age_days = activity_data.get('account_age_days', 1)
        profile_completeness = activity_data.get('profile_completeness', 0.5)
        verified_status = activity_data.get('verified_status', False)
        
        # Suspicious patterns
        rapid_following = activity_data.get('rapid_following', False)
        suspicious_activity = activity_data.get('suspicious_activity', False)
        
        features = {
            'account_age_days': account_age_days,
            'profile_completeness': profile_completeness,
            'verified_status': 1.0 if verified_status else 0.0,
            'rapid_following': 1.0 if rapid_following else 0.0,
            'suspicious_activity': 1.0 if suspicious_activity else 0.0,
            'account_maturity': min(1.0, account_age_days / 365.0)  # Years
        }
        
        return features
    
    def _get_default_features(self) -> Dict[str, float]:
        """Get default feature values for missing activity data."""
        return {
            'posts_per_day': 0,
            'comments_per_day': 0,
            'likes_per_day': 0,
            'shares_per_day': 0,
            'total_activity_per_day': 0,
            'activity_intensity': 0,
            'post_comment_ratio': 0,
            'engagement_rate': 0,
            'account_age_days': 1,
            'last_active_days': 0,
            'activity_consistency': 0,
            'activity_frequency': 0,
            'recent_activity': 0,
            'followers_count': 0,
            'following_count': 0,
            'friends_count': 0,
            'follower_following_ratio': 0,
            'friends_followers_ratio': 0,
            'avg_response_time_hours': 24,
            'response_consistency': 0,
            'network_density': 0,
            'profile_completeness': 0,
            'verified_status': 0,
            'rapid_following': 0,
            'suspicious_activity': 0,
            'account_maturity': 0
        }
    
    def detect_fake(self, profile_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect fake profile based on behavioral analysis.
        
        Args:
            profile_data: Profile data containing activity information
            
        Returns:
            Detection results
        """
        self.logger.info("Starting behavioral-based fake profile detection")
        
        # Extract activity data
        activity_data = profile_data.get('activity_data', {})
        
        # Extract features
        features = self.extract_features(activity_data)
        
        # Calculate fake probability
        fake_probability = self._calculate_fake_probability(features)
        
        # Generate risk factors
        risk_factors = self._identify_risk_factors(features)
        
        self.logger.info(f"Behavioral analysis completed. Fake probability: {fake_probability:.3f}")
        
        return {
            'fake_probability': fake_probability,
            'features': features,
            'risk_factors': risk_factors,
            'confidence': self._calculate_confidence(features)
        }
    
    def _calculate_fake_probability(self, features: Dict[str, float]) -> float:
        """Calculate fake probability based on features."""
        score = 0.0
        
        # Activity intensity indicators
        if features['total_activity_per_day'] > 50:
            score += 0.2  # Excessive activity
        
        if features['activity_intensity'] > 2.0:
            score += 0.15  # Very high activity per hour
        
        # Account age indicators
        if features['account_age_days'] < 7:
            score += 0.3  # Very new account
        
        if features['account_age_days'] < 30:
            score += 0.1  # New account
        
        # Network indicators
        if features['follower_following_ratio'] > 10:
            score += 0.2  # Suspicious follower ratio
        
        if features['friends_followers_ratio'] < 0.1:
            score += 0.15  # Very few friends compared to followers
        
        # Activity consistency
        if features['activity_consistency'] < 0.3:
            score += 0.1  # Inconsistent activity
        
        # Suspicious patterns
        if features['rapid_following']:
            score += 0.25
        
        if features['suspicious_activity']:
            score += 0.3
        
        return min(1.0, score)
    
    def _identify_risk_factors(self, features: Dict[str, float]) -> List[str]:
        """Identify risk factors based on features."""
        risk_factors = []
        
        if features['account_age_days'] < 7:
            risk_factors.append("Very new account (less than 7 days)")
        
        if features['total_activity_per_day'] > 50:
            risk_factors.append("Excessive daily activity")
        
        if features['follower_following_ratio'] > 10:
            risk_factors.append("Suspicious follower/following ratio")
        
        if features['friends_followers_ratio'] < 0.1:
            risk_factors.append("Very few friends compared to followers")
        
        if features['activity_consistency'] < 0.3:
            risk_factors.append("Inconsistent activity patterns")
        
        if features['rapid_following']:
            risk_factors.append("Rapid following behavior detected")
        
        if features['suspicious_activity']:
            risk_factors.append("Suspicious activity patterns detected")
        
        return risk_factors
    
    def _calculate_confidence(self, features: Dict[str, float]) -> float:
        """Calculate confidence in the detection result."""
        # Higher confidence for more extreme feature values
        confidence_factors = [
            features['account_age_days'] / 365.0,  # Account age
            features['activity_consistency'],
            features['total_activity_per_day'] / 100.0,  # Activity level
            features['follower_following_ratio'] / 20.0  # Network ratio
        ]
        
        return min(1.0, np.mean(confidence_factors) * 2) 