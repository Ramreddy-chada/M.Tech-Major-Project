"""
Multi-modal fusion for fake profile detection.
"""

import numpy as np
from typing import Dict, List, Any, Tuple

from text_analysis.text_detector import TextDetector
from image_analysis.image_detector import ImageDetector
from behavioral_analysis.behavioral_detector import BehavioralDetector
from utils.logger import get_logger

class MultiModalDetector:
    """
    Multi-modal fake profile detector that combines text, image, and behavioral analysis.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize multi-modal detector.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = get_logger("multimodal_detector")
        
        # Initialize individual detectors
        self.detectors = {}
        
        if config.get('text_analysis', {}).get('enabled', True):
            self.detectors['text'] = TextDetector(config['text_analysis'])
            self.logger.info("Text detector initialized")
        
        if config.get('image_analysis', {}).get('enabled', True):
            self.detectors['image'] = ImageDetector(config['image_analysis'])
            self.logger.info("Image detector initialized")
        
        if config.get('behavioral_analysis', {}).get('enabled', True):
            self.detectors['behavioral'] = BehavioralDetector(config['behavioral_analysis'])
            self.logger.info("Behavioral detector initialized")
        
        # Fusion configuration
        self.fusion_config = config.get('fusion', {})
        self.fusion_method = self.fusion_config.get('method', 'weighted_average')
        self.weights = self.fusion_config.get('weights', {})
        self.threshold = self.fusion_config.get('threshold', 0.7)
    
    def detect_fake_profile(self, profile_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect fake profile using all available modalities.
        
        Args:
            profile_data: Profile data containing all modalities
            
        Returns:
            Comprehensive detection results
        """
        self.logger.info("Starting multi-modal fake profile detection")
        
        results = {
            'profile_id': profile_data.get('id', 'Unknown'),
            'modality_scores': {},
            'modality_results': {},
            'risk_factors': [],
            'detection_timestamp': str(np.datetime64('now'))
        }
        
        # Run individual detectors
        for modality, detector in self.detectors.items():
            try:
                if modality == 'text':
                    modality_result = detector.detect_fake(profile_data)
                elif modality == 'image':
                    modality_result = detector.detect_fake(profile_data)
                elif modality == 'behavioral':
                    modality_result = detector.detect_fake(profile_data)
                else:
                    continue
                
                results['modality_scores'][modality] = modality_result['fake_probability']
                results['modality_results'][modality] = modality_result
                results['risk_factors'].extend(modality_result['risk_factors'])
                
                self.logger.info(f"{modality.capitalize()} analysis completed")
                
            except Exception as e:
                self.logger.error(f"Error in {modality} analysis: {e}")
                results['modality_scores'][modality] = 0.0
        
        # Perform fusion
        overall_score = self._fuse_modalities(results['modality_scores'])
        results['overall_score'] = overall_score
        
        # Determine classification
        results['classification'] = 'FAKE' if overall_score > self.threshold else 'REAL'
        
        # Calculate overall confidence
        results['confidence'] = self._calculate_overall_confidence(results)
        
        # Remove duplicates from risk factors
        results['risk_factors'] = list(set(results['risk_factors']))
        
        self.logger.info(f"Multi-modal detection completed. Overall score: {overall_score:.3f}")
        
        return results
    
    def _fuse_modalities(self, modality_scores: Dict[str, float]) -> float:
        """
        Fuse individual modality scores into overall score.
        
        Args:
            modality_scores: Dictionary of modality scores
            
        Returns:
            Fused overall score
        """
        if not modality_scores:
            return 0.0
        
        if self.fusion_method == 'weighted_average':
            return self._weighted_average_fusion(modality_scores)
        elif self.fusion_method == 'max':
            return max(modality_scores.values())
        elif self.fusion_method == 'min':
            return min(modality_scores.values())
        elif self.fusion_method == 'product':
            return np.prod(list(modality_scores.values()))
        else:
            # Default to weighted average
            return self._weighted_average_fusion(modality_scores)
    
    def _weighted_average_fusion(self, modality_scores: Dict[str, float]) -> float:
        """Perform weighted average fusion."""
        total_weight = 0.0
        weighted_sum = 0.0
        
        for modality, score in modality_scores.items():
            weight = self.weights.get(modality, 1.0)
            weighted_sum += score * weight
            total_weight += weight
        
        if total_weight == 0:
            return np.mean(list(modality_scores.values()))
        
        return weighted_sum / total_weight
    
    def _calculate_overall_confidence(self, results: Dict[str, Any]) -> float:
        """Calculate overall confidence based on individual modality confidences."""
        confidences = []
        
        for modality, modality_result in results['modality_results'].items():
            if 'confidence' in modality_result:
                confidences.append(modality_result['confidence'])
        
        if not confidences:
            return 0.5  # Default confidence
        
        # Weight confidence by modality importance
        weighted_confidences = []
        for modality, confidence in zip(results['modality_results'].keys(), confidences):
            weight = self.weights.get(modality, 1.0)
            weighted_confidences.append(confidence * weight)
        
        total_weight = sum(self.weights.get(modality, 1.0) for modality in results['modality_results'].keys())
        
        if total_weight == 0:
            return np.mean(confidences)
        
        return sum(weighted_confidences) / total_weight 