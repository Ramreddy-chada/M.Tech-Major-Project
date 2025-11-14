"""
Text-based fake profile detection using NLP techniques.
"""

import re
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import pickle

from src.utils.logger import get_logger

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class TextDetector:
    """
    Text-based fake profile detector using various NLP techniques.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize text detector.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = get_logger("text_detector")
        self.model = None
        self.vectorizer = None
        self.stop_words = set(stopwords.words('english'))
        
        # Load model if available
        self._load_model()
    
    def _load_model(self):
        """Load pre-trained model if available."""
        model_path = self.config.get('model_path', 'models/text_detector.pkl')
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
                self.model = model_data['model']
                self.vectorizer = model_data['vectorizer']
            self.logger.info(f"Loaded text detection model from {model_path}")
        except FileNotFoundError:
            self.logger.warning(f"Model not found at {model_path}, using rule-based detection")
    
    def extract_features(self, text: str) -> Dict[str, float]:
        """
        Extract linguistic features from text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of extracted features
        """
        if not text or not isinstance(text, str):
            return self._get_default_features()
        
        # Clean text
        cleaned_text = self._clean_text(text)
        
        # Basic text statistics
        features = {
            'text_length': len(text),
            'word_count': len(text.split()),
            'avg_word_length': np.mean([len(word) for word in text.split()]) if text.split() else 0,
            'sentence_count': len(text.split('.')),
            'unique_words_ratio': len(set(text.lower().split())) / len(text.split()) if text.split() else 0
        }
        
        # Sentiment analysis
        blob = TextBlob(text)
        features['sentiment_polarity'] = blob.sentiment.polarity
        features['sentiment_subjectivity'] = blob.sentiment.subjectivity
        
        # Readability metrics
        features.update(self._calculate_readability(text))
        
        # Linguistic patterns
        features.update(self._detect_linguistic_patterns(text))
        
        # Content analysis
        features.update(self._analyze_content(text))
        
        return features
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\-\']', '', text)
        
        # Normalize whitespace
        text = ' '.join(text.split())
        
        return text
    
    def _calculate_readability(self, text: str) -> Dict[str, float]:
        """Calculate readability metrics."""
        sentences = text.split('.')
        words = text.split()
        syllables = self._count_syllables(text)
        
        if len(sentences) == 0 or len(words) == 0:
            return {
                'flesch_reading_ease': 0,
                'flesch_kincaid_grade': 0,
                'gunning_fog_index': 0
            }
        
        # Flesch Reading Ease
        flesch_ease = 206.835 - (1.015 * len(words) / len(sentences)) - (84.6 * syllables / len(words))
        
        # Flesch-Kincaid Grade Level
        flesch_grade = 0.39 * (len(words) / len(sentences)) + 11.8 * (syllables / len(words)) - 15.59
        
        # Gunning Fog Index
        complex_words = len([word for word in words if self._count_syllables(word) > 2])
        fog_index = 0.4 * ((len(words) / len(sentences)) + 100 * (complex_words / len(words)))
        
        return {
            'flesch_reading_ease': max(0, min(100, flesch_ease)),
            'flesch_kincaid_grade': max(0, flesch_grade),
            'gunning_fog_index': max(0, fog_index)
        }
    
    def _count_syllables(self, text: str) -> int:
        """Count syllables in text."""
        text = text.lower()
        count = 0
        vowels = "aeiouy"
        on_vowel = False
        
        for char in text:
            is_vowel = char in vowels
            if is_vowel and not on_vowel:
                count += 1
            on_vowel = is_vowel
        
        return count
    
    def _detect_linguistic_patterns(self, text: str) -> Dict[str, float]:
        """Detect suspicious linguistic patterns."""
        text_lower = text.lower()
        
        patterns = {
            'excessive_caps': len(re.findall(r'[A-Z]{3,}', text)) / max(1, len(text.split())),
            'excessive_punctuation': len(re.findall(r'[!]{2,}|[?]{2,}', text)) / max(1, len(text.split())),
            'repeated_words': self._count_repeated_words(text),
            'generic_phrases': self._count_generic_phrases(text_lower),
            'spam_indicators': self._count_spam_indicators(text_lower)
        }
        
        return patterns
    
    def _count_repeated_words(self, text: str) -> float:
        """Count repeated consecutive words."""
        words = text.split()
        if len(words) < 2:
            return 0
        
        repeated_count = 0
        for i in range(len(words) - 1):
            if words[i] == words[i + 1]:
                repeated_count += 1
        
        return repeated_count / max(1, len(words))
    
    def _count_generic_phrases(self, text: str) -> float:
        """Count generic/suspicious phrases."""
        generic_phrases = [
            'click here', 'buy now', 'free money', 'make money fast',
            'work from home', 'earn money', 'get rich quick', 'investment opportunity',
            'limited time', 'act now', 'don\'t miss out', 'once in a lifetime'
        ]
        
        count = 0
        for phrase in generic_phrases:
            count += text.count(phrase)
        
        return count / max(1, len(text.split()))
    
    def _count_spam_indicators(self, text: str) -> float:
        """Count spam indicators."""
        spam_words = [
            'urgent', 'exclusive', 'guaranteed', 'risk-free', 'no obligation',
            'limited offer', 'special promotion', 'amazing deal', 'incredible offer'
        ]
        
        count = 0
        for word in spam_words:
            count += text.count(word)
        
        return count / max(1, len(text.split()))
    
    def _analyze_content(self, text: str) -> Dict[str, float]:
        """Analyze content characteristics."""
        text_lower = text.lower()
        
        # Personal information indicators
        personal_info = len(re.findall(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', text))  # Phone numbers
        personal_info += len(re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text))  # Emails
        
        # Emotional language
        emotional_words = ['love', 'hate', 'amazing', 'terrible', 'wonderful', 'awful', 'fantastic', 'horrible']
        emotional_count = sum(text_lower.count(word) for word in emotional_words)
        
        return {
            'personal_info_density': personal_info / max(1, len(text.split())),
            'emotional_language_density': emotional_count / max(1, len(text.split())),
            'hashtag_density': text.count('#') / max(1, len(text.split())),
            'mention_density': text.count('@') / max(1, len(text.split()))
        }
    
    def _get_default_features(self) -> Dict[str, float]:
        """Get default feature values for empty/invalid text."""
        return {
            'text_length': 0,
            'word_count': 0,
            'avg_word_length': 0,
            'sentence_count': 0,
            'unique_words_ratio': 0,
            'sentiment_polarity': 0,
            'sentiment_subjectivity': 0,
            'flesch_reading_ease': 0,
            'flesch_kincaid_grade': 0,
            'gunning_fog_index': 0,
            'excessive_caps': 0,
            'excessive_punctuation': 0,
            'repeated_words': 0,
            'generic_phrases': 0,
            'spam_indicators': 0,
            'personal_info_density': 0,
            'emotional_language_density': 0,
            'hashtag_density': 0,
            'mention_density': 0
        }
    
    def detect_fake(self, profile_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect fake profile based on text analysis.
        
        Args:
            profile_data: Profile data containing text fields
            
        Returns:
            Detection results
        """
        self.logger.info("Starting text-based fake profile detection")
        
        # Extract text fields
        text_fields = {
            'bio': profile_data.get('bio', ''),
            'posts': profile_data.get('posts', []),
            'comments': profile_data.get('comments', []),
            'username': profile_data.get('username', '')
        }
        
        # Combine all text
        all_text = ' '.join([
            text_fields['bio'],
            ' '.join(text_fields['posts']),
            ' '.join(text_fields['comments']),
            text_fields['username']
        ])
        
        # Extract features
        features = self.extract_features(all_text)
        
        # Calculate fake probability
        fake_probability = self._calculate_fake_probability(features)
        
        # Generate risk factors
        risk_factors = self._identify_risk_factors(features)
        
        self.logger.info(f"Text analysis completed. Fake probability: {fake_probability:.3f}")
        
        return {
            'fake_probability': fake_probability,
            'features': features,
            'risk_factors': risk_factors,
            'confidence': self._calculate_confidence(features)
        }
    
    def _calculate_fake_probability(self, features: Dict[str, float]) -> float:
        """Calculate fake probability based on features."""
        if self.model is not None:
            # Use ML model if available
            feature_vector = self._prepare_feature_vector(features)
            return self.model.predict_proba([feature_vector])[0][1]
        else:
            # Rule-based scoring
            return self._rule_based_scoring(features)
    
    def _rule_based_scoring(self, features: Dict[str, float]) -> float:
        """Rule-based fake probability scoring."""
        score = 0.0
        
        # Text length indicators
        if features['text_length'] < 50:
            score += 0.2
        elif features['text_length'] > 1000:
            score += 0.1
        
        # Sentiment indicators
        if abs(features['sentiment_polarity']) > 0.8:
            score += 0.15
        
        # Readability indicators
        if features['flesch_reading_ease'] < 30:
            score += 0.1
        
        # Linguistic pattern indicators
        score += features['excessive_caps'] * 0.3
        score += features['excessive_punctuation'] * 0.2
        score += features['repeated_words'] * 0.25
        score += features['generic_phrases'] * 0.4
        score += features['spam_indicators'] * 0.35
        
        # Content indicators
        score += features['personal_info_density'] * 0.3
        score += features['emotional_language_density'] * 0.15
        
        return min(1.0, score)
    
    def _prepare_feature_vector(self, features: Dict[str, float]) -> List[float]:
        """Prepare feature vector for ML model."""
        feature_names = [
            'text_length', 'word_count', 'avg_word_length', 'sentence_count',
            'unique_words_ratio', 'sentiment_polarity', 'sentiment_subjectivity',
            'flesch_reading_ease', 'flesch_kincaid_grade', 'gunning_fog_index',
            'excessive_caps', 'excessive_punctuation', 'repeated_words',
            'generic_phrases', 'spam_indicators', 'personal_info_density',
            'emotional_language_density', 'hashtag_density', 'mention_density'
        ]
        
        return [features.get(name, 0.0) for name in feature_names]
    
    def _identify_risk_factors(self, features: Dict[str, float]) -> List[str]:
        """Identify risk factors based on features."""
        risk_factors = []
        
        if features['text_length'] < 50:
            risk_factors.append("Very short profile description")
        
        if features['excessive_caps'] > 0.1:
            risk_factors.append("Excessive use of capital letters")
        
        if features['excessive_punctuation'] > 0.05:
            risk_factors.append("Excessive punctuation")
        
        if features['repeated_words'] > 0.1:
            risk_factors.append("Repeated words detected")
        
        if features['generic_phrases'] > 0.02:
            risk_factors.append("Generic/suspicious phrases detected")
        
        if features['spam_indicators'] > 0.02:
            risk_factors.append("Spam indicators present")
        
        if features['personal_info_density'] > 0.01:
            risk_factors.append("Personal information sharing detected")
        
        if abs(features['sentiment_polarity']) > 0.8:
            risk_factors.append("Extreme sentiment detected")
        
        return risk_factors
    
    def _calculate_confidence(self, features: Dict[str, float]) -> float:
        """Calculate confidence in the detection result."""
        # Higher confidence for more extreme feature values
        confidence_factors = [
            abs(features['sentiment_polarity']),
            features['excessive_caps'],
            features['generic_phrases'],
            features['spam_indicators']
        ]
        
        return min(1.0, np.mean(confidence_factors) * 2) 