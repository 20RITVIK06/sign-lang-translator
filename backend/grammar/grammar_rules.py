"""
Grammar Rules - Phase 7

Rule-based grammar for sign language structure.
Handles ASL/sign language specific grammar patterns.
"""

from typing import List, Dict, Optional
from enum import Enum


class SignType(Enum):
    """Types of signs in sign language"""
    NOUN = "noun"
    VERB = "verb"
    ADJECTIVE = "adjective"
    PRONOUN = "pronoun"
    QUESTION = "question"
    NUMBER = "number"
    FINGERSPELL = "fingerspell"
    CLASSIFIER = "classifier"


class GrammarRules:
    """
    Grammar rules for sign language to text conversion.
    Handles ASL-specific grammar patterns.
    """
    
    # Common ASL grammar patterns
    QUESTION_WORDS = {"WHO", "WHAT", "WHERE", "WHEN", "WHY", "HOW"}
    PRONOUNS = {"I", "YOU", "HE", "SHE", "WE", "THEY", "ME"}
    TIME_SIGNS = {"NOW", "TODAY", "TOMORROW", "YESTERDAY", "FUTURE", "PAST"}
    
    # Word order transformations
    # ASL often uses: TIME + TOPIC + COMMENT structure
    # English uses: SUBJECT + VERB + OBJECT
    
    @staticmethod
    def is_question(signs: List[str]) -> bool:
        """Check if sequence is a question"""
        # Questions often have question words or raised eyebrows (not detectable here)
        return any(sign in GrammarRules.QUESTION_WORDS for sign in signs)
        
    @staticmethod
    def reorder_for_english(signs: List[str]) -> List[str]:
        """
        Reorder signs from ASL structure to English structure.
        
        ASL: TIME + TOPIC + COMMENT
        English: SUBJECT + VERB + OBJECT
        
        Args:
            signs: List of sign glosses
            
        Returns:
            Reordered signs
        """
        if len(signs) == 0:
            return signs
            
        reordered = signs.copy()
        
        # Move time signs to appropriate position
        time_indices = [
            i for i, sign in enumerate(signs)
            if sign in GrammarRules.TIME_SIGNS
        ]
        
        if time_indices:
            # In ASL, time comes first
            # In English, it can be at start or end
            # Keep at start for simplicity
            pass
            
        # Handle questions
        if GrammarRules.is_question(signs):
            # Move question word to front if not already there
            for i, sign in enumerate(signs):
                if sign in GrammarRules.QUESTION_WORDS and i > 0:
                    reordered.pop(i)
                    reordered.insert(0, sign)
                    break
                    
        return reordered
        
    @staticmethod
    def add_articles(signs: List[str]) -> List[str]:
        """
        Add articles (a, an, the) where appropriate.
        ASL doesn't use articles, but English does.
        
        Args:
            signs: List of sign glosses
            
        Returns:
            Signs with articles added
        """
        # Simple heuristic: add "the" before nouns
        # This is a simplified version
        result = []
        
        for i, sign in enumerate(signs):
            # Add article before certain signs
            if i > 0 and sign not in GrammarRules.PRONOUNS:
                # Check if previous sign is a verb (simplified)
                prev_sign = signs[i - 1]
                if prev_sign not in GrammarRules.PRONOUNS and prev_sign not in GrammarRules.QUESTION_WORDS:
                    # Could add article here, but keep simple for now
                    pass
                    
            result.append(sign)
            
        return result
        
    @staticmethod
    def add_verb_tense(signs: List[str]) -> List[str]:
        """
        Add verb tense markers.
        ASL uses time signs instead of verb conjugation.
        
        Args:
            signs: List of sign glosses
            
        Returns:
            Signs with tense markers
        """
        # Check for time context
        has_past = any(sign in ["YESTERDAY", "PAST", "FINISH"] for sign in signs)
        has_future = any(sign in ["TOMORROW", "FUTURE", "WILL"] for sign in signs)
        
        # This would require verb identification and conjugation
        # Simplified version just returns original
        return signs
        
    @staticmethod
    def expand_classifiers(signs: List[str]) -> List[str]:
        """
        Expand classifier signs into descriptive text.
        Classifiers in ASL represent objects/actions visually.
        
        Args:
            signs: List of sign glosses
            
        Returns:
            Expanded signs
        """
        # Classifier expansion would require context
        # Simplified version returns original
        return signs
        
    @staticmethod
    def apply_all_rules(signs: List[str]) -> List[str]:
        """
        Apply all grammar rules in sequence.
        
        Args:
            signs: List of sign glosses
            
        Returns:
            Grammatically transformed signs
        """
        # Apply transformations in order
        result = signs
        result = GrammarRules.reorder_for_english(result)
        result = GrammarRules.add_articles(result)
        result = GrammarRules.add_verb_tense(result)
        result = GrammarRules.expand_classifiers(result)
        
        return result
        
    @staticmethod
    def get_sign_metadata(sign: str) -> Dict:
        """
        Get metadata about a sign.
        
        Args:
            sign: Sign gloss
            
        Returns:
            Dictionary with sign metadata
        """
        metadata = {
            "sign": sign,
            "is_question": sign in GrammarRules.QUESTION_WORDS,
            "is_pronoun": sign in GrammarRules.PRONOUNS,
            "is_time": sign in GrammarRules.TIME_SIGNS,
            "type": None
        }
        
        # Determine type
        if metadata["is_question"]:
            metadata["type"] = SignType.QUESTION.value
        elif metadata["is_pronoun"]:
            metadata["type"] = SignType.PRONOUN.value
        elif metadata["is_time"]:
            metadata["type"] = "time"
        else:
            metadata["type"] = "unknown"
            
        return metadata
