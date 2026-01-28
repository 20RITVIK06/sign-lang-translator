"""
Sign to Text Converter - Phase 7

Converts sequences of sign glosses into readable sentences.
"""

from typing import List, Dict, Optional
from .grammar_rules import GrammarRules


class SignToTextConverter:
    """
    Converts sign language glosses to natural language text.
    Applies grammar rules and optional language model refinement.
    """
    
    def __init__(
        self,
        use_llm: bool = False,
        llm_model: Optional[str] = None
    ):
        """
        Initialize converter.
        
        Args:
            use_llm: Whether to use LLM for text refinement
            llm_model: LLM model name (if use_llm=True)
        """
        self.use_llm = use_llm
        self.llm_model = llm_model
        self.grammar_rules = GrammarRules()
        
        # Sign to word mappings (can be expanded)
        self.sign_to_word = {
            "HELLO": "hello",
            "GOODBYE": "goodbye",
            "THANK-YOU": "thank you",
            "PLEASE": "please",
            "YES": "yes",
            "NO": "no",
            "I": "I",
            "YOU": "you",
            "LOVE": "love",
            "HELP": "help",
            "WANT": "want",
            "NEED": "need",
            "GO": "go",
            "COME": "come",
            "EAT": "eat",
            "DRINK": "drink",
            "SLEEP": "sleep",
            "WORK": "work",
            "HOME": "home",
            "SCHOOL": "school",
            "FRIEND": "friend",
            "FAMILY": "family",
            "HAPPY": "happy",
            "SAD": "sad",
            "GOOD": "good",
            "BAD": "bad",
            "BIG": "big",
            "SMALL": "small",
            "HOT": "hot",
            "COLD": "cold",
            "NOW": "now",
            "TODAY": "today",
            "TOMORROW": "tomorrow",
            "YESTERDAY": "yesterday",
            "WHO": "who",
            "WHAT": "what",
            "WHERE": "where",
            "WHEN": "when",
            "WHY": "why",
            "HOW": "how"
        }
        
    def convert_signs_to_text(
        self,
        signs: List[str],
        apply_grammar: bool = True
    ) -> str:
        """
        Convert sign glosses to text.
        
        Args:
            signs: List of sign glosses (e.g., ["I", "LOVE", "YOU"])
            apply_grammar: Whether to apply grammar rules
            
        Returns:
            Natural language text
        """
        if not signs:
            return ""
            
        # Apply grammar rules if requested
        if apply_grammar:
            signs = self.grammar_rules.apply_all_rules(signs)
            
        # Convert signs to words
        words = []
        for sign in signs:
            word = self.sign_to_word.get(sign, sign.lower())
            words.append(word)
            
        # Join into sentence
        sentence = " ".join(words)
        
        # Capitalize first letter
        if sentence:
            sentence = sentence[0].upper() + sentence[1:]
            
        # Add punctuation
        if self.grammar_rules.is_question(signs):
            sentence += "?"
        else:
            sentence += "."
            
        # Optionally refine with LLM
        if self.use_llm:
            sentence = self._refine_with_llm(sentence)
            
        return sentence
        
    def convert_sequence(
        self,
        predictions: List[Dict],
        confidence_threshold: float = 0.5,
        deduplicate: bool = True
    ) -> str:
        """
        Convert a sequence of predictions to text.
        
        Args:
            predictions: List of prediction dictionaries
            confidence_threshold: Minimum confidence to include
            deduplicate: Remove consecutive duplicates
            
        Returns:
            Converted text
        """
        # Filter by confidence
        signs = [
            pred["sign"]
            for pred in predictions
            if pred.get("confidence", 0) >= confidence_threshold
        ]
        
        # Deduplicate consecutive signs
        if deduplicate and signs:
            deduped = [signs[0]]
            for sign in signs[1:]:
                if sign != deduped[-1]:
                    deduped.append(sign)
            signs = deduped
            
        # Convert to text
        return self.convert_signs_to_text(signs)
        
    def _refine_with_llm(self, text: str) -> str:
        """
        Refine text using language model.
        
        Args:
            text: Input text
            
        Returns:
            Refined text
        """
        # Placeholder for LLM integration
        # Could use OpenAI API, local LLM, etc.
        # For now, just return original
        return text
        
    def add_sign_mapping(self, sign: str, word: str):
        """Add a new sign-to-word mapping"""
        self.sign_to_word[sign] = word
        
    def batch_convert(
        self,
        sign_sequences: List[List[str]]
    ) -> List[str]:
        """
        Convert multiple sign sequences to text.
        
        Args:
            sign_sequences: List of sign gloss sequences
            
        Returns:
            List of converted texts
        """
        return [
            self.convert_signs_to_text(signs)
            for signs in sign_sequences
        ]
        
    def get_supported_signs(self) -> List[str]:
        """Get list of supported sign glosses"""
        return list(self.sign_to_word.keys())
        
    def analyze_sequence(self, signs: List[str]) -> Dict:
        """
        Analyze a sign sequence and provide metadata.
        
        Args:
            signs: List of sign glosses
            
        Returns:
            Analysis dictionary
        """
        return {
            "num_signs": len(signs),
            "is_question": self.grammar_rules.is_question(signs),
            "has_time_reference": any(
                sign in self.grammar_rules.TIME_SIGNS
                for sign in signs
            ),
            "sign_types": [
                self.grammar_rules.get_sign_metadata(sign)
                for sign in signs
            ],
            "converted_text": self.convert_signs_to_text(signs)
        }
