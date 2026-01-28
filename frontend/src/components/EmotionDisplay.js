import React from 'react';
import './EmotionDisplay.css';

function EmotionDisplay({ sentence, onClear }) {
  // Map ONLY the 5 trained signs to emotions with emojis
  const getEmotionFromSentence = (sentence) => {
    const words = sentence.toUpperCase().split(' ');
    const emotions = [];
    
    words.forEach(word => {
      // Only process the exact 5 trained signs
      switch(word) {
        case 'HELLO':
          emotions.push({ emoji: '👋', text: 'HELLO', color: '#4CAF50' });
          break;
        case 'LOVE':
          emotions.push({ emoji: '❤️', text: 'LOVE', color: '#E91E63' });
          break;
        case 'THANK':
        case 'YOU':
        case 'THANK_YOU':
          if (!emotions.some(e => e.text === 'THANK YOU')) {
            emotions.push({ emoji: '🙏', text: 'THANK YOU', color: '#FF9800' });
          }
          break;
        case 'PLEASE':
          emotions.push({ emoji: '🙏', text: 'PLEASE', color: '#2196F3' });
          break;
        case 'YES':
          emotions.push({ emoji: '✅', text: 'YES', color: '#4CAF50' });
          break;
        default:
          // Ignore any other words - only show trained signs
          break;
      }
    });
    
    return emotions;
  };

  const emotions = getEmotionFromSentence(sentence);

  return (
    <div className="emotion-display">
      <div className="emotion-header">
        <h2>🎭 Detected Emotions</h2>
        <button onClick={onClear} className="clear-emotions-btn">
          Clear All
        </button>
      </div>
      
      <div className="sentence-display">
        <div className="sentence-text">
          {sentence || "Perform signs to see emotions..."}
        </div>
      </div>
      
      <div className="emotions-grid">
        {emotions.length > 0 ? (
          emotions.map((emotion, index) => (
            <div 
              key={index} 
              className="emotion-card"
              style={{ borderColor: emotion.color }}
            >
              <div className="emotion-emoji">{emotion.emoji}</div>
              <div className="emotion-label" style={{ color: emotion.color }}>
                {emotion.text}
              </div>
            </div>
          ))
        ) : (
          <div className="no-emotions">
            <div className="waiting-emoji">🤖</div>
            <p>Waiting for sign language input...</p>
          </div>
        )}
      </div>
    </div>
  );
}

export default EmotionDisplay;