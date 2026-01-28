import React from 'react';
import './SentenceOutput.css';

function SentenceOutput({ sentence, onClear }) {
  return (
    <div className="sentence-output">
      <div className="sentence-header">
        <h2>💬 Translated Sentence</h2>
        <button onClick={onClear} className="clear-button">
          Clear
        </button>
      </div>
      
      <div className="sentence-content">
        {sentence ? (
          <p className="sentence-text">{sentence}</p>
        ) : (
          <p className="sentence-placeholder">
            Your translated sentence will appear here...
          </p>
        )}
      </div>
      
      <div className="sentence-info">
        <span>Words: {sentence.split(' ').filter(w => w).length}</span>
      </div>
    </div>
  );
}

export default SentenceOutput;
