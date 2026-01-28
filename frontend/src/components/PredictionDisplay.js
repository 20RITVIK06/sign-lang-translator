import React from 'react';
import './PredictionDisplay.css';

function PredictionDisplay({ prediction, history }) {
  return (
    <div className="prediction-display">
      <div className="prediction-header">
        <h2>🎯 Current Prediction</h2>
      </div>
      
      {prediction ? (
        <div className="current-prediction">
          <div className="main-sign">
            <span className="sign-text">{prediction.sign}</span>
            <div className="confidence-bar">
              <div 
                className="confidence-fill"
                style={{ width: `${prediction.confidence * 100}%` }}
              />
            </div>
            <span className="confidence-text">
              {(prediction.confidence * 100).toFixed(1)}% confident
            </span>
          </div>
          
          {prediction.top5_predictions && (
            <div className="top5-predictions">
              <h3>Top 5 Predictions:</h3>
              <ul>
                {prediction.top5_predictions.map((pred, idx) => (
                  <li key={idx}>
                    <span className="rank">{idx + 1}.</span>
                    <span className="sign">{pred.sign}</span>
                    <span className="conf">{(pred.confidence * 100).toFixed(1)}%</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          
          <div className="prediction-meta">
            <span>Inference: {prediction.inference_time_ms}ms</span>
          </div>
        </div>
      ) : (
        <div className="no-prediction">
          <p>Waiting for sign detection...</p>
        </div>
      )}
      
      {history.length > 0 && (
        <div className="prediction-history">
          <h3>Recent Signs:</h3>
          <div className="history-items">
            {history.slice().reverse().map((pred, idx) => (
              <div key={idx} className="history-item">
                <span className="history-sign">{pred.sign}</span>
                <span className="history-conf">
                  {(pred.confidence * 100).toFixed(0)}%
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default PredictionDisplay;
