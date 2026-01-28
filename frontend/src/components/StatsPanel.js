import React from 'react';
import './StatsPanel.css';

function StatsPanel({ stats }) {
  if (!stats) {
    return (
      <div className="stats-panel">
        <h2>📊 System Stats</h2>
        <p className="loading">Loading stats...</p>
      </div>
    );
  }

  return (
    <div className="stats-panel">
      <h2>📊 System Stats</h2>
      
      <div className="stats-grid">
        {stats.extractor_stats && (
          <div className="stat-card">
            <h3>Extraction</h3>
            <div className="stat-item">
              <span className="stat-label">Frames Processed:</span>
              <span className="stat-value">{stats.extractor_stats.frames_processed}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Avg Processing:</span>
              <span className="stat-value">{stats.extractor_stats.avg_processing_time_ms}ms</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Est. FPS:</span>
              <span className="stat-value">{stats.extractor_stats.estimated_fps}</span>
            </div>
          </div>
        )}
        
        {stats.inference_stats && (
          <div className="stat-card">
            <h3>Inference</h3>
            <div className="stat-item">
              <span className="stat-label">Predictions:</span>
              <span className="stat-value">{stats.inference_stats.inference_count}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Avg Time:</span>
              <span className="stat-value">{stats.inference_stats.avg_inference_time_ms}ms</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Device:</span>
              <span className="stat-value">{stats.inference_stats.device}</span>
            </div>
          </div>
        )}
        
        {stats.camera_stats && Object.keys(stats.camera_stats).length > 0 && (
          <div className="stat-card">
            <h3>Camera</h3>
            {Object.entries(stats.camera_stats).map(([streamId, streamStats]) => (
              <div key={streamId}>
                <div className="stat-item">
                  <span className="stat-label">FPS:</span>
                  <span className="stat-value">{streamStats.actual_fps}</span>
                </div>
                <div className="stat-item">
                  <span className="stat-label">Frames:</span>
                  <span className="stat-value">{streamStats.frame_count}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export default StatsPanel;
