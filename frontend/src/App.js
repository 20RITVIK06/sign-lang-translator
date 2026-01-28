import React, { useState, useEffect, useRef } from 'react';
import './App.css';
import CameraView from './components/CameraView';
import PredictionDisplay from './components/PredictionDisplay';
import EmotionDisplay from './components/EmotionDisplay';

function App() {
  const [isConnected, setIsConnected] = useState(false);
  const [connectionStatus, setConnectionStatus] = useState('Connecting...');
  const [currentPrediction, setCurrentPrediction] = useState(null);
  const [predictionHistory, setPredictionHistory] = useState([]);
  const [sentence, setSentence] = useState('');

  
  const wsRef = useRef(null);
  const videoRef = useRef(null);
  const reconnectTimeoutRef = useRef(null);
  const isConnectingRef = useRef(false);

  // WebSocket connection with better management
  useEffect(() => {
    connectWebSocket();
    
    return () => {
      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current);
      }
      if (wsRef.current) {
        wsRef.current.close(1000); // Normal closure
      }
    };
  }, []);

  const connectWebSocket = () => {
    // Prevent multiple simultaneous connection attempts
    if (isConnectingRef.current) {
      console.log('Connection attempt already in progress');
      return;
    }

    // Clear any pending reconnection
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
    }

    // Close existing connection if any
    if (wsRef.current && wsRef.current.readyState !== WebSocket.CLOSED) {
      wsRef.current.close(1000);
    }

    isConnectingRef.current = true;
    setConnectionStatus('Connecting...');
    console.log('Attempting WebSocket connection...');
    
    try {
      const ws = new WebSocket('ws://localhost:8000/ws/stream');
      
      // Set a connection timeout
      const connectionTimeout = setTimeout(() => {
        if (ws.readyState === WebSocket.CONNECTING) {
          console.log('Connection timeout, closing...');
          ws.close();
          isConnectingRef.current = false;
          setConnectionStatus('Connection timeout');
          scheduleReconnect();
        }
      }, 10000); // 10 second timeout
      
      ws.onopen = () => {
        clearTimeout(connectionTimeout);
        isConnectingRef.current = false;
        console.log('WebSocket connected successfully');
        setIsConnected(true);
        setConnectionStatus('Connected');
      };
      
      ws.onmessage = (event) => {
        try {
          const message = JSON.parse(event.data);
          
          if (message.type === 'connected') {
            console.log('Backend confirmed connection:', message.message);
          } else if (message.type === 'prediction') {
            const prediction = message.data;
            setCurrentPrediction(prediction);
            
            // Add to history with very low threshold for all signs
            if (prediction.confidence > 0.03) {
              setPredictionHistory(prev => {
                const newHistory = [...prev, prediction];
                // Keep last 15 predictions for better demo experience
                return newHistory.slice(-15);
              });
              
              // Update sentence for any prediction above minimal threshold
              if (prediction.confidence > 0.12) {  // Slightly higher for sentence building
                updateSentence(prediction.sign);
              }
            }
          } else if (message.type === 'landmarks') {
            // Handle landmark data for real-time visual feedback
            setCurrentPrediction(prev => ({
              ...prev,
              landmarks: message.data,
              lastUpdate: Date.now()
            }));
          } else if (message.type === 'error') {
            console.error('Backend error:', message.message);
          }
        } catch (error) {
          console.error('Error parsing WebSocket message:', error);
        }
      };
      
      ws.onerror = (error) => {
        clearTimeout(connectionTimeout);
        isConnectingRef.current = false;
        console.error('WebSocket error:', error);
        setIsConnected(false);
        setConnectionStatus('Connection error');
      };
      
      ws.onclose = (event) => {
        clearTimeout(connectionTimeout);
        isConnectingRef.current = false;
        console.log('WebSocket disconnected, code:', event.code, 'reason:', event.reason);
        setIsConnected(false);
        
        if (event.code === 1000) {
          setConnectionStatus('Disconnected');
        } else {
          setConnectionStatus('Connection lost');
          scheduleReconnect();
        }
      };
      
      wsRef.current = ws;
      
    } catch (error) {
      isConnectingRef.current = false;
      console.error('Failed to create WebSocket:', error);
      setConnectionStatus('Connection failed');
      scheduleReconnect();
    }
  };

  const scheduleReconnect = () => {
    if (reconnectTimeoutRef.current) return; // Already scheduled
    
    console.log('Scheduling reconnection in 5 seconds...');
    setConnectionStatus('Reconnecting in 5s...');
    
    reconnectTimeoutRef.current = setTimeout(() => {
      reconnectTimeoutRef.current = null;
      connectWebSocket();
    }, 5000);
  };

  const updateSentence = (newSign) => {
    setSentence(prev => {
      // Exhibition-optimized sentence building
      const words = prev.split(' ').filter(w => w);
      const now = Date.now();
      
      // More responsive for demo - shorter delay between same signs
      if (words.length === 0 || 
          (words[words.length - 1] !== newSign) ||
          (now - (window.lastSignTime || 0) > 1500)) {  // Reduced from 2000ms to 1500ms
        
        // Don't repeat the same sign too quickly
        if (words[words.length - 1] !== newSign) {
          words.push(newSign);
          window.lastSignTime = now;
        }
      }
      
      // Limit sentence length for clean display
      return words.slice(-8).join(' ');
    });
  };

  const clearSentence = () => {
    setSentence('');
    setPredictionHistory([]);
  };



  return (
    <div className="App">
      <header className="App-header">
        <h1>🤖 AI Sign Language Translator</h1>
        <div className="connection-status">
          <span className={`status-indicator ${isConnected ? 'connected' : 'disconnected'}`}></span>
          <span>{connectionStatus}</span>
          {isConnected && <span style={{marginLeft: '10px'}}>🚀 LIVE</span>}
        </div>
      </header>

      <div className="main-content">
        <div className="camera-section">
          <div className="camera-container">
            <CameraView 
              videoRef={videoRef}
              isConnected={isConnected}
              wsRef={wsRef}
            />
          </div>
          
          <div className="prediction-container">
            <PredictionDisplay 
              prediction={currentPrediction}
              history={predictionHistory}
            />
          </div>
        </div>

        <div className="emotions-section">
          <EmotionDisplay sentence={sentence} onClear={clearSentence} />
        </div>
      </div>

      <footer className="App-footer">
        <p>🧠 Powered by AI • MediaPipe + PyTorch Transformer • Real-time Processing at 15 FPS</p>
      </footer>
    </div>
  );
}

export default App;
