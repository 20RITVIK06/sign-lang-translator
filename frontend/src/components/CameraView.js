import React, { useEffect, useRef, useCallback } from 'react';
import './CameraView.css';

function CameraView({ isConnected, wsRef }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const captureIntervalRef = useRef(null);
  const isCapturingRef = useRef(false);

  // Stable camera initialization
  useEffect(() => {
    let mounted = true;
    
    const initCamera = async () => {
      if (!mounted) return;
      
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: 640,
            height: 480,
            facingMode: 'user'
          }
        });
        
        if (mounted && videoRef.current) {
          videoRef.current.srcObject = stream;
          streamRef.current = stream;
          console.log('Camera initialized successfully');
        }
      } catch (error) {
        console.error('Error accessing camera:', error);
      }
    };

    initCamera();
    
    return () => {
      mounted = false;
      stopCamera();
    };
  }, []); // Only run once on mount

  // Stable frame capture function
  const startFrameCapture = useCallback(() => {
    if (isCapturingRef.current) {
      console.log('Frame capture already running');
      return;
    }

    if (!videoRef.current || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      console.log('Cannot start frame capture: prerequisites not met');
      return;
    }
    
    const canvas = canvasRef.current;
    if (!canvas) return;
    
    const ctx = canvas.getContext('2d');
    canvas.width = 640;
    canvas.height = 480;
    
    isCapturingRef.current = true;
    console.log('Starting frame capture at 15 FPS for real-time performance');
    
    const captureFrame = () => {
      // Check if we should continue
      if (!isCapturingRef.current) {
        return;
      }

      // Check if WebSocket is still connected
      if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
        console.log('WebSocket not ready, stopping capture');
        isCapturingRef.current = false;
        return;
      }

      // Check if video is ready
      if (!videoRef.current || videoRef.current.readyState < 2) {
        // Video not ready, try again later
        setTimeout(captureFrame, 200);
        return;
      }
      
      try {
        // Draw video frame to canvas
        ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
        
        // Convert to base64 JPEG with optimized quality for speed
        canvas.toBlob((blob) => {
          if (blob && isCapturingRef.current && wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
            const reader = new FileReader();
            reader.onload = () => {
              try {
                const base64 = reader.result.split(',')[1];
                
                // Send frame to backend
                wsRef.current.send(JSON.stringify({
                  type: 'frame',
                  data: base64,
                  timestamp: Date.now()
                }));
              } catch (error) {
                console.error('Error sending frame:', error);
              }
            };
            reader.readAsDataURL(blob);
          }
        }, 'image/jpeg', 0.5); // Lower quality for faster processing
        
        // Schedule next capture (15 FPS = ~67ms interval)
        if (isCapturingRef.current) {
          setTimeout(captureFrame, 67);
        }
      } catch (error) {
        console.error('Error capturing frame:', error);
        // Try again after a shorter delay for real-time performance
        if (isCapturingRef.current) {
          setTimeout(captureFrame, 100);
        }
      }
    };
    
    // Start the capture loop
    setTimeout(captureFrame, 200);
  }, []);

  // Effect to manage frame capture based on connection status
  useEffect(() => {
    if (isConnected && wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      // Small delay to ensure everything is ready
      const timer = setTimeout(() => {
        startFrameCapture();
      }, 1000);
      
      return () => clearTimeout(timer);
    } else {
      // Stop capture when disconnected
      isCapturingRef.current = false;
    }
  }, [isConnected, startFrameCapture]);



  const stopCamera = useCallback(() => {
    console.log('Stopping camera and frame capture');
    
    // Stop frame capture
    isCapturingRef.current = false;
    
    if (captureIntervalRef.current) {
      clearInterval(captureIntervalRef.current);
      captureIntervalRef.current = null;
    }

    // Stop camera stream
    if (streamRef.current) {
      const tracks = streamRef.current.getTracks();
      tracks.forEach(track => track.stop());
      streamRef.current = null;
    }
  }, []);

  return (
    <div className="camera-view">
      <div className="camera-header">
        <h2>📹 Camera Feed</h2>
        <span className="camera-status">
          {isConnected ? 'Active' : 'Inactive'}
        </span>
      </div>
      
      <div className="video-container">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className="video-feed"
        />
        <canvas
          ref={canvasRef}
          className="landmark-overlay"
        />
        
        {!isConnected && (
          <div className="video-overlay">
            <p>Connecting to camera...</p>
          </div>
        )}
      </div>
      

    </div>
  );
}

export default CameraView;
