import { useCallback, useEffect, useRef, useState } from 'react';
import styles from './CameraCapture.module.css';

interface Props {
  onCapture: (file: File) => void;
  onClose: () => void;
}

export default function CameraCapture({ onCapture, onClose }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [ready, setReady] = useState(false);
  const [capturedUrl, setCapturedUrl] = useState<string | null>(null);
  const [capturedBlob, setCapturedBlob] = useState<Blob | null>(null);
  const [error, setError] = useState<string | null>(null);

  const stopStream = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
  }, []);

  const startCamera = useCallback(async () => {
    setError(null);
    setCapturedUrl(null);
    setCapturedBlob(null);
    setReady(false);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
    } catch (err) {
      const msg =
        err instanceof DOMException && err.name === 'NotAllowedError'
          ? 'Camera permission was denied. Please allow camera access and try again.'
          : 'Could not access camera. Make sure a camera is connected and no other app is using it.';
      setError(msg);
    }
  }, []);

  useEffect(() => {
    startCamera();
    return stopStream;
  }, [startCamera, stopStream]);

  const handleCapture = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      if (!blob) return;
      setCapturedBlob(blob);
      setCapturedUrl(URL.createObjectURL(blob));
      stopStream();
    }, 'image/png');
  }, [stopStream]);

  const handleRetake = useCallback(() => {
    if (capturedUrl) URL.revokeObjectURL(capturedUrl);
    setCapturedUrl(null);
    setCapturedBlob(null);
    startCamera();
  }, [capturedUrl, startCamera]);

  const handleUsePhoto = useCallback(() => {
    if (!capturedBlob) return;
    const file = new File([capturedBlob], 'camera-capture.png', { type: 'image/png' });
    onCapture(file);
  }, [capturedBlob, onCapture]);

  const handleClose = useCallback(() => {
    stopStream();
    if (capturedUrl) URL.revokeObjectURL(capturedUrl);
    onClose();
  }, [stopStream, capturedUrl, onClose]);

  return (
    <div className={styles.overlay} onClick={handleClose}>
      <div className={styles.modal} onClick={(e) => e.stopPropagation()}>
        <button className={styles.closeBtn} onClick={handleClose} aria-label="Close camera">
          &times;
        </button>

        <h2 className={styles.heading}>Take a Photo</h2>

        {error && <p className={styles.error}>{error}</p>}

        <div className={styles.viewfinder}>
          {!capturedUrl && (
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className={styles.video}
              onPlaying={() => setReady(true)}
            />
          )}
          {capturedUrl && (
            <img src={capturedUrl} alt="Captured" className={styles.preview} />
          )}
        </div>

        <canvas ref={canvasRef} className={styles.hiddenCanvas} />

        <div className={styles.actions}>
          {!capturedUrl && (
            <button
              className={styles.captureBtn}
              onClick={handleCapture}
              disabled={!ready}
            >
              Capture
            </button>
          )}
          {capturedUrl && (
            <>
              <button className={styles.retakeBtn} onClick={handleRetake}>
                Retake
              </button>
              <button className={styles.usePhotoBtn} onClick={handleUsePhoto}>
                Use Photo
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
