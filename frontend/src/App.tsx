import { useCallback, useEffect, useState } from 'react';
import { checkHealth, predict, type PredictionResult } from './api/client';
import FileUploader, { type FileKind } from './components/FileUploader';
import FilePreview from './components/FilePreview';
import HealthStatus from './components/HealthStatus';
import ImageResults from './components/ImageResults';
import VideoResults from './components/VideoResults';
import AudioResults from './components/AudioResults';
import styles from './App.module.css';

export default function App() {
  const [apiAvailable, setApiAvailable] = useState<boolean | null>(null);
  const [modalities, setModalities] = useState<string[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [fileKind, setFileKind] = useState<FileKind | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    checkHealth()
      .then((h) => {
        setApiAvailable(true);
        setModalities(h.modalities ?? []);
      })
      .catch(() => setApiAvailable(false));
  }, []);

  const handleFileSelect = useCallback((f: File, kind: FileKind) => {
    setFile(f);
    setFileKind(kind);
    setResult(null);
    setError(null);
  }, []);

  const handleCameraCapture = useCallback((f: File) => {
    handleFileSelect(f, 'image');
  }, [handleFileSelect]);

  const handleAnalyze = useCallback(async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await predict(file);
      setResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Request failed');
    } finally {
      setLoading(false);
    }
  }, [file]);

  const handleReset = useCallback(() => {
    setFile(null);
    setFileKind(null);
    setResult(null);
    setError(null);
  }, []);

  const spinnerLabel =
    fileKind === 'video'
      ? 'Analyzing video (visual + audio + sync)... This may take a moment.'
      : fileKind === 'audio'
        ? 'Analyzing audio...'
        : 'Analyzing...';

  return (
    <div className={styles.wrapper}>
      <header className={styles.header}>
        <h1 className={styles.title}>DeepFake Detector</h1>
        <p className={styles.subtitle}>
          Upload an image, video, or audio file to check if it's{' '}
          <strong>real</strong> or <strong>AI-generated/manipulated</strong>.
        </p>
      </header>

      <HealthStatus available={apiAvailable} modalities={modalities} />

      <div className={styles.divider} />

      {!file && (
        <FileUploader onFileSelect={handleFileSelect} onCameraCapture={handleCameraCapture} disabled={loading} />
      )}

      {file && fileKind && (
        <div className={styles.fileSection}>
          <FilePreview file={file} kind={fileKind} />

          <div className={styles.actions}>
            <button
              className={styles.analyzeBtn}
              onClick={handleAnalyze}
              disabled={loading || !apiAvailable}
            >
              {loading ? spinnerLabel : 'Analyze'}
            </button>
            <button
              className={styles.resetBtn}
              onClick={handleReset}
              disabled={loading}
            >
              Choose another file
            </button>
          </div>
        </div>
      )}

      {error && (
        <div className={styles.error}>{error}</div>
      )}

      {result && (
        <div className={styles.results}>
          <div className={styles.divider} />
          {fileKind === 'audio' && <AudioResults result={result} />}
          {fileKind === 'video' && <VideoResults result={result} />}
          {fileKind === 'image' && <ImageResults result={result} />}
        </div>
      )}
    </div>
  );
}
