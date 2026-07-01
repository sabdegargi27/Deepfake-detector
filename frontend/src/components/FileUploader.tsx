import { useCallback, useRef, useState, type DragEvent, type ChangeEvent } from 'react';
import CameraCapture from './CameraCapture';
import styles from './FileUploader.module.css';

const ACCEPTED_TYPES: Record<string, string[]> = {
  image: ['.jpg', '.jpeg', '.png', '.webp', '.bmp'],
  video: ['.mp4', '.avi', '.mov', '.mkv'],
  audio: ['.wav', '.mp3', '.flac', '.ogg', '.m4a'],
};

const ALL_EXTENSIONS = Object.values(ACCEPTED_TYPES).flat();
const ACCEPT_STRING = ALL_EXTENSIONS.join(',');

export type FileKind = 'image' | 'video' | 'audio';

export function classifyFile(file: File): FileKind | null {
  const ext = '.' + file.name.split('.').pop()?.toLowerCase();
  for (const [kind, exts] of Object.entries(ACCEPTED_TYPES)) {
    if (exts.includes(ext)) return kind as FileKind;
  }
  if (file.type.startsWith('image/')) return 'image';
  if (file.type.startsWith('video/')) return 'video';
  if (file.type.startsWith('audio/')) return 'audio';
  return null;
}

const hasCamera =
  typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia;

interface Props {
  onFileSelect: (file: File, kind: FileKind) => void;
  onCameraCapture?: (file: File) => void;
  disabled?: boolean;
}

export default function FileUploader({ onFileSelect, onCameraCapture, disabled }: Props) {
  const [dragOver, setDragOver] = useState(false);
  const [showCamera, setShowCamera] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(
    (file: File) => {
      const kind = classifyFile(file);
      if (!kind) {
        alert(`Unsupported file type. Supported: ${ALL_EXTENSIONS.join(', ')}`);
        return;
      }
      onFileSelect(file, kind);
    },
    [onFileSelect],
  );

  const onDrop = useCallback(
    (e: DragEvent) => {
      e.preventDefault();
      setDragOver(false);
      const file = e.dataTransfer.files[0];
      if (file) handleFile(file);
    },
    [handleFile],
  );

  const onDragOver = useCallback((e: DragEvent) => {
    e.preventDefault();
    setDragOver(true);
  }, []);

  const onDragLeave = useCallback(() => setDragOver(false), []);

  const onChange = useCallback(
    (e: ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (file) handleFile(file);
      e.target.value = '';
    },
    [handleFile],
  );

  return (
    <div
      className={`${styles.dropzone} ${dragOver ? styles.active : ''}`}
      onDrop={onDrop}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onClick={() => !disabled && inputRef.current?.click()}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click();
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPT_STRING}
        onChange={onChange}
        className={styles.hiddenInput}
        disabled={disabled}
      />
      <div className={styles.icon}>&#128194;</div>
      <p className={styles.primary}>
        Drag &amp; drop a file here, or click to browse
      </p>
      <p className={styles.secondary}>
        Images (JPG, PNG, WebP, BMP) &middot; Videos (MP4, AVI, MOV) &middot;
        Audio (WAV, MP3, FLAC, OGG)
      </p>

      {hasCamera && onCameraCapture && (
        <button
          type="button"
          className={styles.cameraBtn}
          disabled={disabled}
          onClick={(e) => {
            e.stopPropagation();
            setShowCamera(true);
          }}
        >
          &#128247; Use Camera
        </button>
      )}

      {showCamera && onCameraCapture && (
        <CameraCapture
          onCapture={(file) => {
            setShowCamera(false);
            onCameraCapture(file);
          }}
          onClose={() => setShowCamera(false)}
        />
      )}
    </div>
  );
}
