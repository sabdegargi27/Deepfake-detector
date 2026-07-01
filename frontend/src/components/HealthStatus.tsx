import styles from './HealthStatus.module.css';

interface Props {
  available: boolean | null;
  modalities: string[];
}

export default function HealthStatus({ available, modalities }: Props) {
  if (available === null) return null;

  if (!available) {
    return (
      <div className={styles.warning}>
        <strong>Backend API is not running.</strong> Start it with:
        <pre className={styles.pre}>
          uvicorn deepfake_detector.api.main:app --reload --port 8000
        </pre>
      </div>
    );
  }

  if (modalities.length > 0) {
    return (
      <p className={styles.caption}>
        Supported modalities: {modalities.join(', ')}
      </p>
    );
  }

  return null;
}
