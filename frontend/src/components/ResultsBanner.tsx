import styles from './ResultsBanner.module.css';

interface Props {
  prediction: string;
  confidence: number;
}

export default function ResultsBanner({ prediction, confidence }: Props) {
  const variant =
    prediction === 'FAKE'
      ? styles.fake
      : prediction === 'REAL'
        ? styles.real
        : styles.unknown;

  if (prediction !== 'FAKE' && prediction !== 'REAL') {
    return (
      <div className={`${styles.banner} ${variant}`}>
        <span className={styles.label}>
          Prediction: {prediction}
        </span>
        <span className={styles.sub}>Could not determine.</span>
      </div>
    );
  }

  return (
    <div className={`${styles.banner} ${variant}`}>
      <span className={styles.label}>
        Prediction: {prediction}
      </span>
      <span className={styles.conf}>Confidence: {(confidence * 100).toFixed(1)}%</span>
      <div className={styles.barTrack}>
        <div
          className={styles.barFill}
          style={{ width: `${(confidence * 100).toFixed(1)}%` }}
        />
      </div>
    </div>
  );
}
