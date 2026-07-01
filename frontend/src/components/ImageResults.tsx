import type { PredictionResult } from '../api/client';
import ResultsBanner from './ResultsBanner';
import GradCam from './GradCam';
import RawResponse from './RawResponse';
import styles from './ImageResults.module.css';

interface Props {
  result: PredictionResult;
}

export default function ImageResults({ result }: Props) {
  const { prediction, confidence, per_face_results, gradcam_base64, faces_analyzed } = result;

  return (
    <div className={styles.container}>
      <ResultsBanner prediction={prediction} confidence={confidence} />

      {per_face_results && per_face_results.length > 0 && (
        <section>
          <h3>Per-Face Analysis</h3>
          <div className={styles.faceGrid}>
            {per_face_results.map((f) => (
              <div
                key={f.face_id}
                className={`${styles.faceCard} ${f.prediction === 'FAKE' ? styles.cardFake : styles.cardReal}`}
              >
                <span className={styles.faceLabel}>Face {f.face_id}</span>
                <span className={styles.facePred}>{f.prediction}</span>
                <span className={styles.faceConf}>{(f.confidence * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        </section>
      )}

      {gradcam_base64 && <GradCam base64={gradcam_base64} />}

      {faces_analyzed != null && (
        <p className={styles.meta}><strong>Total faces analyzed:</strong> {faces_analyzed}</p>
      )}

      <RawResponse result={result} />
    </div>
  );
}
