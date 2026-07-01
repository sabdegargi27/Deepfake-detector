import type { PredictionResult } from '../api/client';
import ResultsBanner from './ResultsBanner';
import GradCam from './GradCam';
import RawResponse from './RawResponse';
import styles from './VideoResults.module.css';

const MODALITY_META: Record<string, { label: string; desc: string }> = {
  visual: { label: 'Visual (Face)', desc: 'Face manipulation artifacts' },
  audio: { label: 'Audio (Voice)', desc: 'Voice synthesis / cloning' },
  av_sync: { label: 'AV-Sync (Lip)', desc: 'Lip-audio synchronization' },
};

interface Props {
  result: PredictionResult;
}

export default function VideoResults({ result }: Props) {
  const {
    prediction,
    confidence,
    modality_scores,
    audio_prediction,
    sync_prediction,
    gradcam_base64,
    num_frames_analyzed,
  } = result;

  return (
    <div className={styles.container}>
      <ResultsBanner prediction={prediction} confidence={confidence} />

      {modality_scores && Object.keys(modality_scores).length > 0 && (
        <section>
          <h3>Multi-Modal Analysis Breakdown</h3>
          <div className={styles.modalityGrid}>
            {Object.entries(modality_scores).map(([key, score]) => {
              const meta = MODALITY_META[key] ?? { label: key, desc: '' };
              const isFake = score > 0.5;
              return (
                <div
                  key={key}
                  className={`${styles.modalityCard} ${isFake ? styles.cardFake : styles.cardReal}`}
                >
                  <span className={styles.indicator}>{isFake ? '\u{1F534}' : '\u{1F7E2}'}</span>
                  <span className={styles.modLabel}>{meta.label}</span>
                  <span className={styles.modScore}>{(score * 100).toFixed(1)}%</span>
                  <span className={styles.modVerdict}>{isFake ? 'FAKE' : 'REAL'}</span>
                  <span className={styles.modDesc}>{meta.desc}</span>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {audio_prediction && (
        <div className={audio_prediction === 'FAKE' ? styles.calloutWarn : styles.calloutInfo}>
          {audio_prediction === 'FAKE'
            ? 'Audio track detected as potentially synthetic/cloned'
            : 'Audio track appears authentic'}
        </div>
      )}

      {sync_prediction && (
        <div className={sync_prediction === 'DESYNCED' ? styles.calloutWarn : styles.calloutInfo}>
          {sync_prediction === 'DESYNCED'
            ? 'Audio-visual synchronization mismatch detected'
            : 'Audio and lip movements appear synchronized'}
        </div>
      )}

      {gradcam_base64 && <GradCam base64={gradcam_base64} />}

      {num_frames_analyzed != null && (
        <p className={styles.meta}><strong>Frames analyzed:</strong> {num_frames_analyzed}</p>
      )}

      <RawResponse result={result} />
    </div>
  );
}
