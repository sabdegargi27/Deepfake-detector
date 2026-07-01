import type { PredictionResult } from '../api/client';
import ResultsBanner from './ResultsBanner';
import RawResponse from './RawResponse';
import styles from './AudioResults.module.css';

interface Props {
  result: PredictionResult;
}

export default function AudioResults({ result }: Props) {
  const { prediction, confidence, num_segments, segment_scores } = result;

  if (prediction === 'NO_AUDIO') {
    return (
      <div className={styles.container}>
        <div className={styles.calloutWarn}>
          Could not extract audio or audio too short for analysis.
        </div>
        {result.error && <p className={styles.info}>{result.error}</p>}
      </div>
    );
  }

  const maxIdx =
    segment_scores && segment_scores.length > 0
      ? segment_scores.reduce((mi, v, i, a) => (v > a[mi] ? i : mi), 0)
      : -1;

  return (
    <div className={styles.container}>
      <ResultsBanner prediction={prediction} confidence={confidence} />

      {num_segments != null && (
        <p className={styles.meta}><strong>Audio segments analyzed:</strong> {num_segments}</p>
      )}

      {segment_scores && segment_scores.length > 1 && (
        <section>
          <h3>Per-Segment Analysis</h3>
          <p className={styles.chartLabel}>
            Score per 4-second audio segment (higher = more likely fake):
          </p>
          <div className={styles.chart}>
            {segment_scores.map((score, i) => (
              <div key={i} className={styles.barCol}>
                <span className={styles.barValue}>{(score * 100).toFixed(0)}%</span>
                <div className={styles.barTrack}>
                  <div
                    className={`${styles.barFill} ${score > 0.5 ? styles.barDanger : styles.barSafe}`}
                    style={{ height: `${(score * 100).toFixed(1)}%` }}
                  />
                </div>
                <span className={styles.barLabel}>Seg {i + 1}</span>
              </div>
            ))}
          </div>

          {maxIdx >= 0 && segment_scores[maxIdx] > 0.7 && (
            <div className={styles.calloutWarn}>
              Segment {maxIdx + 1} has the highest fake score ({(segment_scores[maxIdx] * 100).toFixed(1)}%).
              This may indicate a spliced or synthesized section.
            </div>
          )}
        </section>
      )}

      <section>
        <h3>How Audio Analysis Works</h3>
        <p className={styles.explainer}>
          The audio model analyzes voice characteristics to detect:
        </p>
        <ul className={styles.explainerList}>
          <li><strong>Text-to-Speech (TTS)</strong> — synthetic voices from AI systems</li>
          <li><strong>Voice Conversion (VC)</strong> — cloned voices mimicking a target speaker</li>
          <li><strong>Vocoder artifacts</strong> — subtle spectral patterns from neural vocoders</li>
          <li><strong>Splicing</strong> — segments from different recordings joined together</li>
        </ul>
      </section>

      <RawResponse result={result} />
    </div>
  );
}
