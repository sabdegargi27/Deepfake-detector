import styles from './GradCam.module.css';

interface Props {
  base64: string;
}

export default function GradCam({ base64 }: Props) {
  return (
    <section className={styles.section}>
      <h3>Grad-CAM Attention Map</h3>
      <p className={styles.subtitle}>
        The heatmap shows where the model focused its attention. Red/yellow = high influence on prediction.
      </p>
      <div className={styles.grid}>
        <div>
          <h4>Model Attention</h4>
          <img
            src={`data:image/png;base64,${base64}`}
            alt="Grad-CAM heatmap"
            className={styles.heatmap}
          />
        </div>
        <div>
          <h4>Interpretation Guide</h4>
          <ul className={styles.guide}>
            <li><strong>Red/yellow areas:</strong> High model attention</li>
            <li><strong>Blue/green areas:</strong> Low model attention</li>
            <li>Attention on faces: texture or feature artifacts</li>
            <li>Attention on boundaries: blending or splicing artifacts</li>
            <li>Attention on background: AI-generated scene artifacts</li>
          </ul>
        </div>
      </div>
    </section>
  );
}
