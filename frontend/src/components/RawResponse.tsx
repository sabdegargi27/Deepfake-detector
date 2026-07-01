import { useState } from 'react';
import type { PredictionResult } from '../api/client';
import styles from './RawResponse.module.css';

interface Props {
  result: PredictionResult;
}

export default function RawResponse({ result }: Props) {
  const [open, setOpen] = useState(false);

  const display = { ...result };
  if (display.gradcam_base64) {
    (display as Record<string, unknown>).gradcam_base64 = `[${display.gradcam_base64.length} chars]`;
  }

  return (
    <details className={styles.details} open={open} onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
      <summary className={styles.summary}>Raw API Response</summary>
      <pre className={styles.json}>{JSON.stringify(display, null, 2)}</pre>
    </details>
  );
}
