import { useMemo } from 'react';
import type { FileKind } from './FileUploader';
import styles from './FilePreview.module.css';

interface Props {
  file: File;
  kind: FileKind;
}

export default function FilePreview({ file, kind }: Props) {
  const url = useMemo(() => URL.createObjectURL(file), [file]);

  return (
    <div className={styles.preview}>
      {kind === 'image' && (
        <img src={url} alt="Uploaded preview" className={styles.media} />
      )}
      {kind === 'video' && (
        <video src={url} controls className={styles.media} />
      )}
      {kind === 'audio' && (
        <audio src={url} controls className={styles.audio} />
      )}
      <p className={styles.filename}>{file.name}</p>
    </div>
  );
}
