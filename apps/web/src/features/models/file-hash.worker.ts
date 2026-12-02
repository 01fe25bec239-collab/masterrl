import { sha256File } from './file-hash';

self.addEventListener('message', ({ data: file }: MessageEvent<File>) => {
  void sha256File(file).then(
    (hash) => {
      self.postMessage({ hash });
    },
    () => {
      self.postMessage({ error: 'Could not read the selected file. Choose it again and retry.' });
    },
  );
});
