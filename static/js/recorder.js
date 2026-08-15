/**
 * Browser-side microphone recorder.
 * Records audio from the user's microphone, resamples it to 16 kHz mono,
 * exports it as a WAV blob and exposes it as window.recordedAudioBlob so the
 * page scripts can attach it to forms or send it for transcription.
 *
 * DOM ids: recordBtn, stopBtn, recordPreview, recordStatus, plus a file input
 * with id "audio" (voice page) or "reference_audio" (TTS page).
 */

(function () {
  const recordBtn = document.getElementById('recordBtn');
  const stopBtn = document.getElementById('stopBtn');
  const preview = document.getElementById('recordPreview');
  const status = document.getElementById('recordStatus');

  if (!recordBtn || !stopBtn) return;

  let mediaRecorder = null;
  let recordedChunks = [];
  let stream = null;

  window.recordedAudioBlob = null;

  const MIME_TYPE = (() => {
    const types = [
      'audio/webm;codecs=opus',
      'audio/webm',
      'audio/ogg;codecs=opus',
      'audio/ogg',
      'audio/mp4',
    ];
    for (const t of types) {
      if (MediaRecorder.isTypeSupported(t)) return t;
    }
    return '';
  })();

  recordBtn.addEventListener('click', async () => {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      alert('Could not access microphone: ' + err.message);
      return;
    }

    recordedChunks = [];
    window.recordedAudioBlob = null;

    mediaRecorder = new MediaRecorder(stream, MIME_TYPE ? { mimeType: MIME_TYPE } : {});
    mediaRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) recordedChunks.push(e.data);
    };
    mediaRecorder.onstop = async () => {
      const rawBlob = new Blob(recordedChunks, { type: MIME_TYPE || 'audio/webm' });
      const wavBlob = await convertToWav(rawBlob, 16000);
      window.recordedAudioBlob = wavBlob;

      if (preview) {
        preview.src = URL.createObjectURL(wavBlob);
        preview.style.display = 'block';
      }
      if (status) {
        status.textContent = 'Recorded ' + (wavBlob.size / 1024).toFixed(1) + ' KB WAV (16 kHz)';
      }

      stream.getTracks().forEach((track) => track.stop());
      document.dispatchEvent(new CustomEvent('recording-ready'));
    };

    mediaRecorder.start();
    recordBtn.disabled = true;
    stopBtn.disabled = false;
    if (status) status.textContent = 'Recording...';
  });

  stopBtn.addEventListener('click', () => {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
      mediaRecorder.stop();
    }
    recordBtn.disabled = false;
    stopBtn.disabled = true;
  });

  // -------------------------------------------------------------------------
  // WAV conversion helpers
  // -------------------------------------------------------------------------

  async function convertToWav(blob, targetSampleRate) {
    const arrayBuffer = await blob.arrayBuffer();
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const decoded = await audioCtx.decodeAudioData(arrayBuffer);

    const duration = decoded.duration;
    const offline = new OfflineAudioContext(1, Math.ceil(duration * targetSampleRate), targetSampleRate);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start(0);
    const rendered = await offline.startRendering();

    const samples = rendered.getChannelData(0);
    return encodeWav(samples, targetSampleRate);
  }

  function encodeWav(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    const writeString = (offset, str) => {
      for (let i = 0; i < str.length; i++) {
        view.setUint8(offset + i, str.charCodeAt(i));
      }
    };

    writeString(0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeString(8, 'WAVE');
    writeString(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true); // 16-bit
    writeString(36, 'data');
    view.setUint32(40, samples.length * 2, true);

    let offset = 44;
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }

    return new Blob([view], { type: 'audio/wav' });
  }
})();
