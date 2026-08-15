/**
 * Voice-clone page logic: auto-transcribe button + inject recorded blob on submit.
 */

(function () {
  const form = document.getElementById('cloneForm');
  const fileInput = document.getElementById('audio');
  const transcriptField = document.getElementById('transcript');
  const transcribeBtn = document.getElementById('transcribeBtn');
  const transcribeStatus = document.getElementById('transcribeStatus');

  if (!form) return;

  function currentAudioBlob() {
    if (fileInput && fileInput.files && fileInput.files.length > 0) {
      return { blob: fileInput.files[0], name: fileInput.files[0].name };
    }
    if (window.recordedAudioBlob) {
      return { blob: window.recordedAudioBlob, name: 'recording.wav' };
    }
    return null;
  }

  if (transcribeBtn) {
    transcribeBtn.addEventListener('click', async () => {
      const audio = currentAudioBlob();
      if (!audio) {
        alert('Please upload or record a reference audio clip first.');
        return;
      }
      transcribeBtn.disabled = true;
      transcribeStatus.textContent = 'Transcribing...';
      const fd = new FormData();
      fd.append('audio', audio.blob, audio.name);
      try {
        const resp = await fetch('/tts/transcribe', { method: 'POST', body: fd });
        if (!resp.ok) {
          const err = await resp.json().catch(() => null);
          throw new Error(err && err.detail ? err.detail : 'HTTP ' + resp.status);
        }
        const data = await resp.json();
        transcriptField.value = data.text;
        transcribeStatus.textContent = 'Done.';
      } catch (err) {
        transcribeStatus.textContent = 'Failed: ' + err.message;
      } finally {
        transcribeBtn.disabled = false;
      }
    });
  }

  form.addEventListener('submit', async (e) => {
    const hasFile = fileInput && fileInput.files && fileInput.files.length > 0;
    if (hasFile || !window.recordedAudioBlob) return;

    e.preventDefault();
    const formData = new FormData(form);
    formData.delete('audio');
    formData.append('audio', window.recordedAudioBlob, 'recording.wav');

    const submitter = e.submitter;
    if (submitter) submitter.disabled = true;

    try {
      const resp = await fetch(form.action, { method: 'POST', body: formData });
      if (resp.ok && resp.redirected) {
        window.location.href = resp.url;
      } else {
        const text = await resp.text();
        document.open();
        document.write(text);
        document.close();
      }
    } catch (err) {
      alert('Upload failed: ' + err.message);
      if (submitter) submitter.disabled = false;
    }
  });
})();
