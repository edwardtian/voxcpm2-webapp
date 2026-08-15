/**
 * TTS page logic:
 *  - mode radios toggle the control / transcript fields
 *  - "Auto-transcribe" sends the uploaded/recorded reference to /tts/transcribe
 *  - form submit injects the recorded blob when no file was chosen
 */

(function () {
  const form = document.getElementById('ttsForm');
  const textarea = document.getElementById('text');
  const controlGroup = document.getElementById('controlGroup');
  const transcriptGroup = document.getElementById('transcriptGroup');
  const controlField = document.getElementById('control');
  const transcriptField = document.getElementById('transcript');
  const fileInput = document.getElementById('reference_audio');
  const transcribeBtn = document.getElementById('transcribeBtn');
  const transcribeStatus = document.getElementById('transcribeStatus');
  const generateBtn = document.getElementById('generateBtn');

  if (!form) return;

  function currentMode() {
    const checked = form.querySelector('input[name="mode"]:checked');
    return checked ? checked.value : 'auto';
  }

  function updateModeUI() {
    const mode = currentMode();
    if (mode === 'ultimate') {
      if (controlField) controlField.disabled = true;
      controlGroup.classList.add('disabled');
      transcriptGroup.style.display = '';
    } else if (mode === 'design') {
      if (controlField) controlField.disabled = false;
      controlGroup.classList.remove('disabled');
      transcriptGroup.style.display = 'none';
    } else {
      if (controlField) controlField.disabled = false;
      controlGroup.classList.remove('disabled');
      transcriptGroup.style.display = '';
    }
  }

  form.querySelectorAll('input[name="mode"]').forEach((radio) => {
    radio.addEventListener('change', updateModeUI);
  });
  updateModeUI();

  // ---- transcription ------------------------------------------------------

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

  // ---- submit with recorded blob ------------------------------------------

  form.addEventListener('submit', async (e) => {
    const hasFile = fileInput && fileInput.files && fileInput.files.length > 0;
    if (hasFile || !window.recordedAudioBlob) return; // normal submission

    e.preventDefault();
    const formData = new FormData(form);
    formData.delete('reference_audio');
    formData.append('reference_audio', window.recordedAudioBlob, 'recording.wav');

    if (generateBtn) {
      generateBtn.disabled = true;
      const hint = document.getElementById('generateHint');
      if (hint) hint.textContent = 'Submitting to the generation queue...';
    }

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
      alert('Request failed: ' + err.message);
      if (generateBtn) generateBtn.disabled = false;
    }
  });

  if (form && !window.recordedAudioBlob) {
    // Restore the seed field hint.
    const seedField = document.getElementById('seed');
    if (seedField && !seedField.value) seedField.placeholder = 'random';
  }
})();
