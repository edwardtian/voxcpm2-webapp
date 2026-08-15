/**
 * Poll the generation job status and update the progress cards.
 * Redirects to the generation entry when the job completes.
 */

(function () {
  const jobId = window.JOB_ID;
  if (!jobId) return;

  const stateEl = document.getElementById('jobState');
  const elapsedEl = document.getElementById('jobElapsed');
  const positionEl = document.getElementById('jobPosition');
  const errorEl = document.getElementById('jobError');

  let finished = false;

  function fmtElapsed(seconds) {
    if (seconds < 60) return seconds + 's';
    const m = Math.floor(seconds / 60);
    const s = seconds % 60;
    return m + 'm ' + s + 's';
  }

  async function poll() {
    if (finished) return;
    try {
      const resp = await fetch('/tts/jobs/' + jobId + '/status');
      if (!resp.ok) {
        showError('Status check failed (HTTP ' + resp.status + ')');
        return;
      }
      const data = await resp.json();
      stateEl.textContent = data.state;
      elapsedEl.textContent = fmtElapsed(data.elapsed_seconds || 0);
      positionEl.textContent = (data.position === null || data.position === undefined)
        ? '—'
        : (data.position === 0 ? 'now' : String(data.position));

      if (data.state === 'done' && data.generation_id) {
        finished = true;
        window.location.href = '/generations#' + data.generation_id;
        return;
      }
      if (data.state === 'failed') {
        finished = true;
        showError('Generation failed: ' + (data.error || 'unknown error'));
      }
    } catch (err) {
      // transient network hiccup; keep polling
    }
  }

  function showError(message) {
    if (errorEl) {
      errorEl.style.display = 'block';
      errorEl.textContent = message;
    }
    if (stateEl) stateEl.textContent = 'failed';
  }

  poll();
  setInterval(poll, 2500);
})();
