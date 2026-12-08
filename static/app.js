const $ = id => document.getElementById(id);
const canvas = $('canvas'), ctx = canvas.getContext('2d');
let current = null, result = null, center = [0.5, 0.5], busy = false;
let detailStep = 0;
let firstFrameReference = null;
const pastFrames = [];
let framePrompt = '';
function resetDetails() {
  detailStep = 0;
  $('usedPrompt').textContent = '';
  $('promptDetails').open = false;
}
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
function draw() {
  document.body.classList.toggle('has-image', Boolean(current));
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const image = result?.[$('view').value] || current;
  if (image) ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
}
function loadImage(url) {
  return new Promise((resolve, reject) => {
    const im = new Image(); im.onload = () => resolve(im); im.onerror = () => reject(new Error('Cannot decode image')); im.src = url;
  });
}
function setBusy(value) {
  busy = value;
  document.querySelectorAll('input, textarea, select, button').forEach(el => el.disabled = value);
  updateNavigation();
}
function updateNavigation() {
  $('goBack').disabled = busy || pastFrames.length === 0;
  $('escapeWorld').disabled = busy || !current || $('backend').value !== 'pixeldistill';
}

$('goBack').onclick = async () => {
  if (busy || !pastFrames.length) return;
  const previous = pastFrames[pastFrames.length - 1];
  const foreground = result?.[$('view').value] || current;
  const parent = previous.result?.[previous.view] || previous.current;
  setBusy(true);
  try {
    await zoomOut(parent, foreground, previous.bounds);
    pastFrames.pop();
    ({current, result, firstFrameReference, detailStep, framePrompt} = previous);
    center = [0.5, 0.5];
    $('view').value = previous.view;
    $('usedPrompt').textContent = previous.prompt;
    $('status').textContent = previous.status;
    $('promptDetails').open = false;
  } finally {
    setBusy(false);
    draw();
  }
};
$('escapeWorld').onclick = () => generate(true);

$('upload').onchange = async e => {
  const file = e.target.files[0]; if (!file || busy) return;
  e.target.value = '';
  $('uploadError').textContent = '';
  setBusy(true);
  const url = URL.createObjectURL(file);
  try {
    const im = await loadImage(url), s = Math.min(im.width, im.height);
    const c = document.createElement('canvas'); c.width = c.height = 1024;
    c.getContext('2d').drawImage(im, (im.width-s)/2, (im.height-s)/2, s, s, 0, 0, 1024, 1024);
    const frame = await loadImage(c.toDataURL());
    let reference = null;
    if (s >= 1536) {
      c.width = c.height = 2048;
      c.getContext('2d', {alpha: false}).drawImage(im, (im.width-s)/2, (im.height-s)/2, s, s, 0, 0, 2048, 2048);
      const encoded = c.toDataURL('image/jpeg', 0.96);
      if (encoded.length <= 8_000_000) reference = encoded;
    }
    pastFrames.length = 0;
    framePrompt = '';
    current = frame; firstFrameReference = reference;
    result = null; center = [0.5,0.5]; resetDetails();
    $('view').value = 'image'; draw();
    $('status').textContent = 'Choose a region and zoom. First diffusion call downloads/loads the model.';
  } catch (e) {
    $(current ? 'status' : 'uploadError').textContent = e.message;
  } finally {
    URL.revokeObjectURL(url);
    setBusy(false);
  }
};
canvas.onpointerdown = e => {
  if (busy || !current) return;
  const rect = canvas.getBoundingClientRect();
  center = [clamp((e.clientX-rect.left)/rect.width,0,1), clamp((e.clientY-rect.top)/rect.height,0,1)];
  generate();
};
$('view').onchange = () => draw();
function cropBounds(size, center, zoomFactor) {
  const width = size / zoomFactor;
  const [left, top] = center.map(value =>
    clamp(Math.round(value * size) - width / 2, 0, size - width));
  return [left, top, left + width, top + width];
}

function findEscapeSpot(source, zoomFactor) {
  const size = 64;
  const sample = document.createElement('canvas');
  sample.width = sample.height = size;
  const context = sample.getContext('2d');
  context.drawImage(source, 0, 0, size, size);
  const pixels = context.getImageData(0, 0, size, size).data;
  const centers = [0.5, 0.25, 0.75];
  let best;
  for (const y of centers) {
    for (const x of centers) {
      const [left, top, right, bottom] = cropBounds(size, [x, y], zoomFactor);
      const color = [0, 0, 0];
      let contrast = 0;
      for (let row = top; row < bottom; row++) {
        for (let col = left; col < right; col++) {
          const index = 4 * (row * size + col);
          for (let channel = 0; channel < 3; channel++) {
            const value = pixels[index + channel];
            color[channel] += value;
            if (col + 1 < right) contrast += Math.abs(value - pixels[index + 4 + channel]);
            if (row + 1 < bottom) contrast += Math.abs(value - pixels[index + 4 * size + channel]);
          }
        }
      }
      if (!best || contrast > best.contrast) best = {center: [x, y], contrast, color};
    }
  }
  const count = (size / zoomFactor) ** 2;
  const palette = [
    ['charcoal gray', [45, 45, 48]], ['pearl gray', [200, 200, 200]],
    ['earthy brown', [120, 82, 55]], ['sandstone beige', [205, 176, 127]],
    ['moss green', [90, 120, 65]], ['slate blue', [70, 106, 150]],
    ['muted violet', [130, 90, 145]], ['rust red', [170, 70, 55]]
  ];
  const distance = rgb => rgb.reduce((sum, value, i) => sum + (value - best.color[i] / count) ** 2, 0);
  const [color] = palette.reduce((closest, entry) => distance(entry[1]) < distance(closest[1]) ? entry : closest);
  const terrain = best.contrast / count > 36
    ? 'intricate branching terrain and sharp ridges'
    : 'broad flowing terrain and softly layered contours';
  return {center: best.center, color, terrain};
}

const ease = t => t * t * (3 - 2 * t);

function renderZoomFrame(source, [left, top, right], progress, image, opacity = 0, sharp = null, sharpOpacity = 0) {
  const size = canvas.width;
  const width = right - left;
  const span = size * (width / size) ** progress;
  const travel = (size - span) / (size - width);
  const viewLeft = left * travel;
  const viewTop = top * travel;
  ctx.clearRect(0, 0, size, size);
  ctx.drawImage(source, viewLeft, viewTop, span, span, 0, 0, size, size);
  if (image && opacity > 0) {
    const scale = size / span;
    ctx.globalAlpha = opacity;
    ctx.drawImage(image, (left - viewLeft) * scale, (top - viewTop) * scale,
      width * scale, width * scale);
    if (sharp && sharpOpacity > 0) {
      // Fade from the soft-edged reveal to the unblended result as it fills the view.
      ctx.globalAlpha = opacity * sharpOpacity;
      ctx.drawImage(sharp, (left - viewLeft) * scale, (top - viewTop) * scale,
        width * scale, width * scale);
    }
    ctx.globalAlpha = 1;
  }
}

function zoomOut(parent, foreground, bounds) {
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const duration = 1000;
  let lastFrame;
  let elapsed = 0;
  return new Promise(resolve => {
    function frame(now) {
      elapsed += Math.min(now - (lastFrame ?? now), 50);
      lastFrame = now;
      const t = clamp(elapsed / duration, 0, 1);
      const travel = ease(t);
      const opacity = 1 - ease(clamp(t / 0.8, 0, 1));
      renderZoomFrame(parent, bounds, 1 - travel, foreground, opacity);
      if (t < 1) requestAnimationFrame(frame);
      else resolve();
    }
    requestAnimationFrame(frame);
  });
}

function previewZoom(source, center, zoomFactor) {
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const size = canvas.width;
  const previewBounds = cropBounds(size, center, zoomFactor);
  const previewDuration = 6000;
  const previewLimit = 0.85;
  const minimumRevealDuration = 1200;
  const extraTravelDuration = 1100;
  let frame;
  let progress = 0;
  let velocity = 0;
  let lastPreviewFrame;
  let previewElapsed = 0;
  function preview(now) {
    previewElapsed += Math.min(now - (lastPreviewFrame ?? now), 50);
    lastPreviewFrame = now;
    const elapsed = clamp(previewElapsed / previewDuration, 0, 1);
    // Move toward the crop while inference runs, leaving room for the reveal.
    progress = previewLimit * (1 - (1 - elapsed) ** 3);
    velocity = 3 * previewLimit * (1 - elapsed) ** 2 / previewDuration;
    renderZoomFrame(source, previewBounds, progress);
    if (elapsed < 1) frame = requestAnimationFrame(preview);
  }

  if (!reducedMotion) frame = requestAnimationFrame(preview);
  const cancel = () => cancelAnimationFrame(frame);
  return {
    cancel,
    finish(image, bounds, sharp = null) {
      if (reducedMotion) return;
      cancel();
      const from = progress;
      const duration = minimumRevealDuration + extraTravelDuration * (1 - from);
      // Continue at the preview's speed, then ease to a stop at the target.
      const tangent = velocity * duration;
      let lastRevealFrame;
      let revealElapsed = 0;
      return new Promise(resolve => {
        function reveal(now) {
          // Keep the blend visible across dropped frames or iframe throttling.
          revealElapsed += Math.min(now - (lastRevealFrame ?? now), 50);
          lastRevealFrame = now;
          const t = clamp(revealElapsed / duration, 0, 1);
          const blend = ease(t);
          progress = from + (1 - from) * blend + tangent * t * (1 - t) ** 2;
          const sharpOpacity = ease(clamp((t - 0.7) / 0.3, 0, 1));
          renderZoomFrame(source, bounds, progress, image, blend, sharp, sharpOpacity);
          if (t < 1) frame = requestAnimationFrame(reveal);
          else resolve();
        }
        frame = requestAnimationFrame(reveal);
      });
    }
  };
}
async function requestDetail(body) {
  const start = performance.now();
  const controller = new AbortController();
  let timer;
  async function showStage() {
    try {
      const response = await fetch('api/director/status', {cache: 'no-store', signal: controller.signal});
      const {stage} = await response.json();
      if (stage && !controller.signal.aborted) {
        const seconds = Math.floor((performance.now() - start) / 1000);
        $('status').textContent = `${stage} · ${seconds}s elapsed`;
      }
    } catch {
      // The main request reports generation errors even when status polling fails.
    } finally {
      if (!controller.signal.aborted) timer = setTimeout(showStage, 3000);
    }
  }
  timer = setTimeout(showStage, 1000);
  try {
    return await fetch('api/director', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
    });
  } finally {
    controller.abort();
    clearTimeout(timer);
  }
}
async function generate(escaping = false) {
  if (!current || busy || (escaping && $('backend').value !== 'pixeldistill')) return;
  const clickedAt = performance.now();
  const source = current;
  const previous = {current, result, firstFrameReference, detailStep, framePrompt,
    prompt: $('usedPrompt').textContent, status: $('status').textContent, view: $('view').value};
  let qwenElapsed = 0;
  let nextDetail = null;
  const payload = {image:firstFrameReference || source.src, center:center, zoom_factor:Number($('zoomFactor').value), prompt:$('prompt').value,
    backend:$('backend').value, refinement_steps:Number($('refinementSteps').value),
    seed:Number($('seed').value), sharpen:Number($('sharpen').value), feather:Number($('feather').value)};
  setBusy(true); $('view').value = 'image';
  $('status').textContent = 'Generating… (first model load can take several minutes)';
  let zoom;
  try {
    const spot = escaping ? findEscapeSpot(source, payload.zoom_factor) : null;
    if (spot) payload.center = spot.center;
    zoom = previewZoom(source, payload.center, payload.zoom_factor);
    if ($('evolvePrompt').checked && payload.backend !== 'upscale') {
      $('status').textContent = escaping ? 'Imagining a wider world…' : 'Reading the selected crop…';
      const qwenStarted = performance.now();
      const directorResponse = await requestDetail({
        image: payload.image,
        center: payload.center, zoom_factor: payload.zoom_factor,
        mode: escaping ? 'escape' : 'zoom',
        previous_prompt: framePrompt,
        step: detailStep + 1, variation: $('variation').value
      });
      const directed = await directorResponse.json();
      if (!directorResponse.ok) throw new Error(typeof directed.detail === 'string' ? directed.detail : JSON.stringify(directed.detail));
      qwenElapsed = (performance.now() - qwenStarted) / 1000;
      nextDetail = directed; payload.prompt = directed.prompt;
    }
    if (escaping && !nextDetail) {
      payload.prompt = [`An expansive otherworldly landscape in ${spot.color}, with ${spot.terrain}, a dramatic foreground, and distant landmarks beyond a clear horizon.`,
        payload.prompt.trim()].filter(Boolean).join(' ').slice(0, 2000);
    }
    $('status').textContent = escaping ? 'Generating a wider world…' : 'Generating the image…';
    const body = escaping ? {prompt: payload.prompt, seed: payload.seed} : payload;
    const response = await fetch(escaping ? 'api/escape' : 'api/zoom', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
    const [image, raw, baseline] = await Promise.all(
      (escaping ? [data.image] : [data.image, data.raw, data.baseline]).map(loadImage)
    );
    const readyAt = performance.now();
    const bounds = escaping ? cropBounds(canvas.width, payload.center, payload.zoom_factor) : data.crop;
    // The border-blended image only softens the seam while it zooms in. Keep
    // the unblended generation so later zooms do not start from blurry edges.
    await zoom.finish(image, bounds, escaping ? null : raw);
    pastFrames.push({...previous, bounds});
    if (pastFrames.length > 3) pastFrames.shift();
    firstFrameReference = null;
    current = escaping ? image : raw; result = escaping ? null : {image: raw, baseline};
    center = [0.5, 0.5];
    if (escaping) detailStep = 0;
    else if (nextDetail) detailStep += 1;
    if (payload.backend !== 'upscale') framePrompt = payload.prompt;
    $('usedPrompt').textContent = payload.backend === 'upscale' ? '' : framePrompt;
    $('promptDetails').open = false;
    const elapsed = ms => `${(ms / 1000).toFixed(2)}s`;
    const timing = [
      `${data.denoising_steps} denoising steps from t=${data.start_timestep ?? "—"}`,
      nextDetail ? `Qwen ${qwenElapsed.toFixed(2)}s` : '',
      `model load ${data.load_seconds.toFixed(2)}s`,
      `inference ${data.inference_seconds.toFixed(2)}s`,
      `post-process ${data.postprocess_seconds.toFixed(2)}s`,
      `click to ready ${elapsed(readyAt - clickedAt)}`,
      `reveal ${elapsed(performance.now() - readyAt)}`
    ];
    $('status').textContent = timing.filter(Boolean).join(' · ');
  } catch(e) {
    $('view').value = previous.view;
    $('status').textContent = e.message;
    if (escaping) $('settings').open = true;
  } finally {
    zoom?.cancel();
    setBusy(false);
    draw();
  }
};
draw();
const prompts = {
  natural: 'A close-up photograph of an intricate living ecosystem, interwoven roots, branching moss, tiny fern fronds, mineral grains and glistening water droplets, irregular organic structures at many scales, crisp fine detail throughout, natural diffuse light',
  architecture: 'An intricate architectural world of nested courtyards, narrow staircases, carved stone arches, small balconies and connected passages, structures within structures, weathered materials, coherent perspective, crisp detail throughout, soft daylight',
  surreal: 'A miniature world within an organic landscape, branching river channels surrounding tiny terraced gardens, intricate structures nested inside larger forms, coherent natural materials and illumination, richly varied small-scale detail, crisp focus throughout',
  material: 'An extreme close-up of layered natural material, branching fissures, interlocking crystalline grains, tiny pores and translucent mineral veins, irregular multiscale structure, crisp surface detail throughout, diffuse lighting'
};
$('preset').onchange = () => { if (prompts[$('preset').value]) { $('prompt').value = prompts[$('preset').value]; resetDetails(); } };
$('prompt').oninput = resetDetails;
$('resetDetails').onclick = resetDetails;
$('evolvePrompt').onchange = resetDetails;

$('backend').onchange = () => {
  const steps = $('refinementSteps');
  const backend = $('backend').value;
  const maxSteps = { 'z-image': 8, pixeldistill: 3 }[backend] ?? 4;
  const selected = Math.min(Number(steps.value), maxSteps);
  steps.replaceChildren(...Array.from({length: maxSteps}, (_, index) => {
    const count = index + 1;
    return new Option(count === 1 ? '1 step' : count + ' steps', count);
  }));
  steps.value = selected;
  updateNavigation();
};
$('backend').onchange();

async function monitorWarmup(initial = true) {
  try {
    const response = await fetch('api/warmup', {cache: 'no-store'});
    if (!response.ok) return;
    const {backend, state, error} = await response.json();
    if (state === 'idle') return;
    const select = $('backend');
    if (initial && !busy && !current) {
      select.value = backend;
      select.onchange();
    }
    const name = Array.from(select.options).find(option => option.value === backend)?.textContent ?? backend;
    if (state === 'warming') {
      $('warmupStatus').textContent = `Warming up ${name}…`;
      setTimeout(() => monitorWarmup(false), 1000);
    } else {
      $('warmupStatus').textContent = state === 'failed'
        ? `Warm-up failed for ${name}. ${error}`
        : `Warm-up complete for ${name}.`;
    }
  } catch {
    // Generation requests still report their own errors.
  }
}
monitorWarmup();

// Keep the settings popover out of the way while exploring the image.
document.addEventListener('pointerdown', event => {
  if (!$('settings').contains(event.target)) $('settings').open = false;
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && $('settings').open) {
    $('settings').open = false;
    $('settings').querySelector('summary').focus();
  }
  if ((event.key === 'Enter' || event.key === ' ') && event.target.matches('label[for="upload"]')) {
    event.preventDefault(); $('upload').click();
  }
});
