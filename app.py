"""Local zoom server; the browser supplies bounded refinement context per request."""
import base64
import io
import os
import threading
import time
from pathlib import Path

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from PIL import Image
from pydantic import BaseModel, Field, model_validator
from typing import Literal, Tuple

from director import DirectorRequest, PromptDirector
from generator import Generator
from imaging import FRAME_SIZE, decode_zoom_crop, feather_patch

ROOT = Path(__file__).resolve().parent
generator = Generator()
model_lock = threading.Lock()
prompt_director = PromptDirector()

warmup = {'backend': '', 'state': 'idle'}


def log_timing(event, **metrics):
    print(json.dumps({'event': event, **metrics}), flush=True)


def start_warmup(backend):
    if backend not in ('diffusion', 'z-image', 'pixeldistill'):
        raise ValueError('Warm-up backend must be diffusion, z-image, or pixeldistill')
    model_lock.acquire()
    warmup.update(backend=backend, state='warming')

    def prepare():
        start = time.perf_counter()
        try:
            sample = Image.new('RGB', (512, 512), (120, 125, 130))
            _, timing = generator.generate(sample, 'Fine natural texture', 1, 42, backend, 0)
            log_timing('warmup', backend=backend, seconds=time.perf_counter() - start, **timing)
            warmup.update(state='ready')
        except Exception as exc:
            log_timing('warmup_failed', backend=backend, error=str(exc))
            warmup.update(state='failed', error=str(exc))
        finally:
            model_lock.release()

    threading.Thread(target=prepare, daemon=True, name='model-warmup').start()


def acquire_model():
    if not model_lock.acquire(blocking=False):
        if warmup['state'] == 'warming':
            raise ValueError('The image model is warming up. Try again when warm-up finishes.')
        raise ValueError('A generation is already running')


class Request(BaseModel):
    image: str = Field(max_length=8_000_000)
    center: Tuple[float, float]
    zoom_factor: Literal[2, 4] = 4
    prompt: str = Field(max_length=2000)
    backend: Literal['upscale', 'diffusion', 'z-image', 'pixeldistill'] = 'pixeldistill'
    refinement_steps: int = Field(default=2, ge=1, le=8)
    seed: int = Field(default=42, ge=0, le=2147483647)
    sharpen: float = Field(default=1.5, ge=0, le=3)
    feather: int = Field(default=32, ge=0, le=128)

    @model_validator(mode='after')
    def validate_settings(self):
        if not all(0 <= v <= 1 for v in self.center):
            raise ValueError('Center must lie inside the image')
        if self.backend == "diffusion" and self.refinement_steps > 4:
            raise ValueError("SD-Turbo supports up to four refinement steps")
        if self.backend == "pixeldistill" and self.refinement_steps > 3:
            raise ValueError("PixelDistill supports up to three crop refinement steps")
        return self

class EscapeRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    seed: int = Field(ge=0, le=2147483647)


def encode(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()

def zoom(req: Request):
    acquire_model()
    try:
        start = time.perf_counter()
        crop, bounds = decode_zoom_crop(req.image, req.center, req.zoom_factor)
        try:
            raw, timing = generator.generate(crop, req.prompt, req.refinement_steps, req.seed, req.backend, req.sharpen)
        except Exception as exc:
            raise RuntimeError(f'Generation failed: {exc}') from exc
        postprocess_start = time.perf_counter()
        output_size = (FRAME_SIZE, FRAME_SIZE)
        baseline_view = crop.resize(output_size, Image.Resampling.LANCZOS)
        if req.backend == 'upscale':
            image = baseline = raw_image = encode(baseline_view)
        else:
            raw_view = raw.resize(output_size, Image.Resampling.LANCZOS)
            blended_view = feather_patch(baseline_view, raw_view, 2 * req.feather)
            image, baseline, raw_image = map(encode, (blended_view, baseline_view, raw_view))
        now = time.perf_counter()
        metrics = {**timing, 'seconds': now - start, 'postprocess_seconds': now - postprocess_start}
        log_timing('zoom', backend=req.backend, zoom_factor=req.zoom_factor, crop_pixels=crop.width, **metrics)
        return {'image': image, 'baseline': baseline, 'raw': raw_image, 'crop': bounds, **metrics}

    finally:
        model_lock.release()


def escape(req: EscapeRequest):
    acquire_model()
    try:
        start = time.perf_counter()
        image, timing = generator.generate_world(req.prompt, req.seed)
        postprocess_start = time.perf_counter()
        frame = encode(image.resize((FRAME_SIZE, FRAME_SIZE), Image.Resampling.LANCZOS))
        now = time.perf_counter()
        metrics = {**timing, 'seconds': now - start, 'postprocess_seconds': now - postprocess_start}
        log_timing('escape', backend='pixeldistill', **metrics)
        return {'image': frame, **metrics}
    finally:
        model_lock.release()


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        files = {'/': ('index.html', 'text/html; charset=utf-8'),
                 '/static/app.js': ('app.js', 'text/javascript; charset=utf-8')}
        path = self.path.partition('?')[0]
        if path == '/api/warmup':
            self.respond(200, json.dumps(warmup).encode(), 'application/json')
            return
        if path == '/api/director/status':
            self.respond(200, json.dumps({'stage': prompt_director.stage}).encode(), 'application/json')
            return
        if path not in files:
            self.respond(404, b'Not found', 'text/plain')
            return
        name, mime = files[path]
        self.respond(200, (ROOT/'static'/name).read_bytes(), mime)

    def do_POST(self):
        if self.path not in ('/api/zoom', '/api/director', '/api/escape'):
            self.respond(404, b'Not found', 'text/plain')
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 8_100_000:
                raise ValueError('Invalid request size')
            body = self.rfile.read(length)
            if self.path == '/api/director':
                req = DirectorRequest.model_validate_json(body)
                acquire_model()
                try:
                    output = prompt_director.next(req)
                    log_timing('qwen', model=output['model'], seconds=output['seconds'])
                finally:
                    prompt_director.stage = None
                    model_lock.release()
            elif self.path == '/api/escape':
                output = escape(EscapeRequest.model_validate_json(body))
            else:
                req = Request.model_validate_json(body)
                output = zoom(req)
            self.respond(200, json.dumps(output).encode(), 'application/json')
        except Exception as exc:
            print(f'{self.path} failed: {exc}', flush=True)
            status = 400 if isinstance(exc, ValueError) else 500
            self.respond(status, json.dumps({'detail': str(exc)}).encode(), 'application/json')

if __name__ == '__main__':
    print('Open http://127.0.0.1:8000', flush=True)
    with ThreadingHTTPServer(('127.0.0.1', 8000), Handler) as server:
        if backend := os.environ.get('ZOOM_WARMUP_BACKEND'):
            start_warmup(backend)
        server.serve_forever()
