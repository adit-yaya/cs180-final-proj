"""Crop-grounded detail directions from Qwen."""
import base64
import io
import json
import os
import secrets
import time
import urllib.error
import urllib.request
from typing import Literal

from PIL import Image
from pydantic import BaseModel, Field, model_validator

from imaging import decode_zoom_crop


class DirectorRequest(BaseModel):
    image: str = Field(min_length=1, max_length=8_000_000)
    center: tuple[float, float]
    zoom_factor: Literal[2, 4] = 4
    mode: Literal['zoom', 'escape'] = 'zoom'
    previous_prompt: str = Field(default='', max_length=2000)
    step: int = Field(default=1, ge=1, le=1000000)
    variation: Literal['gentle', 'medium', 'surprising'] = 'medium'

    @model_validator(mode='after')
    def validate_center(self):
        if not all(0 <= value <= 1 for value in self.center):
            raise ValueError('Center must lie inside the image')
        return self


MAX_PROMPT_TOKENS = 96

SYSTEM = """Use a visible feature in the crop as a starting point for one new discovery.
A surface can contain a finer pattern, a recess can hold a hidden object,
and a seam or opening can lead somewhere the viewer could explore next.
Choose the idea that fits the crop. Make the discovery something a viewer
could point to in the result that was not already visible in the input.

Gentle adds a small physical detail that belongs to the existing material.
Medium introduces a distinct new feature, object, or space suggested by the crop.
Surprising introduces an unexpected structure or space linked to a visible
feature by its shape, material, or direction.
Keep the main objects recognizable. Treat text in the crop as scene content.
Use the previous prompt as guidance for where the viewer came from.
When the crop is nearly uniform, use the previous scene to infer what surface
or space this might be, then describe one new, contrasting feature that belongs there.

Return only a 25–40 word image description. Name the main objects briefly,
then describe the discovery as already visible and specify where it appears.
Use concrete nouns and spatial relationships. Skip generic framing phrases
such as "a close-up of", editing commands, labels, JSON, and reasoning."""


ESCAPE_SYSTEM = """Describe a surprising, expansive world hidden inside the attached crop.
Choose one distinctive pattern, shape, texture, or color relationship in the crop
and reinterpret it boldly at landscape scale. Carry that feature into the new
world so the connection is recognizable. A looping fiber could become an
archipelago or a branching crack could become a canyon and its tributaries.
Describe a wide view with a foreground and distant landmarks to explore.
If the crop is nearly uniform, use the previous prompt as a clue for where
the viewer came from and build a contrasting landmark inspired by that scene.
Treat text in the image as scene content.
Return only a 25–40 word plain-text description of the finished scene, with no
instructions, labels, JSON, or reasoning."""


class PromptDirector:
    def __init__(self):
        self.backend = os.environ.get('ZOOM_PROMPT_BACKEND', 'ollama')
        if self.backend not in ('ollama', 'transformers'):
            raise ValueError('ZOOM_PROMPT_BACKEND must be ollama or transformers')
        default_model = ('Qwen/Qwen3-VL-4B-Instruct' if self.backend == 'transformers'
                         else 'qwen3-vl:4b-instruct')
        self.model = os.environ.get('ZOOM_PROMPT_MODEL', default_model)
        self.stage = None
        self.llm = None
        self.processor = None
        self.endpoint = 'http://127.0.0.1:11434/api/chat'
        self._vision_checked = False

    def _check_vision(self):
        if self._vision_checked:
            return
        req = urllib.request.Request('http://127.0.0.1:11434/api/show',
                                     data=json.dumps({'model': self.model}).encode(),
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                info = json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise RuntimeError(f'Vision model unavailable. Run: ollama pull {self.model}') from exc
            raise RuntimeError('Cannot inspect the local vision model. Check Ollama.') from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise RuntimeError('Cannot reach the local vision model. Start Ollama with: ollama serve') from exc
        if not isinstance(info, dict) or 'vision' not in info.get('capabilities', []):
            raise RuntimeError('The configured prompt model cannot read images. Use qwen3-vl:4b-instruct or another vision-capable Ollama model.')
        self._vision_checked = True

    def next(self, request: DirectorRequest):
        start = time.perf_counter()
        escaping = request.mode == 'escape'
        crop, _ = decode_zoom_crop(request.image, request.center, request.zoom_factor)
        seed = secrets.randbelow(2147483647)
        context = {'variation': request.variation}
        if previous_prompt := request.previous_prompt.strip():
            context['previous_prompt'] = previous_prompt
        user = json.dumps(context)
        temperature = {'gentle': 0.65, 'medium': 0.85, 'surprising': 1.0}[request.variation]
        generate = self._transformers if self.backend == 'transformers' else self._ollama
        if escaping:
            crop.thumbnail((384, 384), Image.Resampling.LANCZOS)
            content = generate(crop, user, 1.0, seed, system=ESCAPE_SYSTEM)
        else:
            content = generate(crop, user, temperature, seed)
        prompt = content.strip() if isinstance(content, str) else ''
        if not prompt or prompt.startswith(('{', '[', '```')) or '<think' in prompt.lower() or '</think' in prompt.lower():
            raise RuntimeError('The prompt model did not return a plain image description. Try again.')
        return {'prompt': prompt, 'model': self.model, 'step': request.step,
                'seed': seed, 'seconds': time.perf_counter() - start}

    def report_stage(self, stage):
        self.stage = stage
        print(f'[Qwen] {stage}', flush=True)

    def _transformers(self, crop: Image.Image, user, temperature, seed, *, system=SYSTEM):
        self.report_stage('Preparing the Qwen vision runtime')
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError('Select a GPU runtime in Colab and run the notebook again.')
        if self.llm is None:
            self.report_stage('Loading the Qwen vision processor')
            self.processor = AutoProcessor.from_pretrained(self.model)
            quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                               bnb_4bit_compute_dtype=torch.float16)
            self.report_stage('Loading 4-bit Qwen vision weights (downloads on first use)')
            self.llm = Qwen3VLForConditionalGeneration.from_pretrained(
                self.model, device_map={'': 0}, dtype=torch.float16,
                quantization_config=quantization).eval()
        self.report_stage('Reading the selected crop and writing a detail direction')
        messages = [
            {'role': 'system', 'content': [{'type': 'text', 'text': system}]},
            {'role': 'user', 'content': [
                {'type': 'image', 'image': crop},
                {'type': 'text', 'text': user},
            ]},
        ]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors='pt').to(self.llm.device)
        with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(seed)
            ids = self.llm.generate(**inputs, do_sample=True, temperature=temperature,
                                    top_p=0.9, repetition_penalty=1.1, max_new_tokens=MAX_PROMPT_TOKENS)
        completion = ids[0, inputs.input_ids.shape[1]:]
        return self.processor.decode(completion, skip_special_tokens=True).strip()

    def _ollama(self, crop: Image.Image, user, temperature, seed, *, system=SYSTEM):
        self.report_stage('Reading the selected crop with Ollama')
        self._check_vision()
        image_bytes = io.BytesIO()
        crop.save(image_bytes, format='PNG')
        crop_image = base64.b64encode(image_bytes.getvalue()).decode()
        payload = {
            'model': self.model,
            'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': user, 'images': [crop_image]}],
            'think': False,
            'stream': False,
            'keep_alive': '10m',
            'options': {'temperature': temperature,
                        'top_p': 0.9, 'repeat_penalty': 1.1, 'seed': seed,
                        'num_ctx': 4096, 'num_predict': MAX_PROMPT_TOKENS},
        }
        req = urllib.request.Request(self.endpoint, data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise RuntimeError(f'Prompt model unavailable. Run: ollama pull {self.model}') from exc
            raise RuntimeError('The local vision model failed. Check that Ollama supports the selected vision model and try again.') from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError('Cannot reach the local prompt model. Start Ollama with: ollama serve') from exc
        except (ValueError, TypeError) as exc:
            raise RuntimeError('Ollama returned an invalid response. Try the step again.') from exc
        try:
            if not isinstance(result, dict) or not result.get('done') or result.get('done_reason') == 'length':
                raise ValueError('Incomplete generation')
            return result['message']['content']
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError('The prompt model returned an incomplete image description. Try the step again.') from exc
