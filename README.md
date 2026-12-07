# Minimal generative zoom

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and select [Generative_Zoom.ipynb](Generative_Zoom.ipynb) from this project. The notebook pulls the Python app, browser UI, and dependency files from the repository’s `main` branch.
2. Choose **Runtime → Change runtime type**, select an L4 or A100 for the default PixelDistill backend, save, and connect. Choose **Runtime → Run all**. The setup cell prints the assigned GPU, installs the dependencies, and the final code cell displays the demo.
3. Upload a photo in the demo, enter a starting direction or choose a preset, and leave **Evolve prompt each zoom** enabled. The demo defaults to **PixelDistill** and **4×**. On a T4, the notebook starts with **Diffusion · SD-Turbo**. Click a detail in the image. The first click downloads and loads the selected models. Later clicks reuse them.
4. Click the result to continue. Open **Settings → Prompt used for the last image** to see what Qwen sent to the image model. Use **Reset detail panel** to clear the panel while keeping the current image.
5. Keep the runtime connected while using the demo. When finished, choose **Runtime → Disconnect and delete runtime** to release the GPU. A fresh runtime downloads the weights again.

Colab runs Qwen3-VL-4B through Transformers with 4-bit weights and runs diffusion on the same GPU. Both models download directly from Hugging Face. The hosted demo uses Colab's built-in port proxy. For a quick UI check, select **Lanczos only** and click the image. If a larger image model exhausts GPU memory, rerun **Start the demo** and select SD-Turbo. To see server output, run `print(log.read_text()[-4000:])` in a new cell.

After pushing code changes to GitHub, rerun **Get the demo from GitHub** and **Start the demo** in the same Colab runtime. Rerun the setup cells between them if dependencies changed. The checkpoint in `/content` or on mounted Drive stays available.

### PixelDistill in Colab

1. Select an L4, A100, or another CUDA GPU with native BF16 support and enough memory for Iris-3B and its text encoder.
2. Place `mixtillation_BB_ema_6k.pt` in **My Drive**. The notebook mounts Drive and reads it directly. To use another location, set the full path in **Set up PixelDistill from Google Drive**.
3. Run all cells and choose **PixelDistill · Iris-3B · 1024×1024** under **Backend**. Start with one refinement step. The first request downloads the base Iris weights and its text encoder. If VRAM is tight, restart the demo and disable **Evolve prompt each zoom** before the first click to avoid loading the separate Qwen prompt director.

The backend uses the Iris-3B loader and LoRA from [PixelDistill’s inference branch](https://github.com/Nizben/PixelDistill/tree/819d8ced73a9b72cc7ca90d953d9f531da09ee2b). It upscales the selected crop to 1024×1024, then noises it at one of the final three points on the checkpoint’s sampling grid. More steps start from more noise. The checkpoint stays separate from the notebook and Git. On a local CUDA setup with Iris installed, set `ZOOM_PIXELDISTILL_CHECKPOINT` to override the checkpoint path or `ZOOM_IRIS_MODEL` to use a local Iris weights directory.

### Warm-up and timings

The Colab **Start the demo** cell warms up PixelDistill by default. Set
`warmup_backend` to the backend you plan to use or leave it blank for lazy loading.
The demo opens while model loading and a one-step test inference run in the
background. Warm-up uses only the selected image model. Local runs can opt in
with `ZOOM_WARMUP_BACKEND=diffusion ./run.sh`.

Open **Settings** in the demo to see Qwen round-trip time, model load, inference, post-processing,
click-to-ready time including transfer and decoding, and reveal time. The server
writes JSON events for warm-up, Qwen, and image generation to Colab's `log`.
To try a smaller prompt director, select Qwen3-VL-2B-Instruct in the
`prompt_model` field and rerun **Start the demo**.

## Run locally

From the project directory on a Mac with the local environment installed, run:

```sh
./run.sh
```

Open http://127.0.0.1:8000. Press Ctrl-C in Terminal to stop the server.
Restart the server and reload the page after changes.

To install on a fresh machine, create the environment first:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-model.txt
./run.sh
```

The launcher prefers `.venv/bin/python`, falling back to `python3` if no local
virtual environment exists. Model weights download on first use into the normal
Hugging Face cache; GPU selection is automatic (MPS on Apple Silicon).

Upload an image; click a point to generate. With **Evolve prompt each zoom**
enabled, local Qwen3-VL-4B inspects the clicked crop and writes a new prompt and short
detail direction before diffusion.
The starting prompt remains the style anchor. No image history or generated-image disk output is kept. The diffusion
seed stays fixed until edited. Lanczos only skips both prompt writing and diffusion. SD-Turbo downloads on its first diffusion request and stays in memory.
Direct StableDiffusionImg2ImgPipeline import avoids unrelated Qwen imports.
ZOOM_MODEL=stabilityai/sdxl-turbo optionally selects the XL pipeline. ZOOM_DEVICE
can be cpu, mps, or cuda; default auto-detects. GPU speed is not measured here.

## Local detail director (Ollama)

Ollama must be installed and running (`ollama serve` if needed). Pull the small
local model once:

```sh
ollama pull qwen3-vl:4b-instruct
```

`./run.sh` starts the local Ollama service if necessary. Qwen runs on
`http://127.0.0.1:11434`; no cloud model or API key is used. Set
`ZOOM_PROMPT_MODEL` before launch to choose another installed Ollama model that
supports vision and non-thinking generation. Text-only models
are rejected explicitly; there is no silent text-only fallback.

- **Starting artistic direction** stays constant until you edit it. Qwen names a
  visible object or feature and proposes one primary refinement that preserves
  its identity and the crop's composition.
- **Detail variation** defaults to Medium. Gentle refines a visible feature,
  Medium may reveal one small hidden detail, and Surprising may reveal a more
  intricate structure. A hidden detail or a new path to explore must follow
  from a visible feature, such as a crack, seam, branch, or opening.
- Each step sends the current frame and click coordinates to the backend. Qwen
  sees the same unsharpened crop used for image editing, along
  with the starting direction and selected variation. Previous generated prompts
  and detail directions are omitted from the model input.
- Qwen returns a single plain-text description of the finished image, targeting
  25–40 words. Open **Prompt used for the last image** to see the exact text.
- The detail panel updates after a successful edit. Uploading a new image,
  editing the starting direction, or choosing **Reset detail panel** clears it. Disabling
  prompt evolution uses the starting prompt for each edit.

Image grounding improves prompt relevance, but does not guarantee object preservation
by diffusion. Refinement strength still controls how far the generated image may
change. Ollama 0.12.7 or newer is required for Qwen3-VL.

Prompt writing adds latency before diffusion. Its sampling is randomized independently
of the diffusion seed, so different prompts can produce different images even with a
fixed image seed. Both models share the Mac's memory; Choose SD-Turbo for local Mac inference. Diffusion uses
float16 on MPS/CUDA (float32 on CPU), and releases unused Metal allocations after
each generation to leave room for the local prompt writer.

## Escape and go back

After uploading an image, select **Wanna escape?** to zoom into a visually
distinct area and reveal a wide new world inside it with PixelDistill. With prompt
evolution enabled, Qwen boldly reinterprets a pattern, shape, texture, or color
relationship from that exact crop at landscape scale. With evolution disabled,
the prompt uses the selected area's color and contrast plus your starting direction.

**Go back!** smoothly zooms out to one of the previous three frames at a time. History is
kept in the current browser tab and clears when you upload a new image.

## Geometry

The upload is center-cropped and displayed at 1024×1024. If the source is at
least 1536 pixels on both sides, the first successful zoom uses a 2048×2048
reference so the crop retains more original detail. Later zooms use the latest
generated frame. Each
click selects a square based on **Zoom per click**. The default **4×** uses one quarter
of the frame's width and height, and **2×** uses half. Near the edges, the crop shifts inward to stay within the frame.
The generator upscales that crop with Lanczos to 512×512 for SD-Turbo or
1024×1024 for Z-Image-Turbo before sharpening and latent noising. All comparison
views share the crop, and the blended result becomes the next working frame.

The view starts zooming immediately. The zoom changes magnification
multiplicatively, so the camera travels at a more even visual pace. When the
result arrives, the camera carries its current speed into the blend and eases
to a stop. If generation takes longer than six seconds, the view waits just
short of the crop. Reduced-motion mode shows the completed frame directly.

## Border-only blending

The generated image and Lanczos baseline are aligned at 1024×1024. The border
width control is measured at 512px scale, so its default value of 32 blends the
outer 64 pixels in the output. For distance d from the nearest edge and output
border width w:

    t = clip(d / w, 0, 1)
    alpha = (1 - cos(pi * t)) / 2
    output = alpha * generated + (1 - alpha) * baseline

The interior comes directly from the resized generation. Width 0 uses the full
generated image, which is also available in the raw comparison view.

## Prompts and first experiments

Choose a preset to populate the editable starting prompt; it stays the same across steps.
With evolution enabled, this is context for the prompt director rather than the
exact prompt sent to diffusion.
Presets are hypotheses to test, not demonstrated improvements. Concrete scene
content is more useful here than instructions such as "add more detail". A fixed
prompt encourages its named objects to recur; it cannot describe every semantic
scale or guarantee coherence.

- Living ecosystem: branching moss, fern fronds, mineral grains and water droplets.
- Nested architecture: courtyards, narrow stairs, carved arches, balconies, passages.
- World within a world: branching rivers around terraced gardens; more novelty,
  probably more drift.
- Material microstructure: fissures, crystalline grains, pores and mineral veins;
  generally a more conservative target than new miniature objects.

The default is three refinement steps with seed 42. Compare one, two, and three
steps on the same crop with the same prompt and seed. More steps start at a
higher noise level. Inspect Raw generation to see what the model produced.
Then compare border widths 0,16,32 with identical generation settings.

Avoid "bokeh", "shallow depth of field", and "tilt-shift" for a sharp zoom target.
Even "macro photograph" can encourage background blur. Try "crisp detail throughout"
or "deep focus" while naming specific structures. SD-Turbo uses guidance_scale=0;
negative prompts are not supported by this setup. Consider SDXL-Turbo if SD-Turbo
understands the desired scene poorly, accepting greater compute cost.

## Validation

```sh
python -m unittest discover -s tests -v
```

Tests verify the relative crop and edge bounds, shared crop pixels, and border-only blending. JavaScript syntax is checked. Model generation and browser appearance
remain unverified here.

## Pre-noise sharpening and noise schedule

The upscaled model input receives Pillow UnsharpMask (radius 1.5px, threshold 3,
amount 1.5 = 150%) before the pipeline's VAE encoder and latent noising. Amount 0
bypasses it. Blending still uses the untouched context. This boosts existing edge
contrast but cannot guarantee that diffusion preserves those edges.

The refinement dropdown selects the last K entries of the model's schedule (four steps for SD-Turbo
and eight for Z-Image-Turbo). Diffusers adds noise at the first selected timestep and denoises
through all K entries. For SD-Turbo, three steps start at normalized time 0.75
(scheduler index 749), then use indices 499 and 249 before the clean endpoint.
The UI reports the actual step count and starting scheduler index.
