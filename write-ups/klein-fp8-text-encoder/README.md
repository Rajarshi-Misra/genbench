# Swapping one file cut FLUX.2 klein's time on new prompts by 15% on my 6 GB laptop GPU

While playing around with ComfyUI(with Claude as my companion) for image generation, I started tweaking its settings and noticed speedups.  I ran all the experiments on my Lenovo LOQ gaming laptop, which has an RTX 3050 GPU.

This is a short summary of my experiments.

TLDR :|
I ran the models cold(model weights unloaded), warm(same prompt, new seed) and with a new prompt(model weights loaded, prompt changed) as well. I replaced the default bf16 text encoder with an fp8 text encoder.  New prompts took about 15% less time, and cold runs about 21% less. However, not much of a difference was observed for warm runs.


## WANT TO TRY IT? (2 MINUTES + DOWNLOAD)
**Already using klein in ComfyUI?**
1. Download [`qwen_3_4b_fp8_mixed.safetensors`](https://huggingface.co/Comfy-Org/Z-Image-Turbo/blob/main/split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors) (5.63 GB) into `ComfyUI/models/text_encoders/`
2. Press `R` in ComfyUI to refresh the model list
3. Pick it in `clip_name`, and press Run

**Starting fresh?** Download [this workflow](https://github.com/Rajarshi-Misra/genbench/blob/main/workflows/ui/klein_fp8_text_encoder.json) and drag it into ComfyUI. The note inside has all the download links.

## SETUP I USED
- GPU: RTX 3050 6 GB LAPTOP
- System RAM available: About 15 GB
- ComfyUI Version: 0.34.0
- Torch Version: 2.14.0+cu126

## MODELS AND IMAGE SETTINGS
![ComfyUI workflow with the default BF16 text encoder](klein-workflow.png)

*The workflow with the default BF16 text encoder, before the swap.*

I used the FLUX.2 klein 4B fp8(4.07 GB) for the image model(diffusion transformer). The default klein based model present in ComfyUI has a Qwen3 4B, BF16 text encoder(8.04 GB). This forms the major part of our tweaks.
In my experiments, I used a text encoder with fp8 quantization, [`qwen_3_4b_fp8_mixed.safetensors`](https://huggingface.co/Comfy-Org/Z-Image-Turbo/blob/main/split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors)(got it from huggingface). It is 5.63 GB, 30% smaller, and "mixed" because part of it stays in BF16. I replaced it in the ComfyUI workflow.

## EXPERIMENT 1: BF16->FP8 TEXT ENCODER
For an apples-to-apples comparison, I used the same prompts for both encoders. The cold and warm runs used this one:

```
"A hedgehog wearing a tiny party hat surrounded by confetti, early digital camera style, slight noise, flash photography, candid moment, 2000s digicam aesthetic, festive birthday celebration atmosphere. And it should be angry"
```

The new prompt runs used these three:

```
A red vintage bicycle leaning against a blue wall, morning light, film photo.
A bakery window with a sign that reads FRESH BREAD, three loaves on a shelf.
An astronaut reading a newspaper on a park bench, two pigeons at their feet.
```

For each encoder I did 3 rounds. Each round had 1 cold run(unloading all the model weights), 3 warm runs with new seeds, and 3 runs with new prompts. I alternated the encoders between rounds.

| Run | Runs per encoder | BF16 encoder | fp8 encoder | Change |
|---|---|---|---|---|
| Cold | 3 | 31.4 s | 24.8 s | 21% less |
| New prompt | 9 | 22.1 s | 18.7 s | 15% less |
| Warm | 9 | 12.7 s | 13.0 s | no real change |

*Median total time per image, 1024x1024, 4 steps.*

The gain comes from the text encoding step, which fell from 5.7 s to 1.7 s on new prompts. Warm runs skip that step, so they don't get faster.

## EXPERIMENT 2: QUALITY OF THE IMAGES PRODUCED BY BF16 VS FP8 TEXT ENCODER
I ran 4 prompts(the hedgehog, bakery and astronaut prompts from above, plus the fisherman one below) with 2 seeds-that's 8 pairs-and measured their LPIPS values using AlexNet

```
Close-up portrait of an elderly fisherman with a grey beard, weathered skin and a wool cap, overcast harbour behind him, 85mm photo.
```

| Prompt | Seed 1042 | Seed 1043 |
|---|---|---|
| Hedgehog | 0.113 | 0.099 |
| Bakery sign | 0.234 | 0.234 |
| Astronaut | 0.105 | 0.192 |
| Fisherman | 0.053 | 0.079 |

*LPIPS between the BF16 and fp8 images. 0 = identical, higher = more different.*

The values ranged from 0.05 to 0.23 with a median of 0.1091. There wasn't much of a difference in the image quality when observed by eye. Both the encoders messed up the bakery sign with seed 1042, but got it right with seed 1043(fp8 added a small stray mark).

![BF16 and fp8 images side by side for 4 prompts and 2 seeds](quality-comparison.jpg)

## EXPERIMENT 3: UNLOADING THE TEXT ENCODER AFTER USE
I tried unloading the fp8 encoder from memory after it had done its job, because it is used once per prompt. In case of cold run it improved slightly. But for new prompts it got slower because of loading every time. Warm runs don't use encoder at all, so unloading doesn't cost anything there.

| Run | Runs per setup | fp8 encoder kept | fp8 encoder unloaded | Change |
|---|---|---|---|---|
| Cold | 3 | 24.8 s | 23.5 s | 1.3 s faster |
| New prompt | 9 | 18.7 s | 21.4 s | 2.7 s slower |
| Warm | 9 | 13.0 s | 12.6 s | no clear change |

*Median total time per image, same prompts as Experiment 1.*

## EXPERIMENT 4: VRAM BUDGET SWEEP
ComfyUI has a `--reserve-vram` flag, which tells it to leave some GPU memory free. I used it to see how klein behaves when it gets less VRAM. I used the default BF16 encoder and the hedgehog prompt for this one.

| VRAM reserved | Warm run | Peak VRAM used |
|---|---|---|
| None (default) | 12.3 s | 5774 MiB |
| 1 GB | 12.4 s | 5200 MiB |
| 2 GB | 14.8 s | 4590 MiB |
| 3 GB | 18.6 s | 3470 MiB |

*Medians of 3 warm runs with the BF16 encoder. Peak VRAM is for the whole GPU, including the desktop.*

Reserving 1 GB made almost no difference. With 2 GB it was about 20% slower, and with 3 GB about 50% slower, but it still worked. The images were exactly the same, pixel for pixel, at every setting. The flag is not a hard limit though, and I only tried it on my 6 GB card, so I can't say if it will run on a smaller one.

## LIMITS
- I ran everything on one laptop, at one resolution(1024x1024) and 4 steps.
- Some results come from very few runs: 3 cold runs per encoder, and 3 warm runs per setting in Experiment 4.
- 8 image pairs are too few to say that the quality is the same.
- Cold means the models were unloaded from memory. The files could still be in the disk cache, so the first run after a reboot can be slower.
- I haven't tried GGUF text encoders with klein yet.

## REPRODUCE MY NUMBERS
The code, raw results and workflows are here: https://github.com/Rajarshi-Misra/genbench

Follow the setup in the README, stop ComfyUI, and run this. It takes about 1.5-2 hours on my laptop.

```bash
uv run --extra quality python -m genbench.reproduce
```

## SHOULD YOU SWAP THE ENCODER?
If you have a 6 GB card and change prompts often, I think it's worth trying. It's one file, and it saved me about 3 seconds on every new prompt. If you mostly keep the same prompt and only change the seed, you won't notice a difference.
