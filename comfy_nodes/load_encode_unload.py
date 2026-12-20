"""Load a text encoder, encode one prompt, then drop the encoder from VRAM and RAM.

Install: copy or symlink into ~/ComfyUI/custom_nodes/, then restart ComfyUI.
Used by workflows/klein_fp8_te_fp8_unload.json.

CLIPLoader's output (the encoder itself) stays in ComfyUI's node cache, which keeps it alive.
This node returns only the conditioning, so nothing holds the encoder once run() is done.
Same prompt again = cached conditioning, no reload. New prompt = the encoder loads again.
"""
import gc
import logging
import weakref

import comfy.model_management as mm
import nodes


class LoadEncodeUnload:
    @classmethod
    def INPUT_TYPES(cls):
        loader = nodes.CLIPLoader.INPUT_TYPES()["required"]
        return {"required": {
            "clip_name": loader["clip_name"],
            "type": loader["type"],
            "text": ("STRING", {"multiline": True}),
        }}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "run"
    CATEGORY = "model/conditioning"

    def run(self, clip_name, type, text):
        clip = nodes.CLIPLoader().load_clip(clip_name, type)[0]
        alive = weakref.ref(clip.cond_stage_model)
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))

        mm.unload_model_and_clones(clip.patcher)   # out of VRAM
        del clip                                   # last reference: out of RAM
        gc.collect()
        mm.soft_empty_cache()
        logging.info(f"LoadEncodeUnload: encoder released = {alive() is None}")
        return (cond,)


NODE_CLASS_MAPPINGS = {"LoadEncodeUnload": LoadEncodeUnload}
NODE_DISPLAY_NAME_MAPPINGS = {"LoadEncodeUnload": "Load, Encode, Unload"}
