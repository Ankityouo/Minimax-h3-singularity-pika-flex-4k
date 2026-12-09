"""Low-RAM helpers for long (15 s) MiniMax H3 clips on a 24 GB RAM / 16 GB VRAM PC.

H3 VAE Decode (low RAM): decodes into a float16 frame buffer instead of float32. A 15 s 2560x1440 clip is
~16 GB of frames in float32 and ~8 GB in float16; every downstream node (crop, Create Video, Save Video)
accepts float16 frames.

H3 LTX Encode: encodes H3 frames with an LTX VAE, padded to the 8n+1 frames LTX needs. The padded copy lives only
inside the node; H3 VAE Decode's frames input cuts the padding off again as a view, so 15 s needs no third 8 GB buffer.

H3 Free Memory: pass-through that unloads every model and empties the caches before a heavy step.

H3 Free After Run: pass-through that asks ComfyUI to drop all models and cached node outputs once the run ends,
so the next run starts as clean as a fresh server (same as the Free model and node cache button).

H3 Split Frames / H3 Decode + Join Parts: a 15 s clip is too big for one 2K refine on a 16 GB card, so the
upscale runs on up to three ~5 s parts. Split cuts the frames evenly; Decode + Join decodes each refined part
straight into one float16 buffer, so only one part's decoded frames exist besides it at any time. Parts the
clip does not need (short clips use one part) are never run: Join only asks for the parts Split reports.

H3 Crisp Finish: runs an upscale model on the frames a few at a time and scales the result to the final size, for
crisp line art. ImageUpscaleWithModel keeps every enlarged frame in RAM (a 15 s 1080p clip at x2 is ~37 GB); this
writes each finished batch straight into one float16 buffer at the final size. With texture_from connected it also
adds back the small surface texture pass 2 smoothed away, from the take, leaving every outline as pass 2 drew it.

H3 Detail Sharpen: the finish for real footage. An upscale model like RealESRGAN cleans skin and surfaces into wax;
this only lifts the detail already in the frame, on the GPU, a few frames at a time. With color_from connected it also
matches the colours to the take first, with the same maths as the core Transfer Color node (mkl_lab, uniform). Transfer
Color keeps a float32 copy of the frames, about 30 GB for a 15 s 2048x1152 clip; this writes to the one float16 buffer.
contrast_match: pass 2 keeps the take's overall levels but raises contrast at the scale of shapes and shading (8-32 px
at 1440p, +4 to +11%), which Transfer Color cannot see. This measures that rise against the take and lowers only those
bands by one gain per band for the whole clip. No take pixels are used, so moved limbs leave no halo; fine detail stays.

H3 Anime Finish: the finish for anime and line art. Matches the colours to the take, then runs the upscale model for
clean lines, all in one float16 buffer, because chaining Detail Sharpen into Crisp Finish needs a third 7 GB buffer.

H3 VAE Upscale: the slow road around a latent upscaler. Decodes the take, resizes and sharpens the pixels, encodes them
again, so a light pass 2 can start from crisp frames. Mouths and faces stay closer to the take.

H3 Relay Latent: the front half of H3 Relay Hires (ComfyUI-H3-RelayHires). AnimeSR upscales the take's frames and taeh3
encodes them, keeping the take's audio. H3RelayUpscale returns a float32 copy, 9 GB for a 15 s 1920x1088 clip that stays
cached to the end of the run; here the frames are float16 and gone once encoded. The one DMAD step then runs in
MMH3 Ultimate Upscale, because Relay Hires samples the whole clip at once and that does not fit 16 GB at 15 s.

H3 Face Keep Audio: the face pass starts from an empty AV latent, whose audio the face nodes hold still, so H3 would
draw the mouths against silence. This copies the finished video's audio stream in instead.

H3 Face Shot Filter: per shot, drops close-ups (the 640 crop would soften them), background faces and, on the second
face pass, faces the first pass already did. has_work = false lets a lazy switch skip that face pass.
"""
import gc
import math
import os
import sys

import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.nested_tensor
import comfy.utils
from server import PromptServer

MAX_PARTS = 3
LTX_TILING_MODULE = "plaguekind_nodes_ext_ComfyUI_H3_UltimateUpscale_LD.nodes"
LUMA = torch.tensor((0.2126, 0.7152, 0.0722)).view(1, 3, 1, 1)  # Rec.709


def _decode_fp16(vae, samples):
    z = samples["samples"]
    if isinstance(z, comfy.nested_tensor.NestedTensor):
        z = z.tensors[0]  # video part of an AV latent
    old = mm.args.fp16_intermediates
    mm.args.fp16_intermediates = True
    try:
        images = vae.decode(z)
    finally:
        mm.args.fp16_intermediates = old
    if images.ndim == 5:
        images = images.reshape(-1, *images.shape[-3:])
    return images


class H3LowRamVAEDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}, "optional": {
            "frames": ("INT", {"forceInput": True, "tooltip": "Keep this many frames, without a second copy. Empty = all."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "latent"
    DESCRIPTION = "VAE Decode for H3 video or AV latents that keeps the frames in float16 (half the RAM)."

    def decode(self, samples, vae, frames=None):
        images = _decode_fp16(vae, samples)
        return (images[:frames] if frames else images,)


class H3LTXPixelUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "LTX 2.5 with the Pixel Spatial Upscaler x2 IC-LoRA."}),
            "conditioning": ("CONDITIONING",),
            "latent": ("LATENT", {"tooltip": "AV latent of the frames resized to the final size."}),
            "images": ("IMAGE", {"tooltip": "Padded frames from H3 LTX Frames. Each chunk encodes its own half-size guide from them."}),
            "vae": ("VAE",),
            "noise": ("NOISE",),
            "sampler": ("SAMPLER",),
            "sigmas": ("SIGMAS",),
            "chunk_length": ("INT", {"default": 97, "min": 9, "max": 1000, "step": 8, "tooltip": "Frames per time chunk, 8n+1."}),
            "temporal_overlap": ("INT", {"default": 17, "min": 1, "max": 1000, "step": 8, "tooltip": "Frames shared by two chunks, 8n+1."}),
            "tile_overlap": ("INT", {"default": 256, "min": 64, "max": 1024, "step": 32, "tooltip": "Least pixels shared by the 2 x 2 tiles."}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "upscale"
    CATEGORY = "sampling"
    DESCRIPTION = ("LTX Pixel Spatial Upscaler x2 in time chunks and 2 x 2 tiles, for clips too big for one pass on 16 GB. "
                   "Stock nodes cannot do this: the tiled fusion sampler refuses half-size guides and the looping sampler "
                   "loses their mask. The final size must be twice the guide on both sides.")

    @staticmethod
    def _tile_size(size, overlap):
        # guides sit on every second latent, so tile origins and sizes must stay even
        tile = (size + overlap + 1) // 2
        return min(tile + tile % 2, size)

    def upscale(self, model, conditioning, latent, images, vae, noise, sampler, sigmas, chunk_length, temporal_overlap, tile_overlap):
        from comfy_extras.nodes_lt import LTXVAddGuide
        tiling = sys.modules.get(LTX_TILING_MODULE)
        if tiling is None:
            raise RuntimeError("H3 LTX Pixel Upscale needs plaguekind-nodes (ComfyUI-H3-UltimateUpscale-LD).")
        video, audio = latent["samples"].tensors
        _, _, _, height, width = video.shape
        if height % 2 or width % 2:
            raise ValueError(f"Pixel upscaler x2 needs an even latent size, got {height}x{width}.")
        th, tw = self._tile_size(height, tile_overlap // 32), self._tile_size(width, tile_overlap // 32)
        ovh, ovw = 2 * th - height, 2 * tw - width
        tiles = [(r0, c0) for r0 in (0, height - th) for c0 in (0, width - tw)]
        bounds, _ = tiling.ltx_compute_segments(video.shape[2], chunk_length, temporal_overlap)

        # guides first, so the VAE and the model never take turns on the GPU; a mid-clip latent is
        # not a clip start, so every chunk encodes its own, starting on the last frame of its first latent
        guides = []
        for k0, _, k1, _ in bounds:
            frames = images[k0 * 8:k0 * 8 + (k1 - k0 - 1) * 8 + 1][..., :3]
            if tuple(frames.shape[1:3]) != (height * 16, width * 16):
                frames = comfy.utils.common_upscale(frames.movedim(-1, 1).float(), width * 16, height * 16, "bilinear", "disabled").movedim(1, -1)
            guides.append(vae.encode(frames).cpu())

        print(f"[H3LTXPixelUpscale] {len(bounds)} chunks x {len(tiles)} tiles of {tw * 32}x{th * 32}, {len(sigmas) - 1} steps")
        pbar = comfy.utils.ProgressBar(len(bounds) * len(tiles))
        acc_v = acc_a = None
        for index, (k0, _, k1, _) in enumerate(bounds):
            chunk_v = video[:, :, k0:k1].clone()
            chunk_a = audio[:, :, k0:min(k1, audio.shape[2])]
            frames = chunk_v.shape[2]
            pinned = None
            if acc_v is not None:  # the overlap keeps what the last chunk drew
                n = min(acc_v.shape[2] - k0, frames)
                if n > 0:
                    pinned = torch.ones((1, 1, frames, height, width), dtype=torch.float32, device=chunk_v.device)
                    chunk_v[:, :, :n] = acc_v[:, :, k0:k0 + n].to(chunk_v.device, chunk_v.dtype)
                    pinned[:, :, :n] = 0.001
            done = chunk_v.clone()
            for r0, c0 in tiles:
                mm.throw_exception_if_processing_interrupted()
                top, left = (ovh if r0 else 0), (ovw if c0 else 0)
                tile = chunk_v[:, :, :, r0:r0 + th, c0:c0 + tw].clone()
                if left:
                    tile[:, :, :, :, :left] = done[:, :, :, r0:r0 + th, c0:c0 + left]
                if top:
                    tile[:, :, :, :top, :] = done[:, :, :, r0:r0 + top, c0:c0 + tw]
                mask = tiling.spatial_fade_mask(th, tw, top, left, done_top=r0 > 0, done_left=c0 > 0, fade_h=2, fade_w=2)
                mask = mask[None, None, None].to(chunk_v.device).expand(1, 1, frames, th, tw)
                if pinned is not None:
                    mask = torch.min(pinned[:, :, :, r0:r0 + th, c0:c0 + tw], mask)
                guide = guides[index][:, :, :, r0 // 2:(r0 + th) // 2, c0 // 2:(c0 + tw) // 2].to(chunk_v.device, chunk_v.dtype)
                cond, _, tile_in, mask_in = LTXVAddGuide.attach_guide_latent(
                    conditioning, conditioning, tile, mask, guide, 0, 1.0, vae.downscale_index_formula,
                    latent_downscale_factor=2, causal_fix=True)
                piece = {"samples": comfy.nested_tensor.NestedTensor((tile_in, chunk_a)),
                         "noise_mask": comfy.nested_tensor.NestedTensor((mask_in, torch.zeros_like(chunk_a)))}
                out = tiling.sample_piece(piece, cond, model, noise, sampler, sigmas, None, 1.0).tensors[0][:, :, :frames]

                region = done[:, :, :, r0:r0 + th, c0:c0 + tw].clone()
                band = torch.zeros((1, 1, 1, th, tw), device=region.device, dtype=torch.bool)
                if left:
                    w = tiling.blend_weights(torch.linspace(0.0, 1.0, left, device=region.device, dtype=region.dtype), "smoothstep", "earlier")
                    region[:, :, :, :, :left] = region[:, :, :, :, :left] * (1.0 - w[None, None, None, None, :]) + out[:, :, :, :, :left] * w[None, None, None, None, :]
                    band[:, :, :, :, :left] = True
                if top:
                    w = tiling.blend_weights(torch.linspace(0.0, 1.0, top, device=region.device, dtype=region.dtype), "smoothstep", "earlier")
                    region[:, :, :, :top, :] = region[:, :, :, :top, :] * (1.0 - w[None, None, None, :, None]) + out[:, :, :, :top, :] * w[None, None, None, :, None]
                    band[:, :, :, :top, :] = True
                done[:, :, :, r0:r0 + th, c0:c0 + tw] = torch.where(band, region, out)
                pbar.update(1)
            acc_v, acc_a = tiling.ltx_temporal_append(acc_v, acc_a, done, chunk_a, index, k0)
        mm.unload_model_and_clones(model, unload_additional_models=False)
        mm.soft_empty_cache()
        return ({"samples": acc_v},)


class H3LTXFrames:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}

    RETURN_TYPES = ("IMAGE", "IMAGE", "INT", "INT")
    RETURN_NAMES = ("frames", "padded", "count", "padded_count")
    FUNCTION = "decode"
    CATEGORY = "latent"
    DESCRIPTION = ("H3 VAE Decode (low RAM) for an LTX guide. LTX needs 8n+1 frames and its last frames lose detail, so padded "
                   "repeats the last frame for 8 to 15 more frames. Both outputs share one buffer.")

    def decode(self, samples, vae):
        images = _decode_fp16(vae, samples)
        n = images.shape[0]
        padded = torch.empty((n + 8 + (1 - n) % 8, *images.shape[1:]), dtype=images.dtype, device=images.device)
        padded[:n] = images
        padded[n:] = images[-1]
        return (padded[:n], padded, n, padded.shape[0])


class H3LTXEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "vae": ("VAE",)}, "optional": {
            "width": ("INT", {"forceInput": True, "tooltip": "Resize the frames to this width first. Empty = keep."}),
            "height": ("INT", {"forceInput": True, "tooltip": "Resize the frames to this height first. Empty = keep."}),
        }}

    RETURN_TYPES = ("LATENT", "INT")
    RETURN_NAMES = ("latent", "frames")
    FUNCTION = "encode"
    CATEGORY = "latent"
    DESCRIPTION = ("Resizes H3 frames and encodes them with an LTX VAE, in one half-size buffer. LTX needs 8n+1 frames and "
                   "its last frames lose detail, so this repeats the last frame for 8 to 15 frames; decode with frames "
                   "connected to cut them off again.")

    def encode(self, images, vae, width=None, height=None):
        n, h, w = images.shape[:3]
        total = n + 8 + (1 - n) % 8
        height, width = height or h, width or w
        device = vae.device
        # the frames go straight into the encoder's own format, because vae.encode keeps three copies of a clip
        x = torch.empty((1, 3, total, height, width), dtype=vae.vae_dtype, device=mm.intermediate_device())
        for start in range(0, total, 16):
            mm.throw_exception_if_processing_interrupted()
            index = torch.arange(start, min(start + 16, total)).clamp(max=n - 1)
            f = images[index][..., :3].to(device, torch.float32).movedim(-1, 1)
            if (height, width) != (h, w):
                f = F.interpolate(f, size=(height, width), mode="bicubic", antialias=True).clamp_(0, 1)
            x[0, :, start:start + len(index)] = (f * 2 - 1).movedim(0, 1).to(x.device, x.dtype)
        mm.load_models_gpu([vae.patcher], memory_required=vae.memory_used_encode(x.shape, vae.vae_dtype),
                           force_full_load=vae.disable_offload)
        samples = vae.first_stage_model.encode(x, device=device)
        return ({"samples": samples.to(mm.intermediate_device(), vae.vae_output_dtype())}, n)


class H3FreeMemory:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("LATENT",)}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "free"
    CATEGORY = "utils"
    DESCRIPTION = "Passes the latent through after unloading all models and emptying the caches."

    def free(self, latent):
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()
        return (latent,)


class H3FreeAfterRun:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",)}}

    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "free"
    CATEGORY = "utils"
    DESCRIPTION = "Passes the video through; when the run ends, ComfyUI drops all models and cached node outputs."

    def free(self, video):
        PromptServer.instance.prompt_queue.set_flag("free_memory", True)
        return (video,)


class H3SplitFrames:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "max_frames_per_part": ("INT", {"default": 121, "min": 17, "max": 1000,
                                            "tooltip": "121 = 5 s, what a 16 GB card refines at 2K in one go."}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "INT")
    RETURN_NAMES = ("part_1", "part_2", "part_3", "parts")
    FUNCTION = "split"
    CATEGORY = "image/batch"
    DESCRIPTION = "Cuts a clip into up to 3 even parts of at most max_frames_per_part frames."

    def split(self, images, max_frames_per_part):
        n = images.shape[0]
        parts = min(MAX_PARTS, max(1, math.ceil(n / max_frames_per_part)))
        size = math.ceil(n / parts)
        chunks = [images[i * size:(i + 1) * size] for i in range(parts)]
        chunks += [images[-1:]] * (MAX_PARTS - parts)  # placeholders, never refined
        return (*chunks, parts)


class H3DecodeJoinParts:
    @classmethod
    def INPUT_TYPES(cls):
        opt = {}
        for i in range(1, MAX_PARTS + 1):
            opt[f"latent_{i}"] = ("LATENT", {"lazy": True})
            opt[f"frames_{i}"] = ("INT", {"forceInput": True, "lazy": True})
        return {"required": {"vae": ("VAE",), "parts": ("INT", {"forceInput": True})}, "optional": opt}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "join"
    CATEGORY = "latent"
    DESCRIPTION = "Decodes each refined part (float16) into one buffer and joins them in order."

    def check_lazy_status(self, vae, parts, **kwargs):
        return [f"{kind}_{i}" for i in range(1, parts + 1) for kind in ("latent", "frames")
                if kwargs.get(f"{kind}_{i}") is None]

    def join(self, vae, parts, **kwargs):
        counts = [kwargs[f"frames_{i}"] for i in range(1, parts + 1)]
        out, pos = None, 0
        for i, count in enumerate(counts, start=1):
            images = _decode_fp16(vae, kwargs[f"latent_{i}"])
            images = images[:count] if count > 0 else images
            if out is None:
                total = sum(c if c > 0 else images.shape[0] for c in counts)
                out = torch.empty((total,) + tuple(images.shape[1:]), dtype=images.dtype)
            out[pos:pos + images.shape[0]] = images
            pos += images.shape[0]
            del images
            gc.collect()
        return (out[:pos],)


def _blur(x, sigma):
    r = max(1, int(sigma * 3 + 0.5))
    k = torch.exp(-(torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2) / (2 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def _restore_texture(frames, take, strength, limit=0.035, edge_lo=0.012, edge_hi=0.04):
    """frames, take: BCHW 0-1 of the same clip. Adds the take's small-amplitude texture where neither picture has an
    outline. Pass 2 moves outlines, so anything near one is left alone: it would come back as a halo."""
    size = frames.shape[-2:]
    k = size[1] / take.shape[-1] / (2928 / 1376)  # radii below were tuned at 2928 wide from a 1376 wide take
    fine, coarse = max(0.5, 1.0 * k), max(1.0, 5.0 * k)
    pool = max(3, int(25 * k) | 1)
    for i in range(frames.shape[0]):  # one frame at a time, the blurs below need several full size copies
        y = frames[i:i + 1]
        t = F.interpolate(take[i:i + 1], size=size, mode="bicubic", antialias=True).clamp_(0, 1)
        band_take = _blur(t, fine) - _blur(t, coarse)
        band_up = _blur(y, fine) - _blur(y, coarse)
        outline = torch.maximum(band_take.abs().amax(1, keepdim=True), band_up.abs().amax(1, keepdim=True))
        outline = _blur(F.max_pool2d(outline, pool, stride=1, padding=pool // 2), max(1.0, 6.0 * k))
        mask = ((edge_hi - outline) / (edge_hi - edge_lo)).clamp_(0, 1)
        missing = limit * torch.tanh(band_take / limit) - band_up.clamp(-limit, limit)
        frames[i:i + 1] = (y + strength * mask * missing).clamp_(0, 1)
    return frames


class H3CrispFinish:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "upscale_model": ("UPSCALE_MODEL",),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                   "tooltip": "Mix with the original frames. 0 = off, frames pass through untouched."}),
            "output_scale": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 2.0, "step": 0.05,
                                       "tooltip": "Final size. 1.0 = same size, sharper. 1.5 = 1.5x wider and taller."}),
            "frames_at_once": ("INT", {"default": 8, "min": 1, "max": 64,
                                       "tooltip": "Frames sent to the GPU at once. Lower if VRAM is tight."}),
        }, "optional": {
            "texture_from": ("IMAGE", {"tooltip": "The take before pass 2, same frame count. Leave empty to skip."}),
            "texture_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                           "tooltip": "How much of the take's surface texture comes back. 0 = none."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "finish"
    CATEGORY = "image/upscaling"
    DESCRIPTION = "Sharpens video frames with an upscale model, a few at a time, keeping them in float16 (low RAM)."

    def finish(self, images, upscale_model, strength, output_scale, frames_at_once, texture_from=None, texture_strength=1.0):
        if texture_strength <= 0:
            texture_from = None
        if strength <= 0 and output_scale <= 1 and texture_from is None:
            return (images,)
        images = images[..., :3]
        n, height, width = images.shape[:3]
        if texture_from is not None and texture_from.shape[0] != n:
            raise ValueError(f"texture_from has {texture_from.shape[0]} frames, the video has {n}.")
        out_h = max(2, round(height * output_scale / 2) * 2)
        out_w = max(2, round(width * output_scale / 2) * 2)
        scale = upscale_model.scale
        device = upscale_model.patcher.load_device
        memory = (512 * 512 * 3) * 4 * max(scale, 1.0) * 384.0 + frames_at_once * height * width * 3 * 4 * max(scale, 1.0)
        mm.load_models_gpu([upscale_model.patcher], memory_required=memory, force_full_load=True)

        out = torch.empty((n, out_h, out_w, 3), dtype=torch.float16, device=mm.intermediate_device())
        pbar = comfy.utils.ProgressBar(n)
        tile = 512
        for start in range(0, n, frames_at_once):
            mm.throw_exception_if_processing_interrupted()
            x = images[start:start + frames_at_once].to(device, torch.float32).movedim(-1, 1)
            while True:
                try:
                    up = comfy.utils.tiled_scale(x, lambda a: upscale_model(a.float()), tile_x=tile, tile_y=tile,
                                                 overlap=32, upscale_amount=scale, output_device=device)
                    break
                except Exception as e:
                    mm.raise_non_oom(e)
                    tile //= 2
                    if tile < 128:
                        raise e
            up = F.interpolate(up.to(torch.float32), size=(out_h, out_w), mode="bicubic", antialias=True).clamp_(0, 1)
            if strength < 1:
                base = F.interpolate(x, size=(out_h, out_w), mode="bicubic", antialias=True).clamp_(0, 1)
                up = base + (up - base) * strength
            if texture_from is not None:
                take = texture_from[start:start + x.shape[0], :, :, :3].to(device, torch.float32).movedim(-1, 1)
                up = _restore_texture(up, take, texture_strength)
                del take
            out[start:start + x.shape[0]] = up.movedim(1, -1).to(out.device, out.dtype)
            pbar.update(x.shape[0])
            del x, up
        return (out,)


def _sharpen(x, strength, limit=0.08):
    """x: BCHW 0-1. Lifts fine and medium luma detail, same change on R, G and B so hue stays. The tanh caps how far
    any pixel moves, which is what keeps hard edges from growing halos."""
    luma = (x * LUMA.to(x)).sum(1, keepdim=True)
    detail = 0.8 * (luma - _blur(luma, 0.8)) + 0.45 * (luma - _blur(luma, 2.5))
    return (x + strength * limit * torch.tanh(detail / limit)).clamp_(0, 1)


def _match_color(x, transform, strength):
    """x: BCHW 0-1 on the GPU, transform from ColorTransfer._build_lab_transform. Same steps as Transfer Color's loop."""
    import kornia
    lab = kornia.color.rgb_to_lab(x)
    b, c, h, w = lab.shape
    fixed = torch.cat([transform(lab[i].view(c, -1), frame_idx=0).view(1, c, h, w) for i in range(b)])
    if strength < 1:
        fixed = torch.lerp(lab, fixed, strength)
    return kornia.color.lab_to_rgb(fixed).clamp_(0, 1)


def _contrast_bands(x, sigmas):
    luma = (x * LUMA.to(x)).sum(1, keepdim=True)
    blurs = [_blur(luma, s) for s in sigmas]
    return [a - b for a, b in zip(blurs[:-1], blurs[1:])]


def _contrast_gains(images, take, sigmas, device, transform, color_strength, amount, samples=12):
    """One gain per band for the whole clip, so nothing flickers. Gains only lower contrast, never raise it."""
    n, height, width = images.shape[:3]
    up = torch.zeros(len(sigmas) - 1, device=device)
    draft = torch.zeros(len(sigmas) - 1, device=device)
    for i in torch.linspace(0, n - 1, min(samples, n)).long().tolist():
        x = images[i:i + 1].to(device, torch.float32).movedim(-1, 1)
        if transform is not None:
            x = _match_color(x, transform, color_strength)
        t = take[min(i, take.shape[0] - 1):][:1, :, :, :3].to(device, torch.float32).movedim(-1, 1)
        t = F.interpolate(t, size=(height, width), mode="bicubic", antialias=True).clamp_(0, 1)
        up += torch.stack([b.square().mean() for b in _contrast_bands(x, sigmas)])
        draft += torch.stack([b.square().mean() for b in _contrast_bands(t, sigmas)])
        del x, t
    # Measured on takes 37 and 52: the bands overlap, so power 1.5 is what lands on the take's contrast at amount 1.
    return ((draft / up).sqrt().clamp(0.8, 1.0) ** (1.5 * amount)).tolist()


class H3DetailSharpen:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                   "tooltip": "1 = tested setting, 0 = off. Lower it if skin looks gritty."}),
            "output_scale": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 2.0, "step": 0.05,
                                       "tooltip": "Final size. 1.0 = same size. Adds pixels, not detail."}),
            "frames_at_once": ("INT", {"default": 8, "min": 1, "max": 64,
                                       "tooltip": "Frames sent to the GPU at once. Lower if VRAM is tight."}),
        }, "optional": {
            "color_from": ("IMAGE", {"tooltip": "The take before pass 2. Colours are matched to it first. Leave empty to skip."}),
            "color_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                         "tooltip": "1 = full match, as Transfer Color strength 1. 0 = off."}),
            "contrast_match": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                         "tooltip": "Needs color_from. 1 = the take's shape contrast, fine detail kept. 0 = off. Over 1 looks flat."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "sharpen"
    CATEGORY = "image/postprocessing"
    DESCRIPTION = "Sharpens real footage without an upscale model, so skin and surfaces keep their texture (low RAM)."

    def sharpen(self, images, strength, output_scale, frames_at_once, color_from=None, color_strength=1.0, contrast_match=0.0):
        take = color_from
        if color_strength <= 0:
            color_from = None
        if strength <= 0 and output_scale <= 1 and color_from is None and (take is None or contrast_match <= 0):
            return (images,)
        images = images[..., :3]
        n, height, width = images.shape[:3]
        out_h = max(2, round(height * output_scale / 2) * 2)
        out_w = max(2, round(width * output_scale / 2) * 2)
        device = mm.get_torch_device()
        transform = None
        if color_from is not None:
            from comfy_extras.nodes_post_processing import ColorTransfer
            transform = ColorTransfer._build_lab_transform(images, color_from[..., :3], device, "uniform", 0, is_reinhard=False)
        gains = None
        if take is not None and contrast_match > 0:
            k = min(height, width) / 1440  # bands were measured on 1440p frames
            sigmas = [max(1.0, s * k) for s in (8, 16, 32, 64)]
            gains = _contrast_gains(images, take, sigmas, device, transform, color_strength, contrast_match)
            print(f"[H3DetailSharpen] contrast_match gains {[round(g, 3) for g in gains]}")
        out = torch.empty((n, out_h, out_w, 3), dtype=torch.float16, device=mm.intermediate_device())
        pbar = comfy.utils.ProgressBar(n)
        for start in range(0, n, frames_at_once):
            mm.throw_exception_if_processing_interrupted()
            x = images[start:start + frames_at_once].to(device, torch.float32).movedim(-1, 1)
            count = x.shape[0]
            if transform is not None:
                x = _match_color(x, transform, color_strength)
            if gains is not None:
                bands = _contrast_bands(x, sigmas)
                x = (x + sum((g - 1) * b for g, b in zip(gains, bands))).clamp_(0, 1)
                del bands
            if (out_h, out_w) != (height, width):
                x = F.interpolate(x, size=(out_h, out_w), mode="bicubic", antialias=True).clamp_(0, 1)
            if strength > 0:
                x = _sharpen(x, strength)
            out[start:start + count] = x.movedim(1, -1).to(out.device, out.dtype)
            pbar.update(count)
            del x
        return (out,)


class H3AnimeFinish:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "upscale_model": ("UPSCALE_MODEL",),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                   "tooltip": "Mix with the frames before the model. 1 = cleanest lines. Backgrounds look too smooth? Try 0.7."}),
            "sharpen": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                  "tooltip": "Extra sharpen after the model. 0 = off. Lines still soft? Try 0.3."}),
            "frames_at_once": ("INT", {"default": 8, "min": 1, "max": 64,
                                       "tooltip": "Frames sent to the GPU at once. Lower if VRAM is tight."}),
        }, "optional": {
            "color_from": ("IMAGE", {"tooltip": "The take before pass 2. Colours are matched to it first. Leave empty to skip."}),
            "color_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                         "tooltip": "1 = full match, as Transfer Color strength 1. 0 = off."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "finish"
    CATEGORY = "image/upscaling"
    DESCRIPTION = "Clean anime lines with an upscale model plus a colour match to the take, in one float16 buffer (low RAM)."

    def finish(self, images, upscale_model, strength, sharpen, frames_at_once, color_from=None, color_strength=1.0):
        if color_strength <= 0:
            color_from = None
        images = images[..., :3]
        n, height, width = images.shape[:3]
        scale = upscale_model.scale
        device = upscale_model.patcher.load_device
        transform = None
        if color_from is not None:
            from comfy_extras.nodes_post_processing import ColorTransfer
            transform = ColorTransfer._build_lab_transform(images, color_from[..., :3], device, "uniform", 0, is_reinhard=False)
        memory = (512 * 512 * 3) * 4 * max(scale, 1.0) * 384.0 + frames_at_once * height * width * 3 * 4 * max(scale, 1.0)
        mm.load_models_gpu([upscale_model.patcher], memory_required=memory, force_full_load=True)

        out = torch.empty((n, height, width, 3), dtype=torch.float16, device=mm.intermediate_device())
        pbar = comfy.utils.ProgressBar(n)
        tile = 512
        for start in range(0, n, frames_at_once):
            mm.throw_exception_if_processing_interrupted()
            x = images[start:start + frames_at_once].to(device, torch.float32).movedim(-1, 1)
            count = x.shape[0]
            if transform is not None:
                x = _match_color(x, transform, color_strength)
            while True:
                try:
                    up = comfy.utils.tiled_scale(x, lambda a: upscale_model(a.float()), tile_x=tile, tile_y=tile,
                                                 overlap=32, upscale_amount=scale, output_device=device)
                    break
                except Exception as e:
                    mm.raise_non_oom(e)
                    tile //= 2
                    if tile < 128:
                        raise e
            up = F.interpolate(up.to(torch.float32), size=(height, width), mode="bicubic", antialias=True).clamp_(0, 1)
            if strength < 1:
                up = x + (up - x) * strength
            if sharpen > 0:
                up = _sharpen(up, sharpen)
            out[start:start + count] = up.movedim(1, -1).to(out.device, out.dtype)
            pbar.update(count)
            del x, up
        return (out,)


class H3PixelUpscaleLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT",),
            "vae": ("VAE",),
            "width": ("INT", {"default": 2400, "min": 64, "max": 8192, "step": 16}),
            "height": ("INT", {"default": 1344, "min": 64, "max": 8192, "step": 16}),
            "sharpen": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 2.0, "step": 0.05,
                                  "tooltip": "Sharpened before encoding, so pass 2 starts from crisp pixels. 0 = soft result."}),
            "frames_at_once": ("INT", {"default": 8, "min": 1, "max": 64,
                                       "tooltip": "Frames sent to the GPU at once. Lower if VRAM is tight."}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "upscale"
    CATEGORY = "latent"
    DESCRIPTION = ("Decode, resize and sharpen the frames, encode again: a VAE upscale of an H3 AV latent. Stays closer "
                   "to the take than a latent upscaler. The audio stream is untouched.")

    def upscale(self, latent, vae, width, height, sharpen, frames_at_once):
        video, audio = latent["samples"].unbind()
        images = _decode_fp16(vae, latent)[..., :3]
        n = images.shape[0]
        device = mm.get_torch_device()
        frames = torch.empty((n, height, width, 3), dtype=torch.float16, device=mm.intermediate_device())
        for start in range(0, n, frames_at_once):
            mm.throw_exception_if_processing_interrupted()
            x = images[start:start + frames_at_once].to(device, torch.float32).movedim(-1, 1)
            count = x.shape[0]
            x = F.interpolate(x, size=(height, width), mode="bicubic", antialias=True).clamp_(0, 1)
            if sharpen > 0:
                x = _sharpen(x, sharpen)
            frames[start:start + count] = x.movedim(1, -1).to(frames.device, frames.dtype)
            del x
        del images
        gc.collect()
        mm.unload_all_models()
        mm.soft_empty_cache()
        encoded = vae.encode(frames)
        del frames
        if encoded.ndim == 4:
            encoded = encoded.unsqueeze(0).movedim(1, 2)
        encoded = encoded[:, :, :video.shape[2]].to(video.device, video.dtype)
        out = dict(latent)
        out["samples"] = comfy.nested_tensor.NestedTensor((encoded, audio))
        return (out,)


class H3RelayLatent:
    _sr = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT", {"tooltip": "The take. Its audio stream is kept as it is."}),
            "images": ("IMAGE", {"tooltip": "The take's decoded frames."}),
            "vae": ("VAE", {"tooltip": "taeh3 is enough, the redraw comes after."}),
            "width": ("INT", {"default": 1920, "min": 64, "max": 8192, "step": 16}),
            "height": ("INT", {"default": 1088, "min": 64, "max": 8192, "step": 16}),
            "frames_at_once": ("INT", {"default": 1, "min": 1, "max": 8,
                                       "tooltip": "Frames in AnimeSR at once. Each one needs about 3.5 GB at 1920x1088 and "
                                                  "6 GB at 1440p, outside ComfyUI's memory management. 8 needs a 32 GB card "
                                                  "and on 16 GB it pages until the driver resets."}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "relay"
    CATEGORY = "latent"
    DESCRIPTION = ("AnimeSR upscale of the take's frames + taeh3 encode, in one float16 buffer. Feed the result to a redraw "
                   "from sigma 0.60 with no latent upscaler. Needs the ComfyUI-H3-RelayHires pack.")

    def relay(self, latent, images, vae, width, height, frames_at_once):
        animesr = next((m for name, m in list(sys.modules.items())
                        if name.endswith(".animesr") and hasattr(m, "upscale_frames")), None)
        if animesr is None:
            raise RuntimeError("H3 Relay Latent needs the ComfyUI-H3-RelayHires pack")
        video, audio = latent["samples"].unbind()
        device = mm.get_torch_device()
        key = str(device)
        # the decode leaves 5 GB of VAE on the card and AnimeSR's memory is not counted by ComfyUI
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()
        if key not in self._sr:
            self._sr.clear()
            path = os.path.join(os.path.dirname(animesr.__file__), "models", "animesr_v1.safetensors")
            self._sr[key] = animesr.load(path, device)
        n = images.shape[0]
        frames = torch.empty((n, height, width, 3), dtype=torch.float16, device=mm.intermediate_device())
        for start in range(0, n, frames_at_once):
            mm.throw_exception_if_processing_interrupted()
            x = images[start:start + frames_at_once, :, :, :3]
            count = x.shape[0]
            frames[start:start + count] = animesr.upscale_frames(self._sr[key], x, (height, width), batch=count).to(
                frames.device, frames.dtype)
        mm.soft_empty_cache()
        encoded = vae.encode(frames)
        del frames
        gc.collect()
        if encoded.ndim == 4:
            encoded = encoded.unsqueeze(0).movedim(1, 2)
        if encoded.shape[2] != video.shape[2]:
            raise ValueError("taeh3 made %d latent frames from %d frames, the take has %d" % (encoded.shape[2], n, video.shape[2]))
        out = dict(latent)
        out["samples"] = comfy.nested_tensor.NestedTensor((encoded.to(video.device, video.dtype), audio))
        return (out,)


class H3FaceKeepAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"face_latent": ("LATENT",), "video_latent": ("LATENT",)}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "keep"
    CATEGORY = "MiniMax H3/Face Refine"
    DESCRIPTION = "Copies the finished video's audio into the face pass latent, so the re-drawn mouths follow the speech."

    def keep(self, face_latent, video_latent):
        face = face_latent["samples"].unbind()
        audio = video_latent["samples"].unbind()[1]
        out = dict(face_latent)
        out["samples"] = comfy.nested_tensor.NestedTensor((face[0], audio.to(face[1].device, face[1].dtype)))
        return (out,)


def _boxes_overlap(a, b):
    x = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    y = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(x, 0.0) * max(y, 0.0) / max(min(a[2] * a[3], b[2] * b[3]), 1e-6)


class H3FaceShotFilter:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "transform": ("H3FACEXFORM",),
            "max_face_px": ("FLOAT", {"default": 180.0, "min": 16.0, "max": 2000.0, "step": 1.0,
                                      "tooltip": "Shots whose face is taller than this keep their original pixels."}),
            "min_face_px": ("FLOAT", {"default": 40.0, "min": 0.0, "max": 2000.0, "step": 1.0,
                                      "tooltip": "Shots whose face is shorter than this keep their original pixels, so background people are left alone."}),
        }, "optional": {
            "done_transform": ("H3FACEXFORM", {"tooltip": "The pass before this one. Shots where this pass found the same face are skipped."}),
        }}

    RETURN_TYPES = ("H3FACEXFORM", "BOOLEAN", "STRING")
    RETURN_NAMES = ("transform", "has_work", "report")
    FUNCTION = "filter"
    CATEGORY = "MiniMax H3/Face Refine"
    DESCRIPTION = "Leaves out shots with no small face to fix, so close-ups are not softened and a lone face is not refined twice."

    def filter(self, transform, max_face_px, min_face_px=40.0, done_transform=None):
        out = dict(transform)
        weights, absent = list(transform["weights"]), list(transform["absent"])
        detected, boxes = transform["detected"], transform["boxes"]
        factor = transform["crop_factor"]
        lines, kept = [], 0
        for a, b in transform["segments"]:
            frames = [i for i in range(a, b) if detected[i]]
            if frames:
                face = sorted(boxes[i][3] / factor for i in frames)[len(frames) // 2]
                why = f"face {face:.0f} px, kept"
                if face > max_face_px:
                    why = f"face {face:.0f} px, skipped (big enough already)"
                elif face < min_face_px:
                    why = f"face {face:.0f} px, skipped (background person)"
                elif done_transform is not None:
                    same = sum(_boxes_overlap(_face_box(transform, i), _face_box(done_transform, i)) > 0.5 for i in frames)
                    if same * 2 > len(frames):
                        why = f"face {face:.0f} px, skipped (same face as the pass before)"
            else:
                why = "no face, skipped"
            if why.endswith("kept"):
                kept += 1
            else:
                for i in range(a, b):
                    weights[i], absent[i] = 0.0, True
            lines.append(f"frames {a}-{b - 1}: {why}")
        out["weights"], out["absent"] = weights, absent
        report = f"{kept}/{len(transform['segments'])} shots refined\n" + "\n".join(lines)
        print("[H3FaceShotFilter] " + report)
        return (out, any(w > 0 for w in weights), report)


def _face_box(transform, i):
    x, y, bw, bh = transform["boxes"][i]
    cw, ch = transform["canvas"]
    fx, fy, fw, fh = transform["face_rect"][i]
    return (x + fx / cw * bw, y + fy / ch * bh, fw / cw * bw, fh / ch * bh)


class H3FaceLoadVideoLowRam:
    """Decode a video straight into half-precision frames at the face-pass size, plus its audio.

    A 15 s 2K clip is ~9 GB as the float32 IMAGE that Get Video Components returns, and every
    face pass that pastes faces back makes another full copy. In float16 each copy is half that,
    so two face passes at 2K fit in 24 GB of RAM.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO",),
            "work_long_side": ("INT", {"default": 1920, "min": 0, "max": 3840, "step": 2,
                                       "tooltip": "Long side of the frames the faces are pasted into. "
                                                  "1920 = 2K (default). 0 = keep the video's own size. "
                                                  "Smaller videos are enlarged (lanczos) to this size first."}),
        }}

    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "width", "height", "frame_count", "report")
    FUNCTION = "load"
    CATEGORY = "MiniMax H3/Face Refine"
    DESCRIPTION = ("Loads a video for the 2K face pass: frames in float16 (half the RAM), resized so the "
                   "long side is work_long_side, plus the video's audio (silence if it has none).")

    def load(self, video, work_long_side):
        import av
        import numpy as np

        src = video.get_stream_source()
        if hasattr(src, "seek"):
            src.seek(0)
        frames = []
        with av.open(src) as box:
            vs = box.streams.video[0]
            vs.thread_type = "AUTO"
            rate = vs.average_rate or vs.guessed_rate or 24
            fps = float(rate)
            w0, h0 = vs.codec_context.width, vs.codec_context.height
            long0 = max(w0, h0)
            if work_long_side and long0 != work_long_side:
                s = work_long_side / long0
                w = max(2, int(round(w0 * s / 2)) * 2)
                h = max(2, int(round(h0 * s / 2)) * 2)
            else:
                w, h = w0 - (w0 % 2), h0 - (h0 % 2)
            pbar = comfy.utils.ProgressBar(max(int(vs.frames or 0), 1))
            for fr in box.decode(vs):
                mm.throw_exception_if_processing_interrupted()
                if (fr.width, fr.height) != (w, h):
                    fr = fr.reformat(width=w, height=h, format="rgb24", interpolation="LANCZOS")
                    arr = fr.to_ndarray()
                else:
                    arr = fr.to_ndarray(format="rgb24")
                frames.append(torch.from_numpy(np.ascontiguousarray(arr)))
                pbar.update(1)
        if not frames:
            raise ValueError("The video has no frames.")
        n = len(frames)
        images = torch.empty((n, h, w, 3), dtype=torch.float16)
        for i in range(n):
            images[i] = frames[i].to(torch.float16).div_(255.0)
            frames[i] = None
        del frames
        gc.collect()

        audio = None
        if hasattr(src, "seek"):
            src.seek(0)
        with av.open(src) as box:
            if box.streams.audio:
                st = box.streams.audio[0]
                sr = int(st.codec_context.sample_rate or st.rate or 48000)
                res = av.AudioResampler(format="fltp", layout="stereo", rate=sr)
                parts = []
                for fr in box.decode(st):
                    for o in res.resample(fr):
                        parts.append(o.to_ndarray())
                for o in res.resample(None):
                    parts.append(o.to_ndarray())
                if parts:
                    wav = torch.from_numpy(np.concatenate(parts, axis=1).astype(np.float32))
                    audio = {"waveform": wav.unsqueeze(0), "sample_rate": sr}
        silent = audio is None
        if silent:
            sr = 48000
            audio = {"waveform": torch.zeros((1, 2, max(1, int(round(n / fps * sr))))), "sample_rate": sr}

        report = (f"{n} frames, {fps:.3f} fps, {w0}x{h0} -> {w}x{h} (float16, "
                  f"{images.numel() * 2 / 2**30:.1f} GB)"
                  + (", no audio track: silence used" if silent else f", audio {audio['sample_rate']} Hz"))
        print("[H3FaceLoadVideoLowRam] " + report)
        return (images, audio, fps, w, h, n, report)


class H3FaceTrackCropLowRam:
    """H3 Face Track + Crop with the full-size preview dropped after the run.

    The stock node returns a preview that is a full copy of the video (4 GB for 15 s at 2K in
    float16), and ComfyUI keeps it for the whole run. Same inputs, same outputs, same crops;
    only the preview output is cut down to the first frame.
    """

    @staticmethod
    def _base():
        import nodes
        cls = nodes.NODE_CLASS_MAPPINGS.get("H3FaceTrackCrop")
        if cls is None:
            raise RuntimeError("H3FaceTrackCrop not found: install ComfyUI-H3-FaceRefine.")
        return cls

    @classmethod
    def INPUT_TYPES(cls):
        return cls._base().INPUT_TYPES()

    RETURN_TYPES = ("IMAGE", "H3FACEXFORM", "IMAGE", "STRING", "INT", "INT", "INT")
    RETURN_NAMES = ("crops", "transform", "preview", "report", "canvas_w", "canvas_h", "frame_count")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Face Refine"
    DESCRIPTION = "H3 Face Track + Crop, keeping only the first preview frame so a 2K video is not held twice in RAM."

    def run(self, **kwargs):
        out = list(self._base()().run(**kwargs))
        out[2] = out[2][:1].clone()
        gc.collect()
        return tuple(out)


def _pick_video_dir():
    import folder_paths
    return os.path.join(folder_paths.get_output_directory(), "video")


def _pick_video_list():
    d = _pick_video_dir()
    try:
        files = [f for f in os.listdir(d) if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm"))]
    except OSError:
        files = []
    files.sort(key=lambda f: os.path.getmtime(os.path.join(d, f)), reverse=True)
    return files


def _pick_video_resolve(video):
    d = _pick_video_dir()
    if video == "latest":
        files = _pick_video_list()
        up = [f for f in files if "_UPSCALED" in f]
        if not (up or files):
            raise ValueError("No videos in " + d)
        video = (up or files)[0]
    path = os.path.join(d, video)
    if not os.path.isfile(path):
        raise ValueError("Video not found: " + path)
    return path


class H3PickVideoLowRam(H3FaceLoadVideoLowRam):
    """Pick a finished video from ComfyUI's output/video folder (newest first), like the take picker."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": (["latest"] + _pick_video_list(), {
                "tooltip": "latest = your newest _UPSCALED video. Or pick any video from output/video (newest first). "
                           "Press R to refresh the list after making a new video."}),
            "work_long_side": ("INT", {"default": 1920, "min": 0, "max": 3840, "step": 2,
                                       "tooltip": "1920 = 2K (default). 0 = keep the video's own size."}),
        }}

    @classmethod
    def IS_CHANGED(cls, video, work_long_side):
        try:
            p = _pick_video_resolve(video)
            return f"{p}|{os.path.getmtime(p)}|{work_long_side}"
        except Exception:
            return float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, video, work_long_side):
        return True

    FUNCTION = "pick"
    DESCRIPTION = "Pick a finished video (newest first, latest = newest _UPSCALED) and load it for the face pass: frames in float16 + audio."

    def pick(self, video, work_long_side):
        path = _pick_video_resolve(video)
        print("[H3PickVideoLowRam] " + path)

        class _Src:
            def get_stream_source(self_inner):
                return path
        return self.load(_Src(), work_long_side)


class H3FaceMaskKeepMouth:
    """Paste mask for H3FaceStitch that refines the upper face (eyes, brows, nose, cheeks,
    hairline) but keeps the MOUTH, CHIN and JAW from the frames being refined.

    Why: the face pass locks the whole soundtrack into every face crop, so H3 lip-syncs
    whichever face it redraws - a person who is silent in the video starts talking, and a
    small face gets a new smile. Keeping the lower face from the upscaled video keeps every
    mouth exactly as it was, while the eyes and skin still get the 2K redraw.

    Built from the transform's per-frame face rect (canvas space, centred in the crop).
    Output masks are 1/4 canvas size (H3FaceStitch resizes them), so 15 s costs ~50 MB.
    Wire into H3FaceStitch.masks and set the stitch's mask_dilation to 0 (dilation is here).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "transform": ("H3FACEXFORM",),
            "dilation": ("INT", {"default": 120, "min": 0, "max": 400, "step": 2,
                "tooltip": "Grow the face ellipse, in canvas px (same as the stitch's old mask_dilation)."}),
            "keep_mouth": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "1 = mouth, chin and jaw come 100% from the upscaled video (lip-sync can never change). 0 = old behaviour (whole face redrawn)."}),
            "mouth_top": ("FLOAT", {"default": 0.58, "min": 0.3, "max": 0.9, "step": 0.01,
                "tooltip": "Where the kept lower face starts, as a fraction of face height from the top of the face box (0.58 = just under the nose)."}),
            "mouth_width": ("FLOAT", {"default": 0.62, "min": 0.3, "max": 1.2, "step": 0.01,
                "tooltip": "Half-width of the kept lower face, as a fraction of face width (0.62 covers the mouth in profile too)."}),
            "soft": ("FLOAT", {"default": 0.18, "min": 0.0, "max": 0.6, "step": 0.01,
                "tooltip": "Soft edge of the kept zone, as a fraction of its size. The stitch feather softens it further."}),
        }}

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("masks",)
    FUNCTION = "build"
    CATEGORY = "MiniMax H3/Face Refine"
    DESCRIPTION = "Face paste mask that keeps the mouth/chin/jaw from the source frames (no lip-sync changes)."

    def build(self, transform, dilation, keep_mouth, mouth_top, mouth_width, soft):
        cw, ch = transform["canvas"]
        rects = transform.get("face_rect") or []
        n = len(transform.get("boxes", rects))
        q = 4
        mw, mh = max(1, int(cw) // q), max(1, int(ch) // q)
        yy = (torch.arange(mh, dtype=torch.float32).view(-1, 1) + 0.5) * (ch / mh)
        xx = (torch.arange(mw, dtype=torch.float32).view(1, -1) + 0.5) * (cw / mw)
        out = torch.zeros((n, mh, mw), dtype=torch.float32)
        d = float(dilation)
        for i in range(n):
            fx, fy, fw, fh = rects[i] if i < len(rects) else (cw * 0.25, ch * 0.25, cw * 0.5, ch * 0.5)
            fw = max(float(fw), 1.0); fh = max(float(fh), 1.0)
            cx, cy = fx + fw / 2.0, fy + fh / 2.0
            rx, ry = fw / 2.0 + d, fh / 2.0 + d
            face = ((((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0).float()
            # kept lower face: ellipse from mouth_top down past the chin into the neck
            top = fy + float(mouth_top) * fh
            kry = 0.5 * fh + d * 0.5
            kcy = top + kry
            krx = float(mouth_width) * fw
            r = torch.sqrt(((xx - cx) / krx) ** 2 + ((yy - kcy) / kry) ** 2)
            if soft > 0:
                keep = ((1.0 + soft / 2.0 - r) / soft).clamp(0, 1)
            else:
                keep = (r <= 1.0).float()
            # everything straight below the kept zone's centre stays original too (jaw/neck)
            below = ((yy >= kcy) & ((xx - cx).abs() <= krx)).float()
            keep = torch.maximum(keep, below)
            out[i] = face * (1.0 - float(keep_mouth) * keep)
        print(f"[H3FaceMaskKeepMouth] {n} masks, keep_mouth={keep_mouth}, mouth_top={mouth_top}")
        return (out,)


class H3FaceMouthFollow:
    """Full-face 2K redraw that FOLLOWS the video's own mouth instead of re-lip-syncing it.

    The face pass locks the whole soundtrack into every face crop and redraws from a high
    noise level (0.866), so H3 invents mouth movement for whoever it redraws: a silent person
    starts talking and a small face gets a new smile.

    This patches the model so that, inside the lower face (mouth, lips, chin, jaw), the
    sampler HOLDS the crop's own content while sigma is above `mouth_start_sigma`. The mouth
    region therefore enters the redraw only at that lower noise level: its shape and motion
    (open / closed, every syllable) come from your upscaled video, and the remaining steps
    still redraw it at full detail together with the rest of the face. Eyes, nose, skin and
    hair get the full-strength redraw as before. Everything is pasted back as the full face.

    Wire: H3PerFrameDenoise.model -> this -> BasicGuider. av_latent = PerFrameDenoise.av_latent.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "av_latent": ("LATENT",),
            "transform": ("H3FACEXFORM",),
            "mouth_start_sigma": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "The mouth area is held to your video above this noise level and redrawn below it. 0.6 with the 0.866/0.8/0.571/0.333 face sigmas = mouth shape from the video, last 2 steps add the detail. Lower = mouth changes even less (less detail). 1.0 = off (old behaviour)."}),
            "mouth_top": ("FLOAT", {"default": 0.55, "min": 0.3, "max": 0.9, "step": 0.01,
                "tooltip": "Top of the held zone as a fraction of face height from the top of the face box (0.55 = just under the nose)."}),
            "mouth_width": ("FLOAT", {"default": 0.65, "min": 0.3, "max": 1.2, "step": 0.01,
                "tooltip": "Half-width of the held zone as a fraction of face width (0.65 also covers the mouth on side views)."}),
            "chin_bottom": ("FLOAT", {"default": 1.3, "min": 0.9, "max": 2.0, "step": 0.05,
                "tooltip": "Bottom of the held zone as a fraction of face height (1.0 = bottom of the face box; 1.3 includes the jaw when it drops)."}),
        }}

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = "MiniMax H3/Face Refine"
    DESCRIPTION = "Face pass keeps each mouth's shape/motion from the video (no new lip-sync), still full-face detail."

    def patch(self, model, av_latent, transform, mouth_start_sigma, mouth_top, mouth_width, chin_bottom):
        samples = av_latent["samples"]
        video = samples.unbind()[0] if hasattr(samples, "unbind") and (
            isinstance(samples, comfy.nested_tensor.NestedTensor) or getattr(samples, "is_nested", False)) else samples
        T, Hl, Wl = int(video.shape[-3]), int(video.shape[-2]), int(video.shape[-1])
        cw, ch = transform["canvas"]
        rects = transform.get("face_rect") or []
        K = len(rects)
        if K == 0 or mouth_start_sigma >= 1.0:
            print("[H3FaceMouthFollow] off (no faces or mouth_start_sigma >= 1)")
            return (model,)
        sx, sy = Wl / float(cw), Hl / float(ch)
        zone = torch.zeros((1, 1, T, Hl, Wl), dtype=torch.float32)

        def frames_of(t):
            if t == 0:
                return [0]
            return list(range(4 * t - 3, 4 * t + 1))

        for t in range(T):
            for f in frames_of(t):
                fx, fy, fw, fh = rects[min(f, K - 1)]
                cx = fx + fw / 2.0
                x0 = int(math.floor((cx - mouth_width * fw) * sx)) - 1
                x1 = int(math.ceil((cx + mouth_width * fw) * sx)) + 1
                y0 = int(math.floor((fy + mouth_top * fh) * sy)) - 1
                y1 = int(math.ceil((fy + chin_bottom * fh) * sy)) + 1
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(Wl, x1), min(Hl, y1)
                if x1 > x0 and y1 > y0:
                    zone[0, 0, t, y0:y1, x0:x1] = 1.0
        # one latent frame of slack either side (fast head turns)
        zone = torch.maximum(zone, torch.maximum(torch.roll(zone, 1, 2), torch.roll(zone, -1, 2)))
        cover = float(zone.mean())

        m = model.clone()
        base = m.model
        prev = m.model_options.get("denoise_mask_function")
        start = float(mouth_start_sigma)
        cache = {}

        def fn(sigma, denoise_mask, extra_options):
            if prev is not None:
                denoise_mask = prev(sigma, denoise_mask, extra_options)
            if float(sigma.max()) <= start:
                return denoise_mask
            shapes = getattr(base, "latent_shapes", None)
            if not shapes or len(shapes) < 2:
                return denoise_mask
            parts = comfy.utils.unpack_latents(denoise_mask, shapes)
            v = parts[0]
            if tuple(v.shape[-3:]) != (T, Hl, Wl):
                if "warned" not in cache:
                    print(f"[H3FaceMouthFollow] mask shape {tuple(v.shape)} != zone {(T, Hl, Wl)}; skipped")
                    cache["warned"] = True
                return denoise_mask
            key = (v.device, v.dtype)
            if key not in cache:
                cache[key] = zone.to(v.device, v.dtype)
            parts[0] = v * (1.0 - cache[key])
            return comfy.utils.pack_latents(parts)[0]

        m.set_model_denoise_mask_function(fn)
        print(f"[H3FaceMouthFollow] mouth held above sigma {start}: {T} latent frames, {Wl}x{Hl} cells, "
              f"zone covers {cover * 100:.1f}% of the crop latents")
        return (m,)


class H3FaceCropFromReference:
    """Face-pass crops taken from your PREVIEW video for small faces.

    The 2K upscale redraw changes SMALL faces (about 50-110 px): a closed-eye laugh can come
    out as open eyes and a small 'o' mouth. The face pass then refines that wrong face. This
    node re-cuts the face crops from the reference video (the preview you approved), using the
    tracker's exact boxes, and uses them for small faces. Large faces keep the upscaled crop.
    The redraw adds the 2K detail; the expression and mouth come from your preview.

    reference_images can be any size (the 1376x768 preview); boxes are scaled to it.
    Output is float16 to save RAM (the VAE converts it anyway).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "crops": ("IMAGE",),
            "transform": ("H3FACEXFORM",),
            "reference_images": ("IMAGE",),
            "preview_below_px": ("FLOAT", {"default": 130.0, "min": 0.0, "max": 1000.0, "step": 1.0,
                "tooltip": "Faces at or below this height (2K px) are cut 100% from the preview video."}),
            "upscale_above_px": ("FLOAT", {"default": 180.0, "min": 0.0, "max": 1000.0, "step": 1.0,
                "tooltip": "Faces at or above this height (2K px) keep the upscaled crop. In between: a smooth mix."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("crops", "report")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Face Refine"
    DESCRIPTION = "Cut the face-pass crops from the preview video for small faces (keeps the preview's expression)."

    def run(self, crops, transform, reference_images, preview_below_px, upscale_above_px):
        boxes = transform["boxes"]
        W, H = transform["src_size"]
        cw, ch = transform["canvas"]
        cf = float(transform.get("crop_factor", 3.0)) or 3.0
        source = transform.get("source") or list(range(len(boxes)))
        K = min(len(boxes), crops.shape[0])
        R = reference_images.shape[0]
        lo, hi = float(preview_below_px), max(float(upscale_above_px), float(preview_below_px) + 1e-3)
        wts = []
        for i in range(K):
            face = float(boxes[i][3]) / cf
            wts.append(min(1.0, max(0.0, (hi - face) / (hi - lo))))
        out = torch.empty((K, int(ch), int(cw), 3), dtype=torch.float16)
        try:
            dev = mm.get_torch_device()
        except Exception:
            dev = torch.device("cpu")
        n_ref = 0
        chunk = 16
        for c0 in range(0, K, chunk):
            mm.throw_exception_if_processing_interrupted()
            c1 = min(K, c0 + chunk)
            base = crops[c0:c1, ..., :3].to(dev, torch.float32)
            w = torch.tensor(wts[c0:c1], device=dev, dtype=torch.float32).view(-1, 1, 1, 1)
            if float(w.max()) > 0:
                idx = [min(int(source[i]) if i < len(source) else i, R - 1) for i in range(c0, c1)]
                ref = reference_images[idx, ..., :3].to(dev, torch.float32).movedim(-1, 1)
                th = torch.zeros((c1 - c0, 2, 3), device=dev, dtype=torch.float32)
                for j, i in enumerate(range(c0, c1)):
                    x, y, bw, bh = (float(v) for v in boxes[i])
                    th[j, 0, 0] = bw / W; th[j, 0, 2] = (2.0 * x + bw) / W - 1.0
                    th[j, 1, 1] = bh / H; th[j, 1, 2] = (2.0 * y + bh) / H - 1.0
                grid = F.affine_grid(th, (c1 - c0, 3, int(ch), int(cw)), align_corners=False)
                rc = F.grid_sample(ref, grid, mode="bilinear", padding_mode="border",
                                   align_corners=False).movedim(1, -1)
                base = base * (1.0 - w) + rc * w
                n_ref += int((w > 0).sum())
            out[c0:c1] = base.clamp(0, 1).to("cpu", torch.float16)
        rep = (f"[H3FaceCropFromReference] {K} crops, {n_ref} taken (fully or partly) from the preview "
               f"(faces <= {lo:.0f}px preview, >= {hi:.0f}px upscale); reference {reference_images.shape[2]}x{reference_images.shape[1]}")
        print(rep)
        return (out, rep)


def _latent_lowpass(x, radius):
    """Gaussian blur over H and W of a [B,C,T,H,W] latent; radius in latent cells (16 px)."""
    b, c, t, h, w = x.shape
    n = max(1, int(math.ceil(radius * 3)))
    g = torch.exp(-0.5 * (torch.arange(-n, n + 1, dtype=x.dtype, device=x.device) / radius) ** 2)
    g = g / g.sum()
    y = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    y = F.conv2d(F.pad(y, (n, n, 0, 0), mode="replicate"), g.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    y = F.conv2d(F.pad(y, (0, 0, n, n), mode="replicate"), g.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return y.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


class H3FaceStructureLock:
    """Face redraw that keeps the head EXACTLY as it is in the 2K frame.

    From high noise H3 redraws the whole head: it turns a profile towards the camera, moves
    the jaw, changes the smile. Pasted back into a frame whose hair, ears and neck still have
    the old pose, that reads as a face sliding up and down on the head.

    At every step this swaps the coarse part of H3's prediction (everything bigger than
    `radius` latent cells, i.e. pose, head shape, where the eyes / nose / mouth / jaw are)
    for the crop's own, and keeps H3's fine part (eye detail, lashes, skin, hair strands,
    teeth). The face gets the 2K detail; its shape and movement stay the video's.
    Same maths as the structure lock in MMH3 Ultimate Upscale.

    Wire: Mouth Follow (or Per-Frame Denoise).model -> this -> BasicGuider.
    av_latent = Per-Frame Denoise av_latent (the encoded crops).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "av_latent": ("LATENT",),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "1 = shape and pose come only from your video, H3 adds fine detail. 0 = off (H3 may turn / move the face)."}),
            "radius": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.25,
                "tooltip": "Size of what is locked, in latent cells (16 px of the 768 face canvas). 1 = everything bigger than ~32 canvas px stays. Higher = H3 may change more."}),
        }}

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = "MiniMax H3/Face Refine"
    DESCRIPTION = "Face pass keeps the head's pose and shape from the video; only fine detail is redrawn (no sliding face)."

    def patch(self, model, av_latent, strength, radius):
        if strength <= 0:
            return (model,)
        samples = av_latent["samples"]
        ref = samples.unbind()[0] if isinstance(samples, comfy.nested_tensor.NestedTensor) else samples
        ref = ref.float()
        base = model.model
        cache = {}

        def fn(args):
            den = args["denoised"]
            shapes = getattr(base, "latent_shapes", None)
            if shapes and len(shapes) > 1:
                parts = comfy.utils.unpack_latents(den, shapes)
            else:
                parts = [den]
            v = parts[0]
            if tuple(v.shape[-3:]) != tuple(ref.shape[-3:]):
                if "warned" not in cache:
                    print(f"[H3FaceStructureLock] latent {tuple(v.shape)} != crops {tuple(ref.shape)}; skipped")
                    cache["warned"] = True
                return den
            key = (v.device, v.dtype)
            if key not in cache:
                cache[key] = ref.to(v.device)
            r = cache[key]
            vf = v.float()
            vf = vf - strength * _latent_lowpass(vf - r.expand_as(vf), radius)
            parts[0] = vf.to(v.dtype)
            return comfy.utils.pack_latents(parts)[0] if len(parts) > 1 else parts[0]

        m = model.clone()
        m.set_model_sampler_post_cfg_function(fn)
        print(f"[H3FaceStructureLock] face shape locked to the video: strength {strength}, radius {radius} cells, crops {tuple(ref.shape)}")
        return (m,)


class H3FaceKeepFrames:
    """Face pass on the refined shots only.

    The shot filter marks close-ups and background faces with weight 0, but H3 still
    redrew the whole clip, so a 15 s video with two close-ups cost the full 362 frames
    per face. This keeps only the shots that will be pasted (cuts between them stay hard
    cuts), pads to H3's 17k+5 frame grid with the last frame (weight 0, never pasted) and
    cuts the matching audio out, so the mouths still follow the speech. The returned
    transform remembers each crop's source frame, so the stitch puts it back in place.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "crops": ("IMAGE",),
            "target_crops": ("IMAGE", {"tooltip": "The tracker's 2K crops (same frames as crops)."}),
            "transform": ("H3FACEXFORM", {"tooltip": "From the shot filter."}),
            "audio": ("AUDIO",),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.001}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "H3FACEXFORM", "AUDIO", "INT", "STRING")
    RETURN_NAMES = ("crops", "target_crops", "transform", "audio", "frame_count", "report")
    FUNCTION = "keep"
    CATEGORY = "MiniMax H3/Face Refine"
    DESCRIPTION = "Face pass only on the shots that get refined (faster), with the matching audio."

    def keep(self, crops, target_crops, transform, audio, fps):
        K = min(crops.shape[0], target_crops.shape[0], len(transform["boxes"]))
        weights = transform["weights"]
        segs = [(int(a), min(K, int(b))) for a, b in transform.get("segments") or [(0, K)] if min(K, int(b)) > int(a)]
        kept_segs = [(a, b) for a, b in segs if any(float(w) > 0 for w in weights[a:b])] or segs[:1]
        idx = [i for a, b in kept_segs for i in range(a, b)]
        n = len(idx)
        pad = (5 - n % 17) % 17
        idx_all = idx + [idx[-1]] * pad

        per_frame = ("boxes", "source", "absent", "weights", "detected", "face_rect")
        new = dict(transform)
        for k in per_frame:
            if k in transform and transform[k] is not None:
                new[k] = [transform[k][i] for i in idx_all]
        new["weights"] = [float(w) for w in new["weights"][:n]] + [0.0] * pad
        new["absent"] = list(new.get("absent", [False] * len(idx_all))[:n]) + [True] * pad
        new["frames"] = len(idx_all)
        new_segs, pos = [], 0
        for a, b in kept_segs:
            new_segs.append((pos, pos + b - a))
            pos += b - a
        if pad:
            new_segs[-1] = (new_segs[-1][0], pos + pad)
        new["segments"] = new_segs

        sel = torch.tensor(idx_all, dtype=torch.long)
        out_crops = crops.index_select(0, sel)
        out_target = target_crops.index_select(0, sel)

        wav, sr = audio["waveform"], int(audio["sample_rate"])
        spf = sr / float(fps)
        parts = []
        src = transform.get("source") or list(range(K))
        for a, b in kept_segs:
            s0, s1 = int(round(src[a] * spf)), int(round((src[b - 1] + 1) * spf))
            parts.append(wav[..., s0:min(s1, wav.shape[-1])])
        parts.append(torch.zeros(wav.shape[:-1] + (int(round(pad * spf)),), dtype=wav.dtype))
        out_audio = {"waveform": torch.cat(parts, dim=-1), "sample_rate": sr}

        rep = (f"[H3FaceKeepFrames] face pass on {n} of {K} frames ({len(kept_segs)} of {len(segs)} shots)"
               + (f" + {pad} padding" if pad else "") + f" -> {len(idx_all)} frames")
        print(rep)
        return (out_crops, out_target, new, out_audio, len(idx_all), rep)


_ALIGN_PTS = list(range(0, 5)) + list(range(12, 48))  # 68-pt jaw sides, brows, nose, eyes (no mouth, no chin)


def _landmarker():
    import folder_paths
    from insightface.model_zoo import get_model
    for root in [folder_paths.models_dir] + list(folder_paths.folder_names_and_paths.get("insightface", ([], None))[0]):
        for p in (os.path.join(root, "insightface", "models", "buffalo_l", "1k3d68.onnx"),
                  os.path.join(root, "models", "buffalo_l", "1k3d68.onnx")):
            if os.path.isfile(p):
                m = get_model(p, providers=["CPUExecutionProvider"])
                m.prepare(ctx_id=-1)
                return m
    raise RuntimeError("1k3d68.onnx (InsightFace buffalo_l) not found in models/insightface/models/buffalo_l")


def _landmarks(lm, img, rect):
    """68 face points in a canvas crop, from a face rect hint. Two passes: the second
    re-centres on the first pass's points, which matters when the face is off-centre."""
    import numpy as np
    from insightface.app.common import Face
    x, y, w, h = rect
    box = np.array([x, y, x + w, y + h], dtype=np.float32)
    for _ in range(2):
        pts = lm.get(img, Face(bbox=box))[:, :2]
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        top = y0 - 0.25 * (y1 - y0)
        box = np.array([x0, top, x1, y1], dtype=np.float32)
    return pts


def _smooth_params(vals, ok, segs, sigma):
    """Fill frames without a measurement from their neighbours, then Gaussian-smooth,
    per shot so nothing is dragged across a cut. vals [K,D]; frames of a shot with no
    measurement at all get the rows given in vals (identity)."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    out = vals.copy()
    for a, b in segs:
        idx = np.arange(a, b)
        good = idx[ok[a:b]]
        if len(good) == 0:
            continue
        for d in range(vals.shape[1]):
            col = np.interp(idx, good, vals[good, d])
            out[a:b, d] = gaussian_filter1d(col, sigma, mode="nearest") if sigma > 0 and b - a > 1 else col
    return out


class H3FaceAlignCrops:
    """Puts each face crop exactly on top of the real face before it is pasted back.

    Two things made the refined face land beside the real one and swim:
    1. The tracker smooths the crop box over ~21 frames, so on a moving head the face is
       NOT in the centre of its crop - but the paste ellipse (and the mouth-follow zone) is
       drawn in the centre. The seam then runs through the face and wanders as the head moves.
    2. H3 redraws the face from high noise (and, for small faces, from the preview frame),
       so the redrawn face sits a few pixels off and slightly bigger/smaller than the face in
       the 2K frame.

    This finds 68 face points (InsightFace 1k3d68, CPU) in the 2K crop and in the crop being
    pasted, fits scale + rotation + shift on eyes, brows, nose and jaw sides (not the mouth,
    which is allowed to move), smooths it lightly per shot and warps the crop onto the real
    face. It also moves the transform's face rect onto the real face, so the paste ellipse and
    the mouth zone follow the face instead of the crop centre. Frames that are not pasted
    (weight 0) are passed through untouched, so close-up shots cost nothing.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "crops": ("IMAGE", {"tooltip": "The crops to move: the preview crops before the redraw, or the decoded redraw before the paste."}),
            "target_crops": ("IMAGE", {"tooltip": "The tracker's crops from the 2K frames (where the face really is)."}),
            "transform": ("H3FACEXFORM",),
            "smooth": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 6.0, "step": 0.25,
                "tooltip": "Gaussian smoothing of the correction over time, in frames. 1 = removes point jitter without lagging behind the face. 0 = raw per frame."}),
            "max_shift": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 1.0, "step": 0.05,
                "tooltip": "Largest believable correction, as a fraction of the face size. Bigger fits are treated as a bad measurement and filled from the neighbouring frames."}),
        }}

    RETURN_TYPES = ("IMAGE", "H3FACEXFORM", "STRING")
    RETURN_NAMES = ("crops", "transform", "report")
    FUNCTION = "align"
    CATEGORY = "MiniMax H3/Face Refine"
    DESCRIPTION = "Moves the face crops (and the paste ellipse) exactly onto the face in the 2K frames, so the refined face does not sit off or swim."

    def align(self, crops, target_crops, transform, smooth, max_shift):
        import cv2
        import numpy as np
        K = min(crops.shape[0], target_crops.shape[0], len(transform["boxes"]))
        cw, ch = transform["canvas"]
        rects = transform.get("face_rect") or [(cw * 0.25, ch * 0.25, cw * 0.5, ch * 0.5)] * K
        weights = transform.get("weights") or [1.0] * K
        detected = transform.get("detected") or [True] * K
        segs = transform.get("segments") or [(0, K)]
        segs = [(max(0, int(a)), min(K, int(b))) for a, b in segs if min(K, int(b)) > max(0, int(a))]
        boxes = transform["boxes"]
        lm = _landmarker()

        def u8(t):
            return cv2.cvtColor((t[..., :3].float().clamp(0, 1) * 255.0).round().byte().cpu().numpy(), cv2.COLOR_RGB2BGR)

        ident = np.array([1.0, 0.0, 0.0, 0.0])
        par = np.tile(ident, (K, 1))
        ok = np.zeros(K, dtype=bool)
        ctr = np.zeros((K, 2))
        ctr_ok = np.zeros(K, dtype=bool)
        bad = 0
        pbar = comfy.utils.ProgressBar(K)
        for i in range(K):
            mm.throw_exception_if_processing_interrupted()
            pbar.update(1)
            if float(weights[i]) <= 0.0 or not detected[i]:
                continue
            fx, fy, fw, fh = rects[i]
            size = max(fw, fh)
            tgt = _landmarks(lm, u8(target_crops[i]), rects[i])
            cx, cy = (fx + fw / 2.0), (fy + fh / 2.0)
            brow, chin = tgt[17:27, 1].mean(), tgt[8, 1]
            tcx = float(np.mean([tgt[0, 0], tgt[16, 0], tgt[27:31, 0].mean()]))
            tcy = float(brow + 0.33 * (chin - brow))
            if abs(tcx - cx) < max_shift * size and abs(tcy - cy) < max_shift * size:
                ctr[i] = (tcx - cx, tcy - cy)
                ctr_ok[i] = True
            mov = _landmarks(lm, u8(crops[i]), (fx + ctr[i, 0], fy + ctr[i, 1], fw, fh))
            M, inl = cv2.estimateAffinePartial2D(mov[_ALIGN_PTS].astype(np.float32), tgt[_ALIGN_PTS].astype(np.float32),
                                                 method=cv2.LMEDS)
            if M is None:
                bad += 1
                continue
            a, b = float(M[0, 0]), float(M[1, 0])
            sc, rot = math.hypot(a, b), math.degrees(math.atan2(b, a))
            # shift of the face centre itself, not of the canvas origin
            mx, my = mov[_ALIGN_PTS].mean(0)
            px = a * mx - b * my + M[0, 2] - mx
            py = b * mx + a * my + M[1, 2] - my
            if abs(sc - 1.0) > 0.2 or abs(rot) > 15.0 or math.hypot(px, py) > max_shift * size:
                bad += 1
                continue
            par[i] = (a, b, M[0, 2], M[1, 2])
            ok[i] = True

        # the points' centre and the detector box centre differ by a fixed amount per person;
        # only the frame-to-frame lag of the smoothed box is wanted, so take each shot's median off
        for a, b in segs:
            sel = np.arange(a, b)[ctr_ok[a:b]]
            if len(sel):
                ctr[sel] -= np.median(ctr[sel], axis=0)
        par = _smooth_params(par, ok, segs, float(smooth))
        ctr = _smooth_params(ctr, ctr_ok, segs, float(smooth))

        out = torch.empty((K,) + tuple(crops.shape[1:3]) + (3,), dtype=crops.dtype)
        shifts = []
        for i in range(K):
            img = crops[i, ..., :3]
            a, b, tx, ty = par[i]
            if float(weights[i]) <= 0.0 or (abs(a - 1) < 1e-4 and abs(b) < 1e-4 and abs(tx) < 1e-3 and abs(ty) < 1e-3):
                out[i] = img
                continue
            M = np.array([[a, -b, tx], [b, a, ty]], dtype=np.float32)
            arr = img.float().cpu().numpy()
            arr = cv2.warpAffine(arr, M, (arr.shape[1], arr.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            out[i] = torch.from_numpy(arr).clamp_(0, 1).to(crops.dtype)
            fx, fy, fw, fh = rects[i]
            mx, my = fx + fw / 2.0, fy + fh / 2.0
            d = math.hypot(a * mx - b * my + tx - mx, b * mx + a * my + ty - my)
            shifts.append((d, d * float(boxes[i][3]) / float(ch)))

        new = dict(transform)
        new["face_rect"] = [(float(r[0]) + float(ctr[i, 0]), float(r[1]) + float(ctr[i, 1]), float(r[2]), float(r[3]))
                            if i < K else tuple(r) for i, r in enumerate(rects)]
        work = sum(1 for i in range(K) if float(weights[i]) > 0.0)
        off = [math.hypot(*ctr[i]) for i in range(K) if ctr_ok[i]]
        rep = (f"[H3FaceAlignCrops] {work}/{K} frames pasted; face found and fitted on {int(ok.sum())} ({bad} rejected, filled from neighbours). "
               + (f"Crop correction: mean {np.mean([s[0] for s in shifts]):.1f} / max {max(s[0] for s in shifts):.1f} canvas px "
                  f"= mean {np.mean([s[1] for s in shifts]):.1f} / max {max(s[1] for s in shifts):.1f} px in the 2K frame. " if shifts else "")
               + (f"Paste ellipse moved onto the face: mean {np.mean(off):.1f} / max {max(off):.1f} canvas px." if off else ""))
        print(rep)
        return (out, new, rep)


NODE_CLASS_MAPPINGS = {"H3LowRamVAEDecode": H3LowRamVAEDecode, "H3LTXPixelUpscale": H3LTXPixelUpscale, "H3LTXFrames": H3LTXFrames, "H3LTXEncode": H3LTXEncode, "H3FreeMemory": H3FreeMemory,
                       "H3FreeAfterRun": H3FreeAfterRun,
                       "H3SplitFrames": H3SplitFrames, "H3DecodeJoinParts": H3DecodeJoinParts,
                       "H3CrispFinish": H3CrispFinish, "H3DetailSharpen": H3DetailSharpen,
                       "H3AnimeFinish": H3AnimeFinish, "H3PixelUpscaleLatent": H3PixelUpscaleLatent, "H3RelayLatent": H3RelayLatent,
                       "H3FaceKeepAudio": H3FaceKeepAudio,
                       "H3FaceShotFilter": H3FaceShotFilter,
                       "H3FaceLoadVideoLowRam": H3FaceLoadVideoLowRam,
                       "H3FaceTrackCropLowRam": H3FaceTrackCropLowRam,
                       "H3PickVideoLowRam": H3PickVideoLowRam,
                       "H3FaceMaskKeepMouth": H3FaceMaskKeepMouth,
                       "H3FaceMouthFollow": H3FaceMouthFollow,
                       "H3FaceCropFromReference": H3FaceCropFromReference,
                       "H3FaceAlignCrops": H3FaceAlignCrops,
                       "H3FaceKeepFrames": H3FaceKeepFrames,
                       "H3FaceStructureLock": H3FaceStructureLock}
NODE_DISPLAY_NAME_MAPPINGS = {"H3LowRamVAEDecode": "H3 VAE Decode (low RAM)",
                              "H3LTXPixelUpscale": "H3 LTX Pixel Upscale x2 (chunks + tiles)",
                              "H3LTXFrames": "H3 VAE Decode + LTX padding (low RAM)",
                              "H3LTXEncode": "H3 LTX Encode (pad to 8n+1)",
                              "H3FreeMemory": "H3 Free Memory (pass-through)",
                              "H3FreeAfterRun": "H3 Free After Run (pass-through)",
                              "H3SplitFrames": "H3 Split Frames (up to 3 parts)",
                              "H3DecodeJoinParts": "H3 Decode + Join Parts (low RAM)",
                              "H3CrispFinish": "H3 Crisp Finish (upscale model, low RAM)",
                              "H3DetailSharpen": "H3 Detail Sharpen (no model, low RAM)",
                              "H3AnimeFinish": "H3 Anime Finish (upscale model + colour match, low RAM)",
                              "H3PixelUpscaleLatent": "H3 VAE Upscale (sharpened pixels, low RAM)",
                              "H3RelayLatent": "H3 Relay Latent (AnimeSR + taeh3, low RAM)",
                              "H3FaceKeepAudio": "H3 Face Keep Audio",
                              "H3FaceShotFilter": "H3 Face Shot Filter",
                              "H3FaceLoadVideoLowRam": "H3 Face Load Video (2K, low RAM)",
                              "H3FaceTrackCropLowRam": "H3 Face Track + Crop (low RAM)",
                              "H3PickVideoLowRam": "H3 Pick Video (output folder, low RAM)",
                              "H3FaceMaskKeepMouth": "H3 Face Mask - keep mouth (no lip-sync change)",
                              "H3FaceMouthFollow": "H3 Face Mouth Follow (full-face redraw, video lip-sync kept)",
                              "H3FaceCropFromReference": "H3 Face Crop From Preview (small faces keep the preview expression)",
                              "H3FaceAlignCrops": "H3 Face Align Crops (refined face lands exactly on the real face)",
                              "H3FaceKeepFrames": "H3 Face Keep Frames (face pass on refined shots only)",
                              "H3FaceStructureLock": "H3 Face Structure Lock (pose + shape stay the video's)"}
