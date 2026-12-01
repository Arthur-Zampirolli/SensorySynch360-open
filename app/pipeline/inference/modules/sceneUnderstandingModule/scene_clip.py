"""Scene understanding local (substitui a Clarifai) usando CLIP zero-shot.

Independente do RabbitMQ para poder ser testado isoladamente:

    python sceneUnderstandingModule/scene_clip.py frame1.jpg frame2.jpg

Configuração (variáveis de ambiente / .env, todas opcionais):

    SCENE_DEVICE            auto | cuda | cpu (default: auto; cai para DEVICE se definido)
    SCENE_MIN_FREE_VRAM_MB  VRAM livre mínima para usar a GPU no modo auto (default: 1500)
    SCENE_CUDA_OOM_FALLBACK true | false - migra para CPU se a GPU ficar sem memória (default: true)
    SCENE_CPU_THREADS       threads do torch em CPU (default: 8)
    SCENE_MODEL_ID          modelo HuggingFace (default: openai/clip-vit-base-patch32)
    SCENE_LABELS_FILE       arquivo de vocabulário (default: scene_labels.txt ao lado deste arquivo)
    SCENE_PROMPT_TEMPLATE   template do prompt (default: "a 360 degree photo of {}.")
    SCENE_THRESHOLD         probabilidade mínima (softmax) para retornar a label (default: 0.02)
    SCENE_TOP_K             máximo de labels por frame (default: 10)
    SCENE_TILES             nº de recortes horizontais do equiretangular (default: 4; 1 = frame inteiro)
    SCENE_BATCH_SIZE        imagens (recortes) por forward (default: 16)
"""
import base64
import io
import os
import time

import torch
from PIL import Image
from decouple import config
from transformers import CLIPModel, CLIPProcessor

HERE = os.path.dirname(os.path.abspath(__file__))


def _to_tensor(out):
    # transformers 4.x retorna tensor; 5.x pode retornar um ModelOutput.
    if isinstance(out, torch.Tensor):
        return out
    pooled = getattr(out, "pooler_output", None)
    if pooled is not None:
        return pooled
    return out[0]


def load_labels(path):
    labels = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and line not in labels:
                labels.append(line)
    if not labels:
        raise ValueError(f"Nenhuma label encontrada em {path}")
    return labels


class ClipSceneTagger:
    def __init__(self):
        self.model_id = config("SCENE_MODEL_ID", default="openai/clip-vit-base-patch32")
        self.threshold = config("SCENE_THRESHOLD", default=0.02, cast=float)
        self.top_k = config("SCENE_TOP_K", default=10, cast=int)
        self.tiles = max(1, config("SCENE_TILES", default=4, cast=int))
        self.batch_size = max(1, config("SCENE_BATCH_SIZE", default=16, cast=int))
        self.min_free_vram_mb = config("SCENE_MIN_FREE_VRAM_MB", default=1500, cast=int)
        self.oom_fallback = config("SCENE_CUDA_OOM_FALLBACK", default=True, cast=bool)
        self.prompt_template = config("SCENE_PROMPT_TEMPLATE", default="a 360 degree photo of {}.")
        labels_file = config("SCENE_LABELS_FILE", default=os.path.join(HERE, "scene_labels.txt"))
        self.labels = load_labels(labels_file)

        torch.set_num_threads(config("SCENE_CPU_THREADS", default=8, cast=int))

        t0 = time.time()
        self.processor = CLIPProcessor.from_pretrained(self.model_id)
        self.model = CLIPModel.from_pretrained(self.model_id).eval()
        ip = self.processor.image_processor
        crop = getattr(ip, "crop_size", None) or {}
        self.input_size = int(crop.get("height", 224)) if isinstance(crop, dict) else 224

        self._move_to(self._select_device())
        print(f"[scene] modelo {self.model_id} carregado em {time.time() - t0:.1f}s "
              f"no device={self.device} dtype={self.dtype} labels={len(self.labels)} tiles={self.tiles}")
        self._warmup()

    # ------------------------------------------------------------------ device
    def _select_device(self):
        requested = config("SCENE_DEVICE", default=config("DEVICE", default="auto")).strip().lower()
        if requested not in ("auto", "cuda", "cpu"):
            print(f"[scene] SCENE_DEVICE={requested!r} inválido, usando auto")
            requested = "auto"
        if requested == "cpu":
            return "cpu"
        if not torch.cuda.is_available():
            if requested == "cuda":
                print("[scene] CUDA solicitado mas indisponível, usando CPU")
            return "cpu"
        if requested == "auto":
            free, total = torch.cuda.mem_get_info()
            free_mb = free // (1024 * 1024)
            if free_mb < self.min_free_vram_mb:
                print(f"[scene] apenas {free_mb}MB livres de VRAM "
                      f"(< SCENE_MIN_FREE_VRAM_MB={self.min_free_vram_mb}), usando CPU")
                return "cpu"
        return "cuda"

    def _move_to(self, device):
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = self.model.to(device=device, dtype=self.dtype)
        texts = [self.prompt_template.format(l) for l in self.labels]
        tok = self.processor.tokenizer(texts, padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            feats = _to_tensor(self.model.get_text_features(**tok)).float()
            # embeddings de texto são calculados uma única vez
            self.text_features = feats / feats.norm(dim=-1, keepdim=True)
            self.logit_scale = self.model.logit_scale.exp().float()

    def _fallback_to_cpu(self):
        print("[scene] CUDA sem memória, migrando o modelo para CPU")
        self.model = self.model.to("cpu")
        self.text_features = None
        torch.cuda.empty_cache()
        self._move_to("cpu")

    def release_cache(self):
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def _warmup(self):
        dummy = Image.new("RGB", (self.input_size * 2, self.input_size), (127, 127, 127))
        self.tag_images([dummy])

    # --------------------------------------------------------------- inference
    def _crops(self, img):
        """Divide o equiretangular em recortes horizontais e redimensiona cada um
        para o input do CLIP sem center-crop (preserva céu/chão)."""
        w, h = img.size
        step = w / self.tiles
        out = []
        for i in range(self.tiles):
            box = (int(round(i * step)), 0, int(round((i + 1) * step)), h)
            out.append(img.crop(box).resize((self.input_size, self.input_size), Image.BICUBIC))
        return out

    def _image_probs(self, crops):
        pixel = self.processor(images=crops, return_tensors="pt")["pixel_values"]
        pixel = pixel.to(self.device, dtype=self.dtype)
        with torch.inference_mode():
            feats = _to_tensor(self.model.get_image_features(pixel_values=pixel)).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            logits = self.logit_scale * feats @ self.text_features.T
            return logits.softmax(dim=-1).cpu()

    def tag_images(self, images):
        """images: lista de PIL.Image -> lista de listas de labels (uma por imagem)."""
        crops = []
        for img in images:
            crops.extend(self._crops(img))

        probs = []
        i = 0
        while i < len(crops):
            chunk = crops[i:i + self.batch_size]
            try:
                probs.append(self._image_probs(chunk))
            except torch.cuda.OutOfMemoryError:
                if self.device != "cuda" or not self.oom_fallback:
                    raise
                self._fallback_to_cpu()
                continue
            i += self.batch_size
        probs = torch.cat(probs) if probs else torch.empty(0, len(self.labels))

        results = []
        for n in range(len(images)):
            # label presente em qualquer direção do 360° conta: max entre recortes
            p = probs[n * self.tiles:(n + 1) * self.tiles].max(dim=0).values
            top = torch.topk(p, k=min(self.top_k, len(self.labels)))
            results.append([self.labels[j] for v, j in zip(top.values.tolist(), top.indices.tolist())
                            if v >= self.threshold])
        return results


def decode_b64_image(frame):
    return Image.open(io.BytesIO(base64.b64decode(frame))).convert("RGB")


if __name__ == "__main__":
    import sys

    tagger = ClipSceneTagger()
    for path in sys.argv[1:]:
        t = time.time()
        labels = tagger.tag_images([Image.open(path).convert("RGB")])[0]
        print(f"{path} ({(time.time() - t) * 1000:.0f}ms): {labels}")
