"""Scene understanding local (substitui a Clarifai) com modelo imagem-texto zero-shot.

Modelo padrão: SigLIP 2 (google/siglip2-base-patch16-224). Também aceita CLIP
(ex.: SCENE_MODEL_ID=openai/clip-vit-base-patch32); a família é detectada pelo config.
  - SigLIP: cada label recebe uma probabilidade independente (sigmoid), então labels
    parecidas não competem entre si.
  - CLIP: softmax entre todas as labels (comportamento antigo).
Os embeddings de texto são calculados uma vez na CPU e o codificador de texto é
descartado: na GPU fica só o codificador de imagem (~186MB fp16 no SigLIP 2 base).

Independente do RabbitMQ para poder ser testado isoladamente:

    python sceneUnderstandingModule/scene_clip.py frame1.jpg frame2.jpg

Configuração (variáveis de ambiente / .env, todas opcionais):

    SCENE_DEVICE            auto | cuda | cpu (default: auto; cai para DEVICE se definido)
    SCENE_MIN_FREE_VRAM_MB  VRAM livre mínima para usar a GPU no modo auto (default: 1500)
    SCENE_CUDA_OOM_FALLBACK true | false - migra para CPU se a GPU ficar sem memória (default: true)
    SCENE_CPU_THREADS       threads do torch em CPU (default: 8)
    SCENE_MODEL_ID          modelo HuggingFace (default: google/siglip2-base-patch16-224)
    SCENE_LABELS_FILE       arquivo de vocabulário (default: scene_labels.txt ao lado deste arquivo)
    SCENE_PROMPT_TEMPLATE   template do prompt (default SigLIP: "this is a photo of {}."; CLIP: "a 360 degree photo of {}.")
    SCENE_THRESHOLD         probabilidade mínima para retornar a label (default SigLIP: 0.001 (sigmoid); CLIP: 0.02 (softmax))
    SCENE_TOP_K             máximo de labels por frame (default SigLIP: 5; CLIP: 10)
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
from transformers import AutoConfig, AutoModel, AutoProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_ID = "google/siglip2-base-patch16-224"

# Defaults por família. SigLIP calibrado em 21 frames de 7 vídeos 360 do editor:
# as probabilidades do sigmoid variam muito entre cenas, então top-5 com piso baixo
# acerta mais que um limiar alto.
FAMILY_DEFAULTS = {
    "siglip": {"template": "this is a photo of {}.", "threshold": 0.001, "top_k": 5},
    "clip": {"template": "a 360 degree photo of {}.", "threshold": 0.02, "top_k": 10},
}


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
        self.model_id = config("SCENE_MODEL_ID", default=DEFAULT_MODEL_ID)
        model_type = AutoConfig.from_pretrained(self.model_id).model_type
        self.family = "siglip" if model_type.startswith("siglip") else "clip"
        defaults = FAMILY_DEFAULTS[self.family]
        self.threshold = config("SCENE_THRESHOLD", default=defaults["threshold"], cast=float)
        self.top_k = config("SCENE_TOP_K", default=defaults["top_k"], cast=int)
        self.tiles = max(1, config("SCENE_TILES", default=4, cast=int))
        self.batch_size = max(1, config("SCENE_BATCH_SIZE", default=16, cast=int))
        self.min_free_vram_mb = config("SCENE_MIN_FREE_VRAM_MB", default=1500, cast=int)
        self.oom_fallback = config("SCENE_CUDA_OOM_FALLBACK", default=True, cast=bool)
        self.prompt_template = config("SCENE_PROMPT_TEMPLATE", default=defaults["template"])
        labels_file = config("SCENE_LABELS_FILE", default=os.path.join(HERE, "scene_labels.txt"))
        self.labels = load_labels(labels_file)

        torch.set_num_threads(config("SCENE_CPU_THREADS", default=8, cast=int))

        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(self.model_id).eval()
        ip = self.processor.image_processor
        size = getattr(ip, "crop_size", None) if self.family == "clip" else getattr(ip, "size", None)
        self.input_size = int(size.get("height", 224)) if isinstance(size, dict) else 224

        self._encode_labels()
        self._move_to(self._select_device())
        print(f"[scene] modelo {self.model_id} ({self.family}) carregado em {time.time() - t0:.1f}s "
              f"no device={self.device} dtype={self.dtype} labels={len(self.labels)} tiles={self.tiles} "
              f"top_k={self.top_k} threshold={self.threshold}")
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

    def _encode_labels(self):
        """Calcula os embeddings de texto uma única vez (CPU, fp32) e descarta o
        codificador de texto, que só seria usado aqui."""
        texts = [self.prompt_template.format(l) for l in self.labels]
        if self.family == "siglip":
            # SigLIP foi treinado com textos em minúsculas e padding fixo de 64 tokens
            texts = [t.lower() for t in texts]
            tok = self.processor.tokenizer(texts, padding="max_length", max_length=64,
                                           truncation=True, return_tensors="pt")
        else:
            tok = self.processor.tokenizer(texts, padding=True, return_tensors="pt")
        with torch.inference_mode():
            feats = _to_tensor(self.model.get_text_features(**tok)).float()
            self.text_features = feats / feats.norm(dim=-1, keepdim=True)
            self.logit_scale = self.model.logit_scale.exp().float()
            bias = getattr(self.model, "logit_bias", None)
            self.logit_bias = bias.float() if bias is not None else None
        self.model.text_model = None
        if hasattr(self.model, "text_projection"):
            self.model.text_projection = None

    def _move_to(self, device):
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = self.model.to(device=device, dtype=self.dtype)
        self.text_features = self.text_features.to(device)
        self.logit_scale = self.logit_scale.to(device)
        if self.logit_bias is not None:
            self.logit_bias = self.logit_bias.to(device)

    def _fallback_to_cpu(self):
        print("[scene] CUDA sem memória, migrando o modelo para CPU")
        self._move_to("cpu")
        torch.cuda.empty_cache()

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
            if self.family == "siglip":
                return torch.sigmoid(logits + self.logit_bias).cpu()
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
