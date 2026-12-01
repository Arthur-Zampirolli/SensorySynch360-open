"""Inferência YOLO (Darknet .cfg/.weights) com GPU via PyTorch e fallback para OpenCV DNN.

`DarknetDetector.forward(img)` devolve a mesma estrutura que
`cv.dnn.Net.forward(getUnconnectedOutLayersNames())`: uma lista (uma entrada por camada
[yolo]) de arrays N x (5 + classes) com [cx, cy, w, h, objectness, scores...] normalizados.
Só são devolvidas as linhas com score > `min_score`: `get_bbox_from_output` já descarta as
demais, e filtrar antes evita copiar e iterar em Python dezenas de milhares de linhas.

Variáveis de ambiente:
  YOLO_DEVICE     auto (padrão) | cuda | cpu      -> cpu usa OpenCV DNN
  YOLO_FP16       1 (padrão) | 0                  -> meia precisão na GPU
  CV_NUM_THREADS  threads do OpenCV no modo CPU (padrão 4)
"""
import os

import cv2 as cv
import numpy as np

cv.setNumThreads(int(os.getenv('CV_NUM_THREADS', '4')))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # imagens de produção (Lambda) não têm torch
    torch = None


def _parse_cfg(path):
    blocks = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.split('#')[0].split(';')[0].strip()
            if not line:
                continue
            if line.startswith('['):
                blocks.append({'type': line[1:-1].strip()})
            else:
                key, value = line.split('=', 1)
                blocks[-1][key.strip()] = value.strip()
    return blocks


if torch is not None:
    class _MaxPoolDarknet(nn.Module):
        """Maxpool com o padding do Darknet (padding = size-1, deslocado para a direita/baixo)."""

        def __init__(self, size, stride):
            super().__init__()
            self.size, self.stride = size, stride
            pad = size - 1
            self.pad = (pad // 2, pad - pad // 2, pad // 2, pad - pad // 2)

        def forward(self, x):
            x = F.pad(x, self.pad, mode='constant', value=float('-inf'))
            return F.max_pool2d(x, self.size, self.stride)

    class _Darknet(nn.Module):
        def __init__(self, cfg_path):
            super().__init__()
            blocks = _parse_cfg(cfg_path)
            assert blocks[0]['type'] == 'net'
            self.blocks = blocks[1:]
            self.layers = nn.ModuleList()
            self.yolo = []  # (índice da camada, anchors (A,2), classes, scale_x_y)
            channels = [int(blocks[0].get('channels', 3))]  # channels[i+1] = saída da camada i
            for i, b in enumerate(self.blocks):
                t = b['type']
                c_in = channels[-1]
                if t == 'convolutional':
                    bn = int(b.get('batch_normalize', 0))
                    filters, size, stride = int(b['filters']), int(b['size']), int(b.get('stride', 1))
                    pad = size // 2 if int(b.get('pad', 0)) else int(b.get('padding', 0))
                    act = b.get('activation', 'linear')
                    if act not in ('leaky', 'mish', 'linear', 'logistic', 'relu'):
                        raise NotImplementedError(f'activation {act}')
                    seq = nn.Sequential()
                    seq.add_module('conv', nn.Conv2d(c_in, filters, size, stride, pad, bias=not bn))
                    if bn:
                        seq.add_module('bn', nn.BatchNorm2d(filters, eps=1e-5))
                    seq.act = act
                    self.layers.append(seq)
                    c_out = filters
                elif t == 'maxpool':
                    self.layers.append(_MaxPoolDarknet(int(b['size']), int(b.get('stride', 1))))
                    c_out = c_in
                elif t == 'upsample':
                    self.layers.append(nn.Upsample(scale_factor=int(b.get('stride', 2)), mode='nearest'))
                    c_out = c_in
                elif t == 'route':
                    if 'groups' in b:
                        raise NotImplementedError('route groups')
                    srcs = [int(v) for v in b['layers'].split(',')]
                    srcs = [s if s >= 0 else i + s for s in srcs]
                    b['_srcs'] = srcs
                    self.layers.append(nn.Identity())
                    c_out = sum(channels[s + 1] for s in srcs)
                elif t == 'shortcut':
                    src = int(b['from'])
                    b['_src'] = src if src >= 0 else i + src
                    if b.get('activation', 'linear') != 'linear':
                        raise NotImplementedError('shortcut activation')
                    self.layers.append(nn.Identity())
                    c_out = c_in
                elif t == 'yolo':
                    if int(b.get('new_coords', 0)):
                        raise NotImplementedError('new_coords')
                    anchors = np.array([float(v) for v in b['anchors'].split(',')]).reshape(-1, 2)
                    mask = [int(v) for v in b['mask'].split(',')]
                    self.yolo.append((i, anchors[mask], int(b['classes']), float(b.get('scale_x_y', 1))))
                    self.layers.append(nn.Identity())
                    c_out = c_in
                else:
                    raise NotImplementedError(f'layer [{t}]')
                channels.append(c_out)

        def load_weights(self, path):
            with open(path, 'rb') as f:
                major, minor, _ = np.fromfile(f, count=3, dtype=np.int32)
                np.fromfile(f, count=1, dtype=np.int64 if major * 10 + minor >= 2 else np.int32)  # seen
                buf = np.fromfile(f, dtype=np.float32)
            pos = 0

            def take(param):
                nonlocal pos
                n = param.numel()
                param.data.copy_(torch.from_numpy(buf[pos:pos + n]).view_as(param))
                pos += n

            for b, layer in zip(self.blocks, self.layers):
                if b['type'] != 'convolutional':
                    continue
                if hasattr(layer, 'bn'):
                    take(layer.bn.bias); take(layer.bn.weight)
                    take(layer.bn.running_mean); take(layer.bn.running_var)
                else:
                    take(layer.conv.bias)
                take(layer.conv.weight)
            if pos != buf.size:
                raise ValueError(f'{path}: {buf.size - pos} floats sobrando; .cfg e .weights não batem')

        def forward(self, x):
            outs, raw = [], []
            for b, layer in zip(self.blocks, self.layers):
                t = b['type']
                if t == 'convolutional':
                    x = layer(x)
                    if layer.act == 'leaky':
                        x = F.leaky_relu(x, 0.1)
                    elif layer.act == 'mish':
                        x = F.mish(x)
                    elif layer.act == 'logistic':
                        x = torch.sigmoid(x)
                    elif layer.act == 'relu':
                        x = F.relu(x)
                elif t == 'route':
                    x = torch.cat([outs[s] for s in b['_srcs']], 1)
                elif t == 'shortcut':
                    x = x + outs[b['_src']]
                elif t == 'yolo':
                    raw.append(x)
                else:
                    x = layer(x)
                outs.append(x)
            return raw


class DarknetDetector:
    def __init__(self, cfg_path, weights_path, min_score=0.4):
        self.min_score = min_score
        device = os.getenv('YOLO_DEVICE', 'auto').lower()
        if device == 'auto':
            device = 'cuda' if torch is not None and torch.cuda.is_available() else 'cpu'
        if device != 'cpu' and torch is None:
            raise RuntimeError('YOLO_DEVICE=%s exige torch instalado' % device)
        self.device = device

        if device == 'cpu':
            self.net = cv.dnn.readNetFromDarknet(cfg_path, weights_path)
            self.ln = self.net.getUnconnectedOutLayersNames()
        else:
            self.fp16 = os.getenv('YOLO_FP16', '1') == '1'
            model = _Darknet(cfg_path)
            model.load_weights(weights_path)
            model = model.to(device).eval()
            self.model = model.half() if self.fp16 else model
            self._grids = {}
        print(f'YOLO {os.path.basename(weights_path)} -> {device}'
              + ('' if device == 'cpu' else (' fp16' if self.fp16 else ' fp32')), flush=True)

    def _filter(self, outputs):
        return [o[o[:, 5:].max(axis=1) > self.min_score] for o in outputs]

    def forward(self, img):
        """img: imagem BGR uint8 (H, W múltiplos de 32), como a passada a blobFromImage."""
        if self.device == 'cpu':
            blob = cv.dnn.blobFromImage(img, 1 / 255.0, swapRB=True, crop=False)
            self.net.setInput(blob)
            return self._filter(self.net.forward(self.ln))

        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).to(self.device)
            x = x.permute(2, 0, 1).unsqueeze(0)
            x = x.half() if self.fp16 else x.float()
            x = x / 255.0
            in_h, in_w = x.shape[2:]
            results = []
            for (_, anchors, n_cls, sxy), p in zip(self.model.yolo, self.model(x)):
                results.append(self._decode(p.float(), anchors, n_cls, sxy, in_w, in_h))
            return results

    def _decode(self, p, anchors, n_cls, sxy, in_w, in_h):
        # Mesma decodificação do RegionLayer do OpenCV (inclusive ordem das linhas: y, x, anchor)
        _, _, rows, cols = p.shape
        n_a = len(anchors)
        p = p.view(n_a, 5 + n_cls, rows, cols).permute(2, 3, 0, 1)  # rows, cols, A, 5+C
        key = (rows, cols, n_a, in_w, in_h)
        if key not in self._grids:
            gy, gx = torch.meshgrid(torch.arange(rows, device=p.device), torch.arange(cols, device=p.device), indexing='ij')
            anc = torch.tensor(anchors, dtype=torch.float32, device=p.device) / torch.tensor([in_w, in_h], device=p.device)
            self._grids[key] = (gx[..., None].float(), gy[..., None].float(), anc)
        gx, gy, anc = self._grids[key]

        s = torch.sigmoid(p)
        obj = s[..., 4]
        cls = s[..., 5:] * obj[..., None]
        keep = cls.max(dim=-1).values > self.min_score
        if not keep.any():
            return np.zeros((0, 5 + n_cls), dtype=np.float32)
        cx = ((gx + s[..., 0] * sxy - (sxy - 1) / 2) / cols)[keep]
        cy = ((gy + s[..., 1] * sxy - (sxy - 1) / 2) / rows)[keep]
        bw = (torch.exp(p[..., 2]) * anc[:, 0])[keep]
        bh = (torch.exp(p[..., 3]) * anc[:, 1])[keep]
        out = torch.cat([torch.stack([cx, cy, bw, bh, obj[keep]], 1), cls[keep]], 1)
        return out.cpu().numpy()


# Nomes que mudaram entre o openimages.names (YOLOv3) e o YOLOv8 Open Images V7.
# Mantém os nomes antigos para não quebrar as associações label -> efeito salvas no editor.
OIV7_TO_LEGACY_NAMES = {
    'Bat (Animal)': 'Bat', 'Common sunflower': 'Sunflower', 'Dairy Product': 'Dairy',
    'Drill (Tool)': 'Drill', 'Egg (Food)': 'Egg', 'French horn': 'Horn',
    'Garden Asparagus': 'Asparagus', 'Jaguar (Animal)': 'Jaguar', 'Lavender (Plant)': 'Lavender',
    'Nail (Construction)': 'Nail', 'Organ (Musical Instrument)': 'Organ',
    'Personal flotation device': 'Lifejacket', 'Pitcher (Container)': 'Pitcher',
    'Ratchet (Device)': 'Ratchet', 'Squash (Plant)': 'Squash', 'Volleyball (Ball)': 'Volleyball',
}


class UltralyticsDetector:
    """YOLOv8 (Ultralytics). `detect(img)` devolve detecções já com NMS:
    [{'class': str, 'confidence': float, 'bbox': (x, y, w, h)}] em pixels de `img`."""

    def __init__(self, weights_path, conf=0.4, iou=0.4, name_map=None):
        from ultralytics import YOLO  # import tardio: só existe na imagem com GPU
        self.model = YOLO(weights_path)
        self.conf, self.iou = conf, iou
        device = os.getenv('YOLO_DEVICE', 'auto').lower()
        if device == 'auto':
            device = 'cuda' if torch is not None and torch.cuda.is_available() else 'cpu'
        self.device = 0 if device == 'cuda' else 'cpu'
        self.fp16 = device == 'cuda' and os.getenv('YOLO_FP16', '1') == '1'
        name_map = name_map or {}
        self.names = {i: name_map.get(n, n) for i, n in self.model.names.items()}
        print(f'YOLO {os.path.basename(weights_path)} -> {device}' + (' fp16' if self.fp16 else ''), flush=True)

    def detect(self, img):
        h, w = img.shape[:2]
        r = self.model.predict(img, imgsz=(h, w), conf=self.conf, iou=self.iou, device=self.device,
                               quantize=16 if self.fp16 else None, verbose=False)[0]
        out = []
        for c, p, (x1, y1, x2, y2) in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            x1, y1 = int(x1), int(y1)
            out.append({'class': self.names[int(c)], 'confidence': float(p),
                        'bbox': (x1, y1, int(x2) - x1, int(y2) - y1)})
        return out
