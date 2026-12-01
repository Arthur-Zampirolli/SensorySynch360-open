import os
import sys
import time

from decouple import config

# Get the current directory of the script
current_dir = os.path.dirname(os.path.abspath(__file__))
# Add the parent directory to sys.path to enable relative imports
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
sys.path.append(current_dir)

from BaseRecognitionModule import BaseRecognitionModule
from scene_clip import ClipSceneTagger, decode_b64_image


class SceneUnderstandingModule(BaseRecognitionModule):
    """Tagging de cena local (CLIP zero-shot). Mantém o contrato do antigo módulo Clarifai:
    recebe {"<segundo>": "<jpg base64>"} e retorna {segundo: ["label", ...]}."""

    def __init__(self, module_name, media_input_type, depends_on=[]):
        # Carrega o modelo antes de registrar o módulo, para só aceitar jobs quando pronto.
        self.tagger = ClipSceneTagger()
        self.frames_per_step = max(1, config("SCENE_FRAMES_PER_STEP", default=8, cast=int))
        super().__init__(module_name, media_input_type, depends_on=[])

    def pre_process(self, mediaList):
        return mediaList

    def inference(self, mediaList):
        print(f"running Scene Understanding module (device={self.tagger.device})")
        items = sorted(((int(s), f) for s, f in mediaList.items()), key=lambda x: x[0])
        total = len(items) or 1
        outputLabels = {}
        t_job = time.time()

        try:
            for start in range(0, len(items), self.frames_per_step):
                chunk = items[start:start + self.frames_per_step]
                t0 = time.time()
                images = [decode_b64_image(frame) for _, frame in chunk]
                labels = self.tagger.tag_images(images)
                for (second, _), lbls in zip(chunk, labels):
                    outputLabels[second] = lbls
                dt = (time.time() - t0) * 1000 / len(chunk)
                print(f"seconds {chunk[0][0]}-{chunk[-1][0]}: {dt:.0f}ms/frame "
                      f"({self.tagger.device}) -> {labels[-1]}")
                # status '100' é reservado para a resposta final (BaseRecognitionModule)
                self.send_partial_result(min(99, round((start + len(chunk)) / total * 100)))
        finally:
            self.tagger.release_cache()

        print(f"scene understanding finished: {len(items)} frames in {time.time() - t_job:.1f}s")
        return outputLabels


def handler(event, context):
    module_name = "sceneUnderstanding"
    media_input_type = "equirectangular"
    module = SceneUnderstandingModule(module_name, media_input_type)
    module.consume_once(event)


if __name__ == "__main__":
    module_name = "sceneUnderstanding"
    media_input_type = "equirectangular"
    module = SceneUnderstandingModule(module_name, media_input_type)
    module.start_consuming()
