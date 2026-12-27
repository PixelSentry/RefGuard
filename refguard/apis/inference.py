from pathlib import Path

from mmengine.config import Config
from PIL import Image

from refguard.registry import MODELS


def init_detector(config, checkpoint=None, device="cuda", cfg_options=None):
    """Construct from a trusted local MMEngine configuration and local weights."""
    cfg = Config.fromfile(str(config)) if not isinstance(config, Config) else config.copy()
    if cfg_options:
        cfg.merge_from_dict(cfg_options)
    if checkpoint is not None:
        cfg.model.backbone.checkpoint = str(checkpoint)
    return MODELS.build(cfg.model).to(device).eval()


def load_rgb(value):
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    with Image.open(Path(value)) as image:
        return image.convert("RGB")


def fit_reference(model, references, category="", previous=0):
    return model.fit([load_rgb(p) for p in references], category, previous)


def inference_detector(model, image):
    return model(load_rgb(image))
