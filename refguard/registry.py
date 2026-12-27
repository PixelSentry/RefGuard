"""Component registries shared by configuration files and the inference API."""

from mmengine.registry import Registry

MODELS = Registry("model", scope="refguard", locations=["refguard.models"])
DATASETS = Registry("dataset", scope="refguard", locations=["refguard.datasets"])
METRICS = Registry("metric", scope="refguard", locations=["refguard.evaluation"])
