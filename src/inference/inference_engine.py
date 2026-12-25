"""Single-image inference, with explicit device safety and no implicit caching."""
import time
import torch
from configs.inference_config import InferenceConfig
from src.inference.model_registry import ModelRegistry
from src.inference.image_preprocessing import ImagePreprocessor

class InferenceEngine:
    def __init__(self, config, *, registry=None, preprocessor=None, gpu_guard=None):
        if not isinstance(config, InferenceConfig):
            raise TypeError('Expected InferenceConfig')
        if config.device != 'cpu' and gpu_guard is None:
            raise RuntimeError('CUDA requires a safety guard')
        self.config = config
        self.guard = gpu_guard
        self.preprocessor = preprocessor if preprocessor is not None else ImagePreprocessor(config)
        loaded = (registry if registry is not None else ModelRegistry()).load(config, gpu_guard=gpu_guard)
        self.model = loaded.model.eval().requires_grad_(False)
        self.metadata = dict(loaded.metadata)

    @torch.inference_mode()
    def predict(self, source):
        tensor, image_metadata = self.preprocessor.preprocess(source)
        if tensor.shape != (3,32,32) or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all().item():
            raise ValueError('Invalid preprocessed tensor')
        cuda = self.config.device != 'cpu'
        if cuda:
            self.guard(self.config)
        batch = tensor.unsqueeze(0).to(self.config.device)
        if self.metadata.get('memory_layout') == 'channels_last':
            batch = batch.contiguous(memory_format=torch.channels_last)
        if cuda:
            torch.cuda.synchronize(self.config.device)
        start = time.perf_counter()
        logits = self.model(batch)
        if cuda:
            torch.cuda.synchronize(self.config.device)
        elapsed = (time.perf_counter()-start)*1000
        if cuda:
            self.guard(self.config)
        if not isinstance(logits, torch.Tensor) or logits.shape != (1,100) or logits.dtype != torch.float32 or not torch.isfinite(logits).all().item():
            raise ValueError('Invalid model logits')
        probs = logits.softmax(dim=1).cpu()[0]
        index = int(probs.argmax().item())
        confidence = float(probs[index])
        return dict(model_name=self.config.model_name, experiment_id=self.config.experiment_id,
                    predicted_class_index=index, confidence=confidence,
                    low_confidence=confidence < self.config.confidence_threshold,
                    probabilities=probs.tolist(), forward_latency_ms=elapsed,
                    image=image_metadata, checkpoint_metadata=dict(self.metadata))
