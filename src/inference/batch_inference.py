"""Bounded chunked inference using the existing single-image engine."""
import time
from itertools import islice
import torch
from src.inference.inference_engine import InferenceEngine

class BatchInferenceEngine(InferenceEngine):
    @torch.inference_mode()
    def predict_batch(self, sources):
        """Consume an iterable of images in order; fail without returning partial results."""
        if isinstance(sources, (str, bytes)):
            raise TypeError('Expected an iterable of image sources')
        iterator = iter(sources)
        results = []
        batches = []
        cuda = self.config.device != 'cpu'
        while chunk := list(islice(iterator, self.config.batch_size)):
            tensors, images = [], []
            for source in chunk:
                tensor, metadata = self.preprocessor.preprocess(source)
                if (not isinstance(tensor, torch.Tensor) or tensor.shape != (3,32,32)
                    or tensor.dtype != torch.float32 or tensor.device.type != 'cpu'
                    or not torch.isfinite(tensor).all().item()):
                    raise ValueError('Invalid preprocessed tensor')
                tensors.append(tensor)
                images.append(metadata)
            if cuda:
                self.guard(self.config)
            batch = torch.stack(tensors).to(self.config.device)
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
            if (not isinstance(logits, torch.Tensor) or logits.shape != (len(chunk),100)
                or logits.dtype != torch.float32 or not torch.isfinite(logits).all().item()):
                raise ValueError('Invalid model logits')
            probabilities = logits.softmax(dim=1).cpu()
            del logits, batch
            batch_index = len(batches)
            batches.append(dict(batch_index=batch_index, samples=len(chunk), forward_latency_ms=elapsed))
            for probs, image in zip(probabilities, images):
                index = int(probs.argmax().item())
                confidence = float(probs[index])
                results.append(dict(sample_index=len(results), batch_index=batch_index,
                    model_name=self.config.model_name, experiment_id=self.config.experiment_id,
                    predicted_class_index=index, confidence=confidence,
                    low_confidence=confidence < self.config.confidence_threshold,
                    probabilities=probs.tolist(), image=image))
        if not results:
            raise ValueError('No images supplied')
        total = sum(b['forward_latency_ms'] for b in batches)
        return dict(predictions=results, batches=batches, samples=len(results),
                    forward_latency_ms=total, throughput_img_s=len(results)*1000/total if total>0 else None,
                    checkpoint_metadata=dict(self.metadata))
