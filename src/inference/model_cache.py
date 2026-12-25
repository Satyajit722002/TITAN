"""Bounded, process-local model leases. Do not retain models outside leases."""
from collections import OrderedDict
from contextlib import contextmanager
from threading import Condition, RLock
from configs.inference_config import InferenceConfig

class ModelCache:
    def __init__(self, registry=None, *, cpu_capacity=2, gpu_capacity=1):
        if any(type(n) is not int or n < 1 for n in (cpu_capacity,gpu_capacity)):
            raise ValueError('Invalid cache capacity')
        if registry is None:
            from src.inference.model_registry import ModelRegistry
            registry = ModelRegistry()
        self.registry = registry
        self.capacity = {'cpu':cpu_capacity,'cuda:0':gpu_capacity}
        self._entries = OrderedDict()
        self._lock = RLock()
        self._hits = self._misses = self._evictions = 0

    def _key(self, config):
        _, path = self.registry.resolve(config)
        path = path.resolve()
        stat = path.stat()
        return (config.device, config.model_name, config.experiment_id, config.checkpoint,
                config.precision, config.allow_partial, str(path), stat.st_size,
                stat.st_mtime_ns, stat.st_ino)

    def _evict(self, key):
        del self._entries[key]
        self._evictions += 1

    @contextmanager
    def acquire(self, config, *, gpu_guard=None, exclusive=False):
        if not isinstance(config, InferenceConfig):
            raise TypeError('Expected InferenceConfig')
        if config.device != 'cpu' and gpu_guard is None:
            raise RuntimeError('CUDA requires a safety guard')
        with self._lock:
            key = self._key(config)
            if key in self._entries:
                if gpu_guard is not None and config.device != 'cpu':
                    gpu_guard(config)
                entry = self._entries[key]
                self._hits += 1
            else:
                self._misses += 1
                resident = [k for k in self._entries if k[0] == config.device]
                if len(resident) >= self.capacity[config.device]:
                    victim = next((k for k in resident if self._entries[k][1] == 0), None)
                    if victim is None:
                        raise RuntimeError('All cache slots are leased')
                    self._evict(victim)
                loaded = self.registry.load(config, gpu_guard=gpu_guard)
                if self._key(config) != key:
                    raise RuntimeError('Checkpoint changed during loading')
                # [loaded, total_leases, condition, active_readers, writer_active]
                entry = [loaded, 0, Condition(RLock()), 0, False]
                self._entries[key] = entry
            entry[1] += 1
            self._entries.move_to_end(key)
        cond = entry[2]
        with cond:
            if exclusive:
                while entry[3] > 0 or entry[4]:
                    cond.wait()
                entry[4] = True
            else:
                while entry[4]:
                    cond.wait()
                entry[3] += 1
        try:
            yield entry[0]
        finally:
            with cond:
                if exclusive:
                    entry[4] = False
                else:
                    entry[3] -= 1
                cond.notify_all()
            with self._lock:
                entry[1] -= 1
                self._entries.move_to_end(key)

    def clear(self):
        with self._lock:
            for key in list(self._entries):
                if self._entries[key][1] == 0:
                    self._evict(key)

    def stats(self):
        with self._lock:
            return dict(hits=self._hits, misses=self._misses, evictions=self._evictions,
                        resident=len(self._entries), active_leases=sum(e[1] for e in self._entries.values()))

class CachedInferenceService:
    """Keep engine lifetime within a lease; return only CPU prediction data."""
    def __init__(self, cache):
        self.cache = cache

    def _run(self, config, source, batch, preprocessor, gpu_guard):
        from src.inference.batch_inference import BatchInferenceEngine
        with self.cache.acquire(config, gpu_guard=gpu_guard) as loaded:
            class LeaseRegistry:
                def load(self, config, **kwargs):
                    return loaded
            engine = BatchInferenceEngine(config, registry=LeaseRegistry(),
                                          preprocessor=preprocessor, gpu_guard=gpu_guard)
            try:
                return engine.predict_batch(source) if batch else engine.predict(source)
            finally:
                del engine

    def predict(self, config, source, *, preprocessor=None, gpu_guard=None):
        return self._run(config, source, False, preprocessor, gpu_guard)

    def predict_batch(self, config, sources, *, preprocessor=None, gpu_guard=None):
        return self._run(config, sources, True, preprocessor, gpu_guard)
