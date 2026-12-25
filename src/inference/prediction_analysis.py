"""CPU-only interpretation of CIFAR-100 inference responses."""
import math
from collections import Counter
from configs.inference_config import InferenceConfig

# Official CIFAR-100 superclass membership; indices are resolved by metadata names.
GROUPS = dict(zip('aquatic_mammals fish flowers food_containers fruit_and_vegetables household_electrical_devices household_furniture insects large_carnivores large_man-made_outdoor_things large_natural_outdoor_scenes large_omnivores_and_herbivores medium_mammals non-insect_invertebrates people reptiles small_mammals trees vehicles_1 vehicles_2'.split(), [
'beaver dolphin otter seal whale','aquarium_fish flatfish ray shark trout','orchid poppy rose sunflower tulip','bottle bowl can cup plate','apple mushroom orange pear sweet_pepper','clock keyboard lamp telephone television','bed chair couch table wardrobe','bee beetle butterfly caterpillar cockroach','bear leopard lion tiger wolf','bridge castle house road skyscraper','cloud forest mountain plain sea','camel cattle chimpanzee elephant kangaroo','fox porcupine possum raccoon skunk','crab lobster snail spider worm','baby boy girl man woman','crocodile dinosaur lizard snake turtle','hamster mouse rabbit shrew squirrel','maple_tree oak_tree palm_tree pine_tree willow_tree','bicycle bus motorcycle pickup_truck train','lawn_mower rocket streetcar tank tractor']))
MEMBERSHIP = {name: group for group, names in GROUPS.items() for name in names.split()}

class PredictionAnalyzer:
    def __init__(self, config, fine_names, coarse_names, *, high_threshold=0.8):
        if not isinstance(config, InferenceConfig):
            raise TypeError('Expected InferenceConfig')
        self.config = config
        self.fine_names, self.coarse_names = tuple(fine_names), tuple(coarse_names)
        if len(self.fine_names)!=100 or set(self.fine_names)!=set(MEMBERSHIP) or len(self.coarse_names)!=20 or set(self.coarse_names)!=set(GROUPS):
            raise ValueError('Invalid CIFAR-100 metadata')
        if type(high_threshold) not in (float,int) or not math.isfinite(high_threshold) or not config.confidence_threshold <= high_threshold <= 1:
            raise ValueError('Invalid high confidence threshold')
        self.high_threshold = high_threshold

    @classmethod
    def from_dataset(cls, config, **kwargs):
        # Trusted local dataset only; never deserialize uploaded metadata.
        from pathlib import Path
        import pickle
        path = Path(__file__).resolve().parents[2] / 'data/raw/cifar100/cifar-100-python/meta'
        with path.open('rb') as handle:
            meta = pickle.load(handle, encoding='latin1')
        return cls(config, meta['fine_label_names'], meta['coarse_label_names'], **kwargs)

    def analyze(self, prediction):
        p = prediction['probabilities']
        if len(p)!=100 or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in p) or not math.isclose(sum(p),1,abs_tol=1e-5):
            raise ValueError('Invalid probability distribution')
        order = sorted(range(100), key=lambda i:(-p[i],i))
        best = order[0]
        if prediction.get('predicted_class_index') != best or not math.isclose(prediction.get('confidence',-1),p[best],abs_tol=1e-7):
            raise ValueError('Inconsistent prediction')
        def item(i):
            name = self.fine_names[i]
            return dict(class_index=i, class_name=name, superclass=MEMBERSHIP[name], probability=float(p[i]))
        entropy = -sum(v*math.log(v) for v in p if v>0)
        confidence = p[best]
        return dict(prediction, predicted_class_name=self.fine_names[best], superclass=MEMBERSHIP[self.fine_names[best]], top_k=[item(i) for i in order[:self.config.top_k]], prediction_margin=confidence-p[order[1]], entropy=entropy, normalized_entropy=min(1.,max(0.,entropy/math.log(100))), confidence_category='low' if confidence<self.config.confidence_threshold else 'moderate' if confidence<self.high_threshold else 'high')

    def analyze_batch(self, response):
        return dict(response, predictions=[self.analyze(p) for p in response['predictions']])
