"""Generate fingerspelling landmarks and save a GIF.

python examples/generate.py <model dir or hub repo> こんにちは out.gif
"""

import sys

from openfs_ja import FingerspellingPipeline
from openfs_ja.visualization import save_animation, stabilize

model, text, out = sys.argv[1:4]
pipe = FingerspellingPipeline.from_pretrained(model)
motion = pipe(text, seed=0)
print(motion.landmarks.shape, "seed", motion.seed)
labels = [pipe.tokenizer.chars[i] if i else "" for i in motion.frame_labels]
hand, trajectory = stabilize(motion.landmarks, motion.trajectory)
save_animation(hand, out, fps=motion.fps, labels=labels, size=480, trajectory=trajectory)
