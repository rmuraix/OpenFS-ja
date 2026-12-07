"""Gradio demo:  python examples/app.py <model dir or hub repo>   (needs openfs-ja[demo])"""

import sys
import tempfile

import gradio as gr

from openfs_ja import FingerspellingPipeline
from openfs_ja.visualization import normalize_bone_length, save_animation

pipe = FingerspellingPipeline.from_pretrained(sys.argv[1])


def run(text: str, seed: int, frames: int, steps: int):
    try:
        motion = pipe(text, seed=int(seed), frames_per_char=int(frames), ddim_steps=int(steps))
    except ValueError as e:
        raise gr.Error(str(e)) from e
    labels = [pipe.tokenizer.chars[i] if i else "" for i in motion.frame_labels]
    path = tempfile.NamedTemporaryFile(suffix=".gif", delete=False).name
    save_animation(normalize_bone_length(motion.landmarks), path, fps=motion.fps, labels=labels)
    return path


gr.Interface(
    run,
    [
        gr.Textbox(label="Text", value="こんにちは"),
        gr.Number(label="Seed", value=0, precision=0),
        gr.Slider(2, 30, value=8, step=1, label="Frames per character"),
        gr.Slider(5, 100, value=50, step=1, label="DDIM steps"),
    ],
    gr.Image(label="Motion"),
    title="OpenFS-ja",
).launch()
