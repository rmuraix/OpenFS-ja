"""Gradio demo:  python examples/app.py <model dir or hub repo>   (needs openfs-ja[demo])"""

import sys
import tempfile

import gradio as gr

from openfs_ja import FingerspellingPipeline
from openfs_ja.visualization import normalize_bone_length, save_animation

pipe = FingerspellingPipeline.from_pretrained(sys.argv[1])


def run(text: str, seed: int, speed: float, steps: int):
    try:
        motion = pipe(text, seed=int(seed), speed=float(speed), ddim_steps=int(steps))
    except ValueError as e:
        raise gr.Error(str(e)) from e
    labels = [pipe.tokenizer.chars[i] if i else "" for i in motion.frame_labels]
    path = tempfile.NamedTemporaryFile(suffix=".gif", delete=False).name
    save_animation(
        normalize_bone_length(motion.landmarks),
        path,
        fps=motion.fps,
        labels=labels,
        trajectory=motion.trajectory,
    )
    return path


gr.Interface(
    run,
    [
        gr.Textbox(label="Text", value="こんにちは"),
        gr.Number(label="Seed", value=0, precision=0),
        gr.Slider(0.5, 2.0, value=1.0, step=0.1, label="Speed"),
        gr.Slider(5, 100, value=50, step=1, label="DDIM steps"),
    ],
    gr.Image(label="Motion"),
    title="OpenFS-ja",
).launch()
