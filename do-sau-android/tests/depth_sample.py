"""Makes depth.png, which PhotosOnPhoneTest.kt compares with: the depth of the sample photo from the same model at the same size, run by Python.

  ../do-sau/.venv/bin/python tests/depth_sample.py      needed again only after a change of the model or of the sample photo"""
import pathlib

import numpy as np
import onnxruntime
from PIL import Image

APP = pathlib.Path(__file__).parents[1]
photo = Image.open(APP.parent / "do-sau" / "do_sau" / "static" / "mau.jpg").convert("RGB").resize((252, 168), Image.BILINEAR)
values = (np.asarray(photo, np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]  # as modelInput() in imaging.js
model = onnxruntime.InferenceSession(APP / "models" / "depth-anything-v2-small-quantized.onnx", providers=["CPUExecutionProvider"])
depth = model.run(None, {model.get_inputs()[0].name: values.transpose(2, 0, 1)[None].astype(np.float32)})[0].reshape(168, 252)
grey = (depth - depth.min()) / (depth.max() - depth.min())
Image.fromarray((grey * 255).round().astype(np.uint8)).save(APP / "app" / "src" / "androidTest" / "assets" / "depth.png")
