# APF, the Animal Pose Forecasting library

APF is a library for training, simulating from, and evaluating
agent-centric autoregressive models of animal behavior from
tracked pose.  Unlike standard world-frame approaches, agent-centric
models input egocentric sensory observations and output egocentric
movements, mirroring the biological constraint that animals observe and
act on the world from their own reference frame.  Social behavior emerges
from agents independently sensing and responding to one another.

## Coding conventions for APF itself

- Don't mark functions that modify their arguments with a 'bang' suffix
  (e.g. `_bang` or `_bang_bang`).  Say in the docstring which arguments
  are modified in place.
