# Fully pipelined RL framework with high-visibility dashboard, running on Modal

uv venv .venv && source .venv/bin/activate && uv pip install -e .

modal deploy main.py && modal run main.py::sample