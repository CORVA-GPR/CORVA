# Supply a trusted, digest-pinned ML base containing the required frameworks.
# Verify the framework imports when building the worker image.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
RUN python -c "import torch, torchvision, transformers, numpy, PIL; print(torch.__version__)"
ENV PYTHONDONTWRITEBYTECODE=1
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
WORKDIR /workspace
