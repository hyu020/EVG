FROM python:3.11-slim

LABEL maintainer="Huichuan Yu <yuhch5@mail.sysu.edu.cn>"
LABEL description="EVG: Exposure-Visibility Geometry for DNA Methylation and Epigenetic Clocks"

WORKDIR /workspace/EVG

COPY pyproject.toml README.md LICENSE CITATION.cff CHANGELOG.md ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY examples/ ./examples/
COPY notebooks/ ./notebooks/
COPY vignettes/ ./vignettes/
COPY docs/ ./docs/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[analysis]" pytest

CMD ["python", "examples/quickstart_synthetic.py"]
