# The image for container.py, which builds it. Both containers use it.
ARG PYTHON=docker.io/library/python:3.14-slim
FROM $PYTHON

# llama.cpp needs OpenMP
RUN apt-get update && apt-get install --yes --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# llama.cpp's official program, with a checked checksum. It comes first because it changes less often than the rest
COPY laptop/llama.py /tmp/
RUN python3 -c "import sys; sys.path.insert(0, '/tmp'); import llama, pathlib; llama.program(pathlib.Path('/opt'))" && rm -rf /tmp/*

COPY *.py redteam.json unix_docs.json /triage/
COPY laptop/*.py /triage/laptop/

# Nobody in the containers is root. The folders are where container.py attaches its volumes
RUN useradd --uid 10001 --no-create-home triage && mkdir -p /data/models /ask /look && chown -R triage /data /ask /look
USER triage
WORKDIR /data
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ENTRYPOINT ["python3", "/triage/laptop/container.py", "inside"]
