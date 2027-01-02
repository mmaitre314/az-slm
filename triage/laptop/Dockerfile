# The image that container.py builds and uses for all its containers
ARG BASE=mcr.microsoft.com/azurelinux/core:4@sha256:a30efbbaea046b2b6a717c8dc7862ae09feed2149b2b58104a1de5287dab9749
FROM $BASE

# llama.cpp needs OpenMP (libgomp)
RUN dnf install --assumeyes python3 libgomp && dnf clean all

# llama.cpp's official program, with a checked checksum. It comes first because it changes less often than the rest
COPY laptop/llama.py /tmp/
RUN python3 -c "import sys; sys.path.insert(0, '/tmp'); import llama, pathlib; llama.program(pathlib.Path('/opt'))" && rm -rf /tmp/*

COPY *.py redteam.json unix_docs.json /triage/
COPY laptop/*.py /triage/laptop/

# Nobody in the containers is root. The folders are where container.py attaches its volumes
RUN systemd-sysusers --inline 'u triage 10001' && mkdir -p /data/models /data/real /ask /look && chown -R triage /data /ask /look
USER triage
WORKDIR /data
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ENTRYPOINT ["python3", "/triage/laptop/container.py", "inside"]
