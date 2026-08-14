FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y \
        software-properties-common \
        gcc \
        g++ \
        libgomp1 && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y \
        python3.11 \
        python3.11-venv \
        python3.11-dev \
        python3.11-distutils && \
    rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as default
RUN ln -sf /usr/bin/python3.11 /usr/bin/python3

ENV VIRTUAL_ENV=/opt/venv/minesi
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
ENV WORKDIR=/mnt/project

# Create the virtual environment
RUN python3 -m venv $VIRTUAL_ENV

WORKDIR $WORKDIR

# Copy the project files
COPY src ./src
COPY pyproject.toml README.md LICENSE ./

# Install the package in editable form
RUN pip install -e .

CMD ["/bin/bash"]