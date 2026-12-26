FROM mcr.microsoft.com/devcontainers/python:3-3.12-bookworm

USER root
COPY original/requirements.txt /tmp/regression-requirements.txt
RUN python -m pip --disable-pip-version-check install --no-cache-dir \
    -r /tmp/regression-requirements.txt \
    ipykernel==7.4.0 \
    ipywidgets==8.1.9 \
    jupyterlab==4.7.0 \
    jupyterlab-server==2.29.0 \
    jupyterlab_widgets==3.0.17 \
    && python -m ipykernel install --sys-prefix --name python3 \
    --display-name "Python 3.12 (Regression)" \
    && rm /tmp/regression-requirements.txt

COPY .devcontainer/synthetic-selectivity.jupyterlab-workspace /tmp/synthetic-selectivity.jupyterlab-workspace
USER vscode
RUN JUPYTERLAB_WORKSPACES_DIR=/home/vscode/.jupyter/lab/workspaces \
    jupyter lab workspaces import /tmp/synthetic-selectivity.jupyterlab-workspace
