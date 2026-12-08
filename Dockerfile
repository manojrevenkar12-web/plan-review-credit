FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY configs ./configs
COPY src ./src
RUN pip install --no-cache-dir -e .
# train the served bundle at build time (style A; style B stays in shadow mode)
RUN cd src && python -m prc.cli train --seed 1
EXPOSE 8080
CMD ["uvicorn", "prc.service.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080", "--app-dir", "src"]
