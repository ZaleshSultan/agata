FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OSINT_DATA_DIR=/data
WORKDIR /app
COPY upstream/pyproject.toml upstream/constraints.txt ./
COPY upstream/app/ ./app/
RUN pip install -c constraints.txt . && mkdir /data && chown 10001:10001 /data
RUN pip install -c constraints.txt sherlock-project==0.16.2 aliens-eye==2.12.0
COPY upstream/migrations/ ./migrations/
COPY upstream/alembic.ini ./
COPY github_api.py provision.py ./
COPY collectors/ ./
RUN chmod -R a+rX /app
USER 10001:10001
CMD ["uvicorn","github_api:app","--host","0.0.0.0","--port","8080","--ssl-keyfile","/certs/server.key","--ssl-certfile","/certs/server.crt","--workers","1","--no-access-log"]
