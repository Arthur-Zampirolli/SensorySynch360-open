FROM python:3.9-slim
WORKDIR /app

# Update package lists and install required packages. Using cached method
RUN --mount=target=/var/lib/apt/lists,type=cache,sharing=locked \
    --mount=target=/var/cache/apt,type=cache,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && apt-get update && apt-get install -y \
    nginx \
    python3-dev \
    build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* 

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY nginx.conf /etc/nginx/nginx.conf

# start.sh chega via bind mount (./pipeline:/app) e roda com /bin/sh; não precisa de chmod no build

#CMD ["./start.sh"]
CMD ["/bin/sh", "./start.sh"]