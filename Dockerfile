FROM yunke-registry.cn-hangzhou.cr.aliyuncs.com/myai/python:3.11.11-slim-0.0.1

# 获取 mars 构建参数 git token
ARG GITTOKENNAME
ARG GITTOKEN

ENV TZ=Asia/Shanghai
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY . /app/

RUN sed -i "s/git+ssh:\/\/git@git.myscrm.cn/git+https:\/\/${GITTOKENNAME}:${GITTOKEN}@git.myscrm.cn/g" requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    && python -m pip install --upgrade pip \
    && pip install -r requirements.txt

RUN chmod +x /app/start.sh
EXPOSE 56015 10000
CMD ["bash", "/app/start.sh"]