#!/usr/bin/env bash
# 运行本项目的回归测试：
#   1. qqadmin 环境：模型/推理、数据流程、RecallStore 单元测试
#   2. AstrBot 容器：使用真实 Image/File 组件和假 bot 的插件测试
# 插件测试不会连接 QQ，也不会调用真实 delete_msg。

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "== [1/2] qqadmin 单元/模型测试 =="
conda run --no-capture-output -n qqadmin \
    python -m unittest discover -s tests/unit -v

echo "== [2/2] AstrBot 插件测试 =="
cd "$REPO_ROOT/deploy/astrbot"

if ! docker ps --format '{{.Names}}' | grep -qx 'astrbot'; then
    echo "错误：AstrBot 容器未运行。请先执行 docker compose up -d" >&2
    exit 1
fi

cleanup() {
    docker compose exec -T astrbot rm -rf /tmp/meme_admin_tests >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker compose exec -T astrbot rm -rf /tmp/meme_admin_tests
docker cp "$REPO_ROOT/tests" astrbot:/tmp/meme_admin_tests
docker compose exec -T astrbot \
    python -m unittest discover -s /tmp/meme_admin_tests/plugin -v

echo "== 全部测试通过 =="
