# 知识库爬取 Starter

这个小工具用于给 `customer_hand` 项目建立“真实来源 + MVP 规模”的知识库。

## 目标

先爬取公开官方页面，保存为：

```text
data/knowledge/dyson_like/raw/
data/knowledge/dyson_like/curated/
data/knowledge/dyson_like/metadata/manifest.json
```

## 安装

```bash
pip install -r requirements.txt
```

## 使用

在项目根目录运行：

```bash
python scripts/crawl_kb.py \
  --config config/seed_urls.yml \
  --out data/knowledge/dyson_like
```

## 重要说明

1. 只抓公开页面，不抓登录后页面、客服聊天窗口、小程序、个人信息页面。
2. 爬取前会检查 robots.txt。
3. 默认每次请求间隔 2 秒。
4. 默认不递归抓全站，只抓 seed_urls，避免范围失控。
5. 如果页面内容是强 JS 渲染，requests 可能拿不到正文，需要人工下载或后续改 Playwright。
6. 输出的 Markdown 需要人工复核后再进入正式 RAG。
