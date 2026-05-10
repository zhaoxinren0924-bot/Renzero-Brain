"""
RSS Scout -- fetches signals from RSS/Atom feeds.

Usage:
    scout = RssScout.from_starter_pack()        # curated STARTER_FEEDS
    scout = RssScout.from_urls(["url1","url2"]) # plain URL list
    signals = await scout.fetch()
"""

from __future__ import annotations

import asyncio
import hashlib
import html
import logging
import re
from typing import Optional
from xml.etree import ElementTree as ET

import httpx

_log = logging.getLogger(__name__)

_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

_LAYER_KEYWORDS: dict[str, list[str]] = {
    "L0": ["electricity","power grid","data center energy","pue","kilowatt","megawatt",
           "gigawatt","nuclear","solar farm","energy storage","utility","power plant",
           "电力","能源","数据中心能耗","电价","核电","可再生能源"],
    "L1": ["grid","interconnect","substation","transmission","pjm","ercot","caiso",
           "miso","permitting","interconnection queue","grid operator","load growth",
           "电网","变电站","输电","配电"],
    "L2": ["tsmc","nvidia","amd","intel foundry","gpu","hbm","cowos","soic",
           "advanced packaging","packaging","foundry","wafer","chip","semiconductor",
           "h100","h200","b200","gb200","mi300","mi325","blackwell","hopper",
           "trainium","ascend","gaudi","supply chain","lead time","chiplet",
           "smic","sk hynix","micron","3nm","2nm","台积电","英伟达","算力","芯片",
           "封装","存储","代工","供应链"],
    "L3": ["llm","large language model","inference","training","tokens","benchmark",
           "efficiency","anthropic","openai","gemini","claude","gpt","deepseek",
           "llama","mistral","model release","foundation model","transformer",
           "rlhf","quantization","context window","reasoning model",
           "大模型","推理","训练效率","基础模型","语言模型"],
    "L4": ["revenue","arr","enterprise ai","api calls","deployment","saas",
           "azure","aws","gcp","coreweave","monetization","ai adoption",
           "cloud ai","ai platform","enterprise contract","inference cost",
           "商业化","营收","企业部署","云计算"],
    "L5": ["regulation","export control","bis ","chips act","entity list",
           "legislation","policy","geopolit","sanction","tariff","cfius",
           "diffusion rule","advanced computing","ai act","commerce department",
           "trade restriction","national security","miit","mofcom",
           "监管","出口管制","芯片法案","地缘","制裁","工信部","商务部"],
}

_DOMAIN_LAYER_HINTS: dict[str, list[str]] = {
    "semianalysis.com":      ["L2"],
    "thechipletter":         ["L2"],
    "semiengineering.com":   ["L2"],
    "digitimes.com":         ["L2"],
    "spectrum.ieee.org":     ["L2","L3"],
    "nvidianews.nvidia.com": ["L2"],
    "investor.amd.com":      ["L2"],
    "newsroom.intel.com":    ["L2"],
    "utilitydive.com":       ["L0","L1"],
    "greentechmedia.com":    ["L0","L1"],
    "spglobal.com":          ["L0"],
    "commerce.gov":          ["L5"],
    "federalregister.gov":   ["L5"],
    "lawfaremedia.org":      ["L5"],
    "cset.georgetown.edu":   ["L5","L2"],
    "chinatalk.media":       ["L5","L2"],
    "interconnects.ai":      ["L3"],
    "importai":              ["L3","L5"],
    "anthropic.com":         ["L3"],
    "openai.com":            ["L3"],
    "blog.google":           ["L3"],
    "jiqizhixin.com":        ["L3"],
    "36kr.com":              ["L3","L4"],
    "leiphone.com":          ["L2","L3"],
    "eetimes.com":           ["L2"],
    "tomshardware.com":      ["L2"],
    "axios.com":             ["L4","L5"],
    "reuters.com":           ["L5","L2"],
    "nytimes.com":           ["L3","L5"],
}


def _classify_layer(text: str, source_url: str = "") -> list[str]:
    for domain, layers in _DOMAIN_LAYER_HINTS.items():
        if domain in source_url:
            return layers
    text_lower = text.lower()
    matched = [layer for layer, kws in _LAYER_KEYWORDS.items()
               if any(kw in text_lower for kw in kws)]
    return matched or ["L2"]


def _strip_html(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", text)).strip()


def _signal_id(url: str, title: str) -> str:
    return "rss-" + hashlib.sha256((url + title).encode()).hexdigest()[:16]


def _parse_date(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    try:
        from email.utils import parsedate_to_datetime
        return parsedate_to_datetime(s).isoformat()
    except Exception:
        return None


def _parse_feed(xml_bytes: bytes, source_url: str) -> list[dict]:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    items: list[dict] = []

    for item in root.findall(".//item"):
        t = item.find("title"); l = item.find("link")
        d = item.find("description"); p = item.find("pubDate")
        title   = _strip_html(t.text or "") if t is not None else ""
        link    = (l.text or "").strip() if l is not None else source_url
        desc    = _strip_html(d.text or "") if d is not None else ""
        content = f"{title}. {desc}"[:2000].strip()
        if content:
            items.append({"signal_id": _signal_id(link, title),
                          "content": content, "pub": _parse_date(p.text if p is not None else None),
                          "source_url": link})

    for entry in root.findall("atom:entry", ns):
        t = entry.find("atom:title", ns); l = entry.find("atom:link", ns)
        s = entry.find("atom:summary", ns); u = entry.find("atom:updated", ns)
        title   = _strip_html(t.text or "") if t is not None else ""
        link    = l.get("href", source_url) if l is not None else source_url
        summary = _strip_html(s.text or "") if s is not None else ""
        content = f"{title}. {summary}"[:2000].strip()
        if content:
            items.append({"signal_id": _signal_id(link, title),
                          "content": content, "pub": _parse_date(u.text if u is not None else None),
                          "source_url": link})
    return items


class RssScout:

    def __init__(
        self,
        feed_specs: list,
        *,
        timeout_sec: float = 20.0,
        max_per_feed: int  = 20,
    ) -> None:
        from renzero_brain.run.feeds import FeedSpec as _FS
        self._specs: list[tuple[str, float, list[str]]] = []
        for item in feed_specs:
            if isinstance(item, _FS):
                self._specs.append((item.url, item.reliability, list(item.layers)))
            elif isinstance(item, tuple):
                self._specs.append((item[0], item[1], []))
            else:
                self._specs.append((str(item), 0.60, []))
        self._timeout      = timeout_sec
        self._max_per_feed = max_per_feed

    @classmethod
    def from_urls(cls, urls: list[str], **kw) -> "RssScout":
        return cls(urls, **kw)

    @classmethod
    def from_starter_pack(cls, **kw) -> "RssScout":
        from renzero_brain.run.feeds import STARTER_FEEDS
        return cls(STARTER_FEEDS, **kw)

    async def fetch(self) -> list[dict]:
        tasks   = [self._fetch_one(url, rel, hints) for url, rel, hints in self._specs]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        seen: set[str] = set()
        signals: list[dict] = []
        for r in results:
            if isinstance(r, Exception):
                _log.warning("Feed error: %s", r); continue
            for sig in r:
                if sig["signal_id"] not in seen:
                    seen.add(sig["signal_id"]); signals.append(sig)
        _log.info("Scout: %d unique signals from %d feeds", len(signals), len(self._specs))
        return signals

    async def _fetch_one(self, url: str, reliability: float, layer_hints: list[str]) -> list[dict]:
        try:
            headers = {"User-Agent": _USER_AGENT,
                       "Accept": "application/rss+xml,application/atom+xml,text/xml,*/*"}
            async with httpx.AsyncClient(timeout=self._timeout, follow_redirects=True) as c:
                resp = await c.get(url, headers=headers)
                resp.raise_for_status()
                raw = _parse_feed(resp.content, url)
        except Exception as exc:
            _log.warning("Feed %s: %s", url[:60], exc); return []

        result = []
        for item in raw[:self._max_per_feed]:
            layers = layer_hints if layer_hints else _classify_layer(item["content"], url)
            result.append({
                "signal_id":          item["signal_id"],
                "kind":               "market",
                "content":            item["content"],
                "reliability":        reliability,
                "timestamp":          item.get("pub"),
                "layer_tags":         layers,
                "cascade_relevance":  0.6 if len(layers) > 1 else 0.4,
                "source_url":         item["source_url"],
            })
        return result
