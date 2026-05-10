"""
Curated RSS feed list for Renzero Brain.

Selection criteria:
  1. Signal value  -- does this source publish content about AI infrastructure
                      constraints, not just product news?
  2. Reliability   -- does it publish consistently, with accurate sourcing?
  3. Timeliness    -- does it break news or follow days later?
  4. Layer coverage -- which L0-L5 layers does it primarily inform?

Each entry is a FeedSpec with:
  url            -- the RSS/Atom endpoint
  name           -- display name
  layers         -- primary constraint layers this feed informs
  reliability    -- source reliability prior (0.5 = unknown, 0.9 = high)
  language       -- "en" | "zh"
  notes          -- why this feed is in the list
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeedSpec:
    url:         str
    name:        str
    layers:      tuple[str, ...]
    reliability: float = 0.6
    language:    str   = "en"
    notes:       str   = ""


# ====================================================================
# TIER 1: Specialist / High-signal  (reliability 0.80-0.95)
# These feeds publish original analysis or primary sourcing.
# Every item is worth reading.
# ====================================================================

TIER1: list[FeedSpec] = [

    # ── L2 Compute (semiconductor, supply chain) ──────────────────

    FeedSpec(
        url         = "https://www.semianalysis.com/feed",
        name        = "SemiAnalysis",
        layers      = ("L2",),
        reliability = 0.92,
        notes       = "Best English-language deep-dive on TSMC / CoWoS / HBM / GPU economics. "
                      "Dylan Patel's analysis consistently breaks pricing and capacity news weeks "
                      "before mainstream outlets.",
    ),
    FeedSpec(
        url         = "https://semianalysis.substack.com/feed",
        name        = "SemiAnalysis (Substack mirror)",
        layers      = ("L2",),
        reliability = 0.92,
        notes       = "Substack mirror -- use if main site blocks bot UA.",
    ),
    FeedSpec(
        url         = "https://thechipletter.substack.com/feed",
        name        = "The Chip Letter",
        layers      = ("L2",),
        reliability = 0.85,
        notes       = "Detailed coverage of semiconductor manufacturing, process nodes, "
                      "packaging technology. More historical/analytical than breaking news.",
    ),
    FeedSpec(
        url         = "https://semiengineering.com/feed/",
        name        = "Semiconductor Engineering",
        layers      = ("L2",),
        reliability = 0.82,
        notes       = "Technical publication covering advanced packaging, EDA, process nodes. "
                      "Strong on CoWoS, HBM integration, chiplet architectures.",
    ),
    FeedSpec(
        url         = "https://www.digitimes.com/rss/rss.asp",
        name        = "Digitimes",
        layers      = ("L2", "L4"),
        reliability = 0.80,
        notes       = "Taiwan supply-chain bible. Best for TSMC capacity, packaging lead times, "
                      "and ODM/OEM channel checks. Some content behind paywall but titles + "
                      "first paragraphs still carry signal.",
    ),
    FeedSpec(
        url         = "https://spectrum.ieee.org/feeds/feed.rss",
        name        = "IEEE Spectrum",
        layers      = ("L2", "L3"),
        reliability = 0.83,
        notes       = "IEEE's technical magazine. Slower to break news but authoritative on "
                      "chip architecture, AI model efficiency, and power/thermal constraints.",
    ),
    FeedSpec(
        url         = "https://interconnects.ai/feed",
        name        = "Interconnects (Nathan Lambert)",
        layers      = ("L3",),
        reliability = 0.85,
        notes       = "Ex-Hugging Face researcher. Best on RL, RLHF, inference efficiency, "
                      "model architecture trends. High signal for L3 model efficiency.",
    ),
    FeedSpec(
        url         = "https://importai.substack.com/feed",
        name        = "Import AI (Jack Clark)",
        layers      = ("L3", "L5"),
        reliability = 0.84,
        notes       = "Jack Clark (Anthropic co-founder). Weekly synthesis of AI research "
                      "and policy. Strong on both frontier model progress and regulatory trends.",
    ),
    FeedSpec(
        url         = "https://www.chinatalk.media/feed",
        name        = "ChinaTalk",
        layers      = ("L5", "L2"),
        reliability = 0.84,
        notes       = "Best English-language source for China semiconductor policy, "
                      "export control impacts on SMIC/YMTC, and domestic AI chip ecosystem.",
    ),

    # ── L5 Macro / Policy ─────────────────────────────────────────

    FeedSpec(
        url         = "https://www.lawfaremedia.org/feed",
        name        = "Lawfare",
        layers      = ("L5",),
        reliability = 0.86,
        notes       = "National security law blog with authoritative coverage of BIS export "
                      "controls, CFIUS reviews, and AI governance. Slower but very accurate.",
    ),
    FeedSpec(
        url         = "https://cset.georgetown.edu/feed/",
        name        = "CSET Georgetown",
        layers      = ("L5", "L2"),
        reliability = 0.88,
        notes       = "Center for Security and Emerging Technology. Research-grade analysis "
                      "of AI supply chain, semiconductor export controls, and China tech policy.",
    ),

    # ── L0/L1 Energy / Grid ───────────────────────────────────────

    FeedSpec(
        url         = "https://www.utilitydive.com/feeds/news/",
        name        = "Utility Dive",
        layers      = ("L0", "L1"),
        reliability = 0.82,
        notes       = "Best specialist publication for US grid interconnection, utility "
                      "capacity planning, and data center power demand impact on grid operators.",
    ),
    FeedSpec(
        url         = "https://www.greentechmedia.com/feed/",
        name        = "Wood Mackenzie (GTM)",
        layers      = ("L0", "L1"),
        reliability = 0.80,
        notes       = "Clean energy and grid analytics. Strong on renewable buildout timelines, "
                      "PPA pricing, and grid stability issues relevant to data center siting.",
    ),
    FeedSpec(
        url         = "https://www.spglobal.com/commodityinsights/en/ci/rss.html",
        name        = "S&P Global Commodity Insights",
        layers      = ("L0",),
        reliability = 0.82,
        notes       = "Natural gas, power pricing, LNG. Key for L0 energy cost trends.",
    ),
]

# ====================================================================
# TIER 2: High-quality general tech  (reliability 0.65-0.80)
# Good volume, reasonable accuracy, occasional L2-L5 signal.
# Filter aggressively by keyword.
# ====================================================================

TIER2: list[FeedSpec] = [

    FeedSpec(
        url         = "https://feeds.arstechnica.com/arstechnica/technology-lab",
        name        = "Ars Technica Tech Lab",
        layers      = ("L2", "L3"),
        reliability = 0.72,
        notes       = "Strong hardware and chip architecture coverage. Better signal density "
                      "than general tech sites. The 'Technology Lab' subcategory is more "
                      "focused than the main feed.",
    ),
    FeedSpec(
        url         = "https://www.eetimes.com/feed/",
        name        = "EE Times",
        layers      = ("L2",),
        reliability = 0.74,
        notes       = "Industry trade publication for electronics engineers. "
                      "Good for chip design trends, packaging, and test/measurement.",
    ),
    FeedSpec(
        url         = "https://www.tomshardware.com/feeds/all",
        name        = "Tom's Hardware",
        layers      = ("L2",),
        reliability = 0.68,
        notes       = "GPU benchmarks, hardware releases, supply availability. "
                      "Noisy (lots of consumer hardware) but good for GPU pricing signals.",
    ),
    FeedSpec(
        url         = "https://www.technologyreview.com/feed/",
        name        = "MIT Technology Review",
        layers      = ("L3", "L5"),
        reliability = 0.76,
        notes       = "Thoughtful AI coverage with a research angle. Good for model efficiency "
                      "breakthroughs and AI policy analysis.",
    ),
    FeedSpec(
        url         = "https://techcrunch.com/category/artificial-intelligence/feed/",
        name        = "TechCrunch AI",
        layers      = ("L3", "L4"),
        reliability = 0.65,
        notes       = "High volume, some noise. Best for funding rounds (AI labs, cloud "
                      "infrastructure), enterprise AI adoption announcements.",
    ),
    FeedSpec(
        url         = "https://venturebeat.com/category/ai/feed/",
        name        = "VentureBeat AI",
        layers      = ("L3", "L4"),
        reliability = 0.64,
        notes       = "Similar to TechCrunch. Useful for enterprise AI deployment signals.",
    ),
    FeedSpec(
        url         = "https://www.theregister.com/headlines.atom",
        name        = "The Register",
        layers      = ("L2", "L4"),
        reliability = 0.70,
        notes       = "British tech publication with good chip and cloud coverage. "
                      "Skeptical editorial angle can surface contrarian signals.",
    ),
    FeedSpec(
        url         = "https://www.wired.com/feed/category/business/latest/rss",
        name        = "Wired Business",
        layers      = ("L4", "L5"),
        reliability = 0.67,
        notes       = "AI business and policy. Slower than TechCrunch but better quality.",
    ),
    FeedSpec(
        url         = "https://www.theverge.com/rss/index.xml",
        name        = "The Verge",
        layers      = ("L3", "L4"),
        reliability = 0.65,
        notes       = "Consumer-focused but breaks product launches. Useful for L3 model "
                      "releases and L4 consumer AI adoption.",
    ),
    FeedSpec(
        url         = "https://feeds.reuters.com/reuters/technologyNews",
        name        = "Reuters Technology",
        layers      = ("L5", "L2"),
        reliability = 0.78,
        notes       = "Wire service. Most reliable for breaking regulatory news (export controls, "
                      "CFIUS, sanctions). Terse but accurate.",
    ),
    FeedSpec(
        url         = "https://www.axios.com/feeds/feed.rss",
        name        = "Axios Tech",
        layers      = ("L4", "L5"),
        reliability = 0.72,
        notes       = "Good for business model news and policy. 'Smart brevity' format "
                      "means titles carry most of the signal.",
    ),
    FeedSpec(
        url         = "https://rss.nytimes.com/services/xml/rss/nyt/Technology.xml",
        name        = "NYT Technology",
        layers      = ("L3", "L5"),
        reliability = 0.74,
        notes       = "Best for AI governance and frontier model coverage reaching "
                      "mainstream consensus. Useful for tracking when a trend has hit "
                      "consensus (i.e., Alpha opportunity may be closing).",
    ),
    FeedSpec(
        url         = "https://lastweekinai.substack.com/feed",
        name        = "Last Week in AI",
        layers      = ("L3",),
        reliability = 0.72,
        notes       = "Weekly digest of AI research papers and product releases. "
                      "Good signal density for L3 model efficiency tracking.",
    ),
]

# ====================================================================
# TIER 3: Chinese-language ecosystem  (reliability 0.60-0.75)
# Essential for L3 model efficiency (domestic Chinese labs),
# L2 compute (domestic chip progress), and L5 macro (MIIT policy).
# ====================================================================

TIER3_ZH: list[FeedSpec] = [

    FeedSpec(
        url         = "https://36kr.com/feed",
        name        = "36氪",
        layers      = ("L3", "L4"),
        reliability = 0.70,
        language    = "zh",
        notes       = "China's leading tech media for startup funding and AI product news. "
                      "Best for tracking domestic AI lab funding (Moonshot, Zhipu, MiniMax) "
                      "and enterprise AI adoption in China.",
    ),
    FeedSpec(
        url         = "https://www.leiphone.com/feed",
        name        = "雷锋网",
        layers      = ("L2", "L3"),
        reliability = 0.68,
        language    = "zh",
        notes       = "Chinese tech news with strong AI and chip coverage. "
                      "Good for domestic GPU alternatives (Huawei Ascend, Cambricon) "
                      "and Chinese LLM benchmarks.",
    ),
    FeedSpec(
        url         = "https://www.infoq.cn/feed",
        name        = "InfoQ China",
        layers      = ("L3",),
        reliability = 0.70,
        language    = "zh",
        notes       = "Technical practitioner community. Good for inference optimization, "
                      "deployment patterns, and model efficiency in production.",
    ),
    FeedSpec(
        url         = "https://www.jiqizhixin.com/rss",
        name        = "机器之心 (Synced)",
        layers      = ("L3",),
        reliability = 0.73,
        language    = "zh",
        notes       = "China's most cited AI research media. Covers model releases, "
                      "benchmark results, and research breakthroughs from Chinese labs.",
    ),
    FeedSpec(
        url         = "https://www.sohu.com/rss/channel/it.xml",
        name        = "搜狐IT",
        layers      = ("L4", "L5"),
        reliability = 0.58,
        language    = "zh",
        notes       = "General Chinese IT news. Lower signal density but useful for "
                      "catching policy announcements from MIIT and MOFCOM.",
    ),
]

# ====================================================================
# TIER 4: Official / Primary sources  (reliability 0.90-0.98)
# Low volume, very high precision. Every item is material.
# ====================================================================

TIER4_OFFICIAL: list[FeedSpec] = [

    FeedSpec(
        url         = "https://www.commerce.gov/feeds/news",
        name        = "US Commerce Department",
        layers      = ("L5",),
        reliability = 0.95,
        notes       = "Primary source for BIS export control rules, CHIPS Act grants, "
                      "and trade policy. Low volume (~5/week) but every item is material.",
    ),
    FeedSpec(
        url         = "https://www.federalregister.gov/api/v1/articles.rss?"
                      "conditions%5Bagencies%5D%5B%5D=industry-and-security-bureau",
        name        = "Federal Register: BIS",
        layers      = ("L5",),
        reliability = 0.98,
        notes       = "The actual text of BIS export control regulations as they are filed. "
                      "This is where AI Diffusion Rule and Entity List updates appear first.",
    ),
    FeedSpec(
        url         = "https://newsroom.intel.com/feed/",
        name        = "Intel Newsroom",
        layers      = ("L2",),
        reliability = 0.88,
        notes       = "Official Intel press releases. Critical for Intel Foundry capacity "
                      "announcements and process node milestones.",
    ),
    FeedSpec(
        url         = "https://nvidianews.nvidia.com/releases.rss",
        name        = "NVIDIA Newsroom",
        layers      = ("L2",),
        reliability = 0.90,
        notes       = "Official NVIDIA press releases. GPU launch dates, "
                      "financial guidance revisions, partnership announcements.",
    ),
    FeedSpec(
        url         = "https://investor.amd.com/rss/news-releases.xml",
        name        = "AMD Investor Relations",
        layers      = ("L2",),
        reliability = 0.88,
        notes       = "Official AMD releases. MI300X / MI325X availability, "
                      "data center revenue guidance.",
    ),
    FeedSpec(
        url         = "https://www.anthropic.com/rss.xml",
        name        = "Anthropic Blog",
        layers      = ("L3",),
        reliability = 0.90,
        notes       = "Official Anthropic model and safety research releases.",
    ),
    FeedSpec(
        url         = "https://openai.com/blog/rss.xml",
        name        = "OpenAI Blog",
        layers      = ("L3",),
        reliability = 0.90,
        notes       = "Official OpenAI product and research releases.",
    ),
    FeedSpec(
        url         = "https://blog.google/technology/ai/rss/",
        name        = "Google AI Blog",
        layers      = ("L3",),
        reliability = 0.88,
        notes       = "Google / DeepMind model and research releases.",
    ),
]

# ====================================================================
# Assembled collections for different use cases
# ====================================================================

# Full list -- all tiers
ALL_FEEDS: list[FeedSpec] = TIER1 + TIER2 + TIER3_ZH + TIER4_OFFICIAL

# Minimum starter pack: high-signal, manageable volume
STARTER_FEEDS: list[FeedSpec] = [
    # Tier 1 must-haves
    *[f for f in TIER1 if f.reliability >= 0.82],
    # Tier 2 best picks
    FeedSpec(
        url="https://feeds.arstechnica.com/arstechnica/technology-lab",
        name="Ars Technica Tech Lab", layers=("L2","L3"), reliability=0.72),
    FeedSpec(
        url="https://feeds.reuters.com/reuters/technologyNews",
        name="Reuters Technology", layers=("L5","L2"), reliability=0.78),
    FeedSpec(
        url="https://www.technologyreview.com/feed/",
        name="MIT Technology Review", layers=("L3","L5"), reliability=0.76),
    # Official
    FeedSpec(
        url="https://nvidianews.nvidia.com/releases.rss",
        name="NVIDIA Newsroom", layers=("L2",), reliability=0.90),
    FeedSpec(
        url="https://www.commerce.gov/feeds/news",
        name="US Commerce Department", layers=("L5",), reliability=0.95),
    FeedSpec(
        url="https://www.anthropic.com/rss.xml",
        name="Anthropic Blog", layers=("L3",), reliability=0.90),
    FeedSpec(
        url="https://www.jiqizhixin.com/rss",
        name="机器之心", layers=("L3",), reliability=0.73, language="zh"),
    FeedSpec(
        url="https://36kr.com/feed",
        name="36氪", layers=("L3","L4"), reliability=0.70, language="zh"),
]


def urls_for_config(feeds: list[FeedSpec] | None = None) -> list[str]:
    """Return a plain list of URLs for config.toml / env var."""
    return [f.url for f in (feeds or STARTER_FEEDS)]


def feeds_by_layer(layer_id: str, feeds: list[FeedSpec] | None = None) -> list[FeedSpec]:
    """Return feeds that cover a given layer."""
    return [f for f in (feeds or ALL_FEEDS) if layer_id in f.layers]
