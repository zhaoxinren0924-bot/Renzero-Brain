"""
AI Infrastructure Domain Configuration.

Wraps the current hardcoded AI infrastructure knowledge
(entities, causal edges, sources) into the DomainConfig interface.
This is the reference implementation showing what a domain looks like.
"""

from __future__ import annotations
from renzero_brain.domain.base import (
    DomainConfig, LayerSpec, EntitySpec, CausalEdgeSpec,
    SignalSourceSpec, PredictionTemplateSpec,
)


class AIInfrastructureDomain(DomainConfig):

    @property
    def domain_id(self) -> str:
        return "ai_infrastructure"

    @property
    def domain_name(self) -> str:
        return "AI Infrastructure & Semiconductor Supply Chain"

    @property
    def domain_description(self) -> str:
        return (
            "Tracks causal constraints from energy and physical infrastructure "
            "through compute hardware, AI models, and cloud applications, to "
            "geopolitical and regulatory macro forces. Focus: non-consensus "
            "inflection points in AI compute availability and pricing."
        )

    def layers(self) -> list[LayerSpec]:
        return [
            LayerSpec("L0","Energy & Power","Grid capacity, power availability for datacenters","1B3A6B",
                      ["energy","power","grid","electricity","datacenter power","MW","GW"]),
            LayerSpec("L1","Grid Infrastructure","Physical network capacity, interconnects","0E6B8C",
                      ["PJM","ERCOT","CAISO","grid","interconnect","transmission"]),
            LayerSpec("L2","Compute Hardware","Chips, packaging, memory, manufacturing capacity","1A7A4A",
                      ["TSMC","NVIDIA","AMD","CoWoS","HBM","wafer","foundry","GPU","chip","semiconductor"]),
            LayerSpec("L3","AI Models","Model training and inference infrastructure","5B2D8E",
                      ["Anthropic","OpenAI","Meta","Claude","GPT","Llama","training","inference","model"]),
            LayerSpec("L4","AI Applications","Cloud platforms and AI service delivery","D97A00",
                      ["Azure","AWS","GCP","CoreWeave","cloud","inference","API","deployment"]),
            LayerSpec("L5","Macro & Regulatory","Export controls, policy, geopolitics","B22020",
                      ["BIS","EAR","CHIPS Act","export control","regulation","tariff","sanction"]),
        ]

    def entities(self) -> list[EntitySpec]:
        return [
            # L2 Compute — Foundries
            EntitySpec("company","tsmc","TSMC",
                       ["taiwan semiconductor","tsmc","台积电"],"L2",
                       "World's largest contract chip manufacturer. Sole HVM source for CoWoS-L."),
            EntitySpec("company","samsung-foundry","Samsung Foundry",
                       ["samsung foundry","samsung fab","三星代工"],"L2"),
            EntitySpec("company","smic","SMIC",
                       ["smic","中芯国际","semiconductor manufacturing international"],"L2",
                       "China's largest foundry. Subject to EAR/Entity List restrictions."),
            EntitySpec("company","intel-foundry","Intel Foundry",
                       ["intel foundry","IFS","intel fabrication"],"L2"),

            # L2 — Advanced Packaging
            EntitySpec("hardware","cowos","CoWoS",
                       ["cowos","chip on wafer on substrate","CoWoS-L","CoWoS-R","advanced packaging"],"L2",
                       "TSMC advanced packaging for HBM integration. Critical for H100/H200/B200."),

            # L2 — Memory
            EntitySpec("company","sk-hynix","SK Hynix",
                       ["sk hynix","hynix","SK하이닉스"],"L2"),
            EntitySpec("company","micron","Micron",
                       ["micron","micron technology"],"L2"),
            EntitySpec("hardware","hbm3e","HBM3e",
                       ["hbm3e","hbm3","high bandwidth memory","HBM"],"L2",
                       "High-bandwidth memory stacked on H200/B200 via CoWoS."),

            # L2 — GPUs
            EntitySpec("hardware","nvidia-h100","H100",
                       ["h100","nvidia h100","hopper"],"L2"),
            EntitySpec("hardware","nvidia-h200","H200",
                       ["h200","nvidia h200","h200 sxm"],"L2",
                       "NVIDIA Hopper H200. Requires CoWoS + HBM3e."),
            EntitySpec("hardware","nvidia-b200","B200",
                       ["b200","blackwell","gb200","nvl72","nvidia b200"],"L2",
                       "NVIDIA Blackwell B200. Higher CoWoS density than H200."),
            EntitySpec("company","nvidia","NVIDIA",
                       ["nvidia","英伟达"],"L2"),
            EntitySpec("company","amd","AMD",
                       ["amd","advanced micro devices"],"L2"),

            # L2 — Chinese chips
            EntitySpec("company","huawei-hisi","Huawei HiSilicon",
                       ["huawei","hisilicon","华为海思","ascend"],"L2"),
            EntitySpec("company","yangtze-memory","YMTC",
                       ["ymtc","yangtze memory","长江存储"],"L2"),

            # L3 — AI Labs
            EntitySpec("company","anthropic","Anthropic",
                       ["anthropic","claude"],"L3"),
            EntitySpec("company","openai","OpenAI",
                       ["openai","open ai","gpt","chatgpt"],"L3"),
            EntitySpec("company","meta-ai","Meta AI",
                       ["meta ai","meta","llama","facebook ai"],"L3"),
            EntitySpec("company","deepseek","DeepSeek",
                       ["deepseek","deep seek","深度求索"],"L3"),

            # L4 — Cloud
            EntitySpec("company","microsoft-azure","Microsoft Azure",
                       ["azure","microsoft azure","microsoft"],"L4"),
            EntitySpec("company","aws","Amazon Web Services",
                       ["aws","amazon web services","amazon"],"L4"),
            EntitySpec("company","gcp","Google Cloud",
                       ["gcp","google cloud","google"],"L4"),
            EntitySpec("company","coreweave","CoreWeave",
                       ["coreweave","core weave"],"L4"),

            # L5 — Regulation
            EntitySpec("regulation","us-ear","US Export Administration Regulations",
                       ["EAR","export administration regulations","BIS regulations","FDPR"],"L5"),
            EntitySpec("regulation","entity-list","BIS Entity List",
                       ["entity list","BIS entity list","export blacklist"],"L5"),
            EntitySpec("regulation","chips-act","CHIPS and Science Act",
                       ["chips act","chips and science act","CHIPS"],"L5"),
            EntitySpec("gov","us-bis","US Bureau of Industry and Security",
                       ["BIS","bureau of industry and security","commerce department"],"L5"),
            EntitySpec("gov","eu-ai-office","EU AI Office",
                       ["EU AI Office","european AI office","EU AI Act"],"L5"),
        ]

    def causal_edges(self) -> list[CausalEdgeSpec]:
        return [
            CausalEdgeSpec("hardware","cowos","hardware","nvidia-h200", 0.70,
                "CoWoS interposer required for H200 HBM3e integration. "
                "TSMC controls 100% of CoWoS-L production.",
                lag_min_days=2, lag_max_days=8,
                conditions=["NVIDIA has no approved alternative packaging"],
                invalidation=["Samsung SoIC qualifies for H200-class packaging"]),
            CausalEdgeSpec("hardware","cowos","hardware","nvidia-b200", 0.70,
                "B200/GB200 uses CoWoS at higher density than H200. "
                "Each GB200 NVL72 requires 2× B200 dies via CoWoS.",
                lag_min_days=2, lag_max_days=10,
                conditions=["Samsung SoIC not qualified for B200"],
                invalidation=["Samsung or Intel advanced packaging qualifies"]),
            CausalEdgeSpec("hardware","hbm3e","hardware","nvidia-h200", 0.70,
                "H200 requires 6 HBM3e stacks (141 GB). "
                "SK Hynix ~50-55% share; Micron second source.",
                lag_min_days=1, lag_max_days=6,
                conditions=["No HBM4 transition accelerating HBM3e release"],
                invalidation=["Samsung HBM3e yield reaches NVIDIA threshold"]),
            CausalEdgeSpec("hardware","hbm3e","hardware","nvidia-b200", 1.0,
                "B200/GB200 embeds significantly more HBM3e than H200. "
                "Memory is primary cost driver for GB200 NVL72 systems.",
                lag_min_days=2, lag_max_days=8),
            CausalEdgeSpec("company","tsmc","hardware","cowos", 1.0,
                "TSMC is sole HVM provider of CoWoS. "
                "All capacity expansion gated by TSMC capex (18-24 month lead time).",
                lag_min_days=0, lag_max_days=3),
            CausalEdgeSpec("company","sk-hynix","hardware","hbm3e", 0.70,
                "SK Hynix leads HBM3e production with ~50-55% market share.",
                lag_min_days=0, lag_max_days=5),
            CausalEdgeSpec("hardware","nvidia-h200","company","anthropic", 0.70,
                "Anthropic training and inference depends on H200 clusters. "
                "No proprietary chip alternative (unlike Google/Amazon).",
                lag_min_days=14, lag_max_days=60,
                invalidation=["Anthropic adopts Google TPU or AWS Trainium at scale"]),
            CausalEdgeSpec("hardware","nvidia-h200","company","openai", 0.70,
                "OpenAI relies on Microsoft Azure H200/B200 clusters.",
                lag_min_days=14, lag_max_days=90),
            CausalEdgeSpec("regulation","us-ear","company","smic", 0.70,
                "EAR FDPR blocks SMIC from EUV access and US equipment upgrades. "
                "Limits SMIC to N+2 process (~7nm equivalent).",
                lag_min_days=30, lag_max_days=180,
                conditions=["EAR FDPR enforcement remains consistent"]),
            CausalEdgeSpec("regulation","entity-list","company","smic", 1.0,
                "BIS Entity List (Nov 2020) requires US suppliers to obtain license "
                "before exporting to SMIC. Blocks Applied Materials, Lam, KLA.",
                lag_min_days=0, lag_max_days=30),
            CausalEdgeSpec("regulation","entity-list","company","yangtze-memory", 1.0,
                "YMTC Entity List designation (Oct 2022) restricts advanced NAND "
                "equipment access and US customer relationships.",
                lag_min_days=0, lag_max_days=30),
            CausalEdgeSpec("regulation","chips-act","company","tsmc", 1.0,
                "CHIPS Act provides $6.6B grant for TSMC Arizona. "
                "Incentivizes US production, reduces Taiwan single-point dependency.",
                lag_min_days=365, lag_max_days=730),
            CausalEdgeSpec("regulation","chips-act","company","intel-foundry", 1.0,
                "CHIPS Act provides ~$8.5B for Intel Foundry expansion.",
                lag_min_days=365, lag_max_days=730),
            CausalEdgeSpec("regulation","chips-act","company","samsung-foundry", 1.0,
                "CHIPS Act provides ~$6.4B for Samsung Taylor, Texas fab.",
                lag_min_days=365, lag_max_days=730),
        ]

    def signal_sources(self) -> list[SignalSourceSpec]:
        return [
            SignalSourceSpec("https://www.semianalysis.com/feed","SemiAnalysis",0.92,1,
                ["L2"],["MECHANISM","CAUSE"],
                "Only public source for CoWoS allocation ratios and packaging yield data"),
            SignalSourceSpec("https://asia.nikkei.com/rss/feed/tnews","Nikkei Asia",0.88,1,
                ["L2","L5"],["INVALIDATION"],
                "Covers Samsung/Intel qualification events and alternative supplier approvals"),
            SignalSourceSpec("https://www.digitimes.com/rss/rss.asp","Digitimes",0.82,1,
                ["L2"],["INVALIDATION","CAUSE"],
                "Taiwan supply chain: alternative packaging, OSAT news"),
            SignalSourceSpec("https://semiengineering.com/feed/","Semiconductor Engineering",0.80,1,
                ["L2"],["MECHANISM"],
                "Technical process articles: HBM yield, CoWoS dimensions"),
            SignalSourceSpec("https://interconnects.ai/feed","Interconnects.ai",0.82,2,
                ["L3","L4"],["COUNTERFACTUAL"],
                "AI infrastructure: when labs pivot to TPU/Trainium (bypasses NVIDIA chain)"),
            SignalSourceSpec("https://techcrunch.com/feed/","TechCrunch",0.65,2,
                ["L3","L4"],["INDEPENDENT_EFFECT"]),
            SignalSourceSpec("https://venturebeat.com/feed/","VentureBeat",0.62,2,
                ["L3","L4"],["INDEPENDENT_EFFECT"]),
            SignalSourceSpec("https://feeds.reuters.com/reuters/technologyNews","Reuters Tech",0.75,2,
                ["L2","L5"],["INDEPENDENT_EFFECT"]),
            SignalSourceSpec(
                "https://www.federalregister.gov/api/v1/articles.rss?conditions%5Bagencies%5D%5B%5D=industry-and-security-bureau",
                "BIS Federal Register",0.95,3,["L5"],["INVALIDATION","REGULATORY"],
                "Only source for actual export license approvals/exemptions"),
            SignalSourceSpec("https://www.leiphone.com/feed","Leiphone",0.58,4,
                ["L2","L3"],["INDEPENDENT_EFFECT"]),
            SignalSourceSpec("https://ai.36kr.com/feed","36Kr AI",0.60,4,
                ["L3"],["INDEPENDENT_EFFECT"]),
        ]

    def prediction_templates(self) -> list[PredictionTemplateSpec]:
        return [
            PredictionTemplateSpec("cowos","nvidia-h200","CONSTRAINT_HOLD",21,
                "TSMC CoWoS capacity will remain the binding packaging constraint for H200 through {date}, "
                "with no alternative packaging source qualifying at scale.",
                "H200 quoted lead time ≥ 24 weeks from 3 VARs OR no CoWoS-alternative news in Nikkei Asia/Digitimes",
                "Nikkei Asia, Digitimes"),
            PredictionTemplateSpec("cowos","nvidia-h200","QUALIFICATION",30,
                "Samsung SoIC will NOT achieve NVIDIA qualification for H200-class packaging before {date}.",
                "No Samsung SoIC H200 qualification announcement on NVIDIA newsroom or Digitimes",
                "Digitimes, NVIDIA Newsroom"),
            PredictionTemplateSpec("hbm3e","nvidia-h200","PRICING",21,
                "HBM3e contract prices will increase ≥ 5% quarter-over-quarter as of {date}.",
                "TrendForce or DRAMeXchange quarterly HBM3e pricing report",
                "TrendForce, DRAMeXchange"),
            PredictionTemplateSpec("us-ear","smic","REGULATORY",30,
                "BIS will NOT grant SMIC a license for sub-7nm process equipment before {date}.",
                "Federal Register: no SMIC equipment license published at federalregister.gov",
                "BIS Federal Register"),
            PredictionTemplateSpec("tsmc","cowos","CAPACITY",21,
                "TSMC will not announce new CoWoS-L line capacity additions deliverable before {date}.",
                "No TSMC CoWoS capacity expansion announcement in quarterly call or investor day",
                "TSMC IR quarterly earnings"),
        ]

    def critical_chains(self):
        from renzero_brain.core.namespace import individual_iri
        return [
            (individual_iri("hardware","cowos"),      individual_iri("hardware","nvidia-h200")),
            (individual_iri("hardware","cowos"),      individual_iri("hardware","nvidia-b200")),
            (individual_iri("hardware","hbm3e"),      individual_iri("hardware","nvidia-h200")),
            (individual_iri("regulation","us-ear"),   individual_iri("company","smic")),
            (individual_iri("company","tsmc"),        individual_iri("hardware","cowos")),
        ]
