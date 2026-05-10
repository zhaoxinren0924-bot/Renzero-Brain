"""
Domain seed -- core AI infrastructure entities and relationships.

This file is the first formal encoding of the domain knowledge that
powers Renzero Brain. It seeds the ontology + registry with ~100
entities spanning all six constraint layers (L0-L5).

Structure:
    ENTITY_SPECS   -- what exists (companies, hardware, models, regulations)
    RELATION_SPECS -- what connects them (manufactures, dependsOn, causes, ...)
    seed()         -- call at startup after bootstrap()

Design decisions:
    1. Every entity has a unique `identifier` used to build its IRI.
       Once assigned, identifiers never change -- they are stable keys.
    2. Aliases are how LLM Agents can refer to an entity. Common names,
       abbreviations, and Chinese names are all registered.
    3. Relationships are only seeded when there is high confidence they
       are structurally correct. They represent permanent structural facts
       ("TSMC manufactures CoWoS"), not current-state signals
       ("CoWoS capacity is tight"). Current-state signals come from
       the daily pipeline.
    4. `belongsToLayer` places entities in the constraint layer they
       most directly affect, enabling layer-targeted signal routing.

Coverage:
    L0 Energy Supply    -- power generators, data-center energy consumers
    L1 Grid Constraint  -- grid operators, interconnect bodies
    L2 Compute Capacity -- foundries, DRAM/HBM makers, GPU designers,
                           packaging processes, memory products, AI chips
    L3 Model Efficiency -- AI labs, flagship models
    L4 App Monetization -- cloud AI platforms, major customers
    L5 Macro Regime     -- regulatory bodies, export-control frameworks
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rdflib import URIRef

from renzero_brain.bridge.entity_registry import EntityRegistry
from renzero_brain.core.namespace          import (
    concept_iri, individual_iri, relation_iri,
)

if TYPE_CHECKING:
    from renzero_brain.core.engine import OntologyEngine


# ====================================================================
# Data structures
# ====================================================================

@dataclass
class EntitySpec:
    identifier: str          # stable IRI key, never changes
    concept:    str          # concept_iri local name, e.g. "Company"
    aliases:    list[str]    # all names LLM Agents may use


@dataclass
class RelationSpec:
    subject_id:   str   # EntitySpec.identifier
    predicate:    str   # relation_iri local name
    object_id:    str   # EntitySpec.identifier
    note:         str = ""


# ====================================================================
# L0: Energy Supply
# ====================================================================

L0_ENTITIES: list[EntitySpec] = [
    EntitySpec("nextera-energy", "Company",
               ["NextEra Energy", "NextEra", "NEE", "nextera"]),
    EntitySpec("aes-corp", "Company",
               ["AES Corp", "AES Corporation", "AES", "aes"]),
    EntitySpec("duke-energy", "Company",
               ["Duke Energy", "Duke", "duke energy"]),
    EntitySpec("dominion-energy", "Company",
               ["Dominion Energy", "Dominion", "dominion"]),
    EntitySpec("vistra-energy", "Company",
               ["Vistra Energy", "Vistra", "vistra", "Luminant"]),
    EntitySpec("constellation-energy", "Company",
               ["Constellation Energy", "Constellation", "constellation"]),
    EntitySpec("nuclear-power", "EnergyResource",
               ["nuclear power", "nuclear energy", "nuclear"]),
    EntitySpec("natural-gas-power", "EnergyResource",
               ["natural gas power", "gas generation", "CCGT"]),
    EntitySpec("solar-power", "EnergyResource",
               ["solar power", "solar energy", "PV generation", "solar"]),
    EntitySpec("renewables", "EnergyResource",
               ["renewables", "renewable energy", "clean energy"]),
]

# ====================================================================
# L1: Grid Constraint
# ====================================================================

L1_ENTITIES: list[EntitySpec] = [
    EntitySpec("pjm-interconnection", "Organization",
               ["PJM Interconnection", "PJM", "pjm"]),
    EntitySpec("ercot", "Organization",
               ["ERCOT", "Electric Reliability Council of Texas", "ercot"]),
    EntitySpec("caiso", "Organization",
               ["CAISO", "California ISO", "California grid", "caiso"]),
    EntitySpec("miso", "Organization",
               ["MISO", "Midcontinent ISO", "miso"]),
    EntitySpec("nerc", "Organization",
               ["NERC", "North American Electric Reliability Corporation", "nerc"]),
    EntitySpec("national-grid", "Company",
               ["National Grid", "national grid"]),
    EntitySpec("high-voltage-substation", "Hardware",
               ["high-voltage substation", "substation", "transformer substation"]),
    EntitySpec("hvdc-line", "Hardware",
               ["HVDC", "high-voltage DC line", "HVDC transmission", "hvdc"]),
]

# ====================================================================
# L2: Compute Capacity
# ====================================================================

# -- Foundries (contract chip manufacturing) -------------------------
L2_FOUNDRIES: list[EntitySpec] = [
    EntitySpec("tsmc", "Company",
               ["TSMC", "Taiwan Semiconductor", "tsmc",
                "Taiwan Semiconductor Manufacturing Company",
                "台积电", "台積電"]),
    EntitySpec("samsung-foundry", "Company",
               ["Samsung Foundry", "Samsung LSI", "SEC foundry",
                "samsung foundry", "三星代工"]),
    EntitySpec("intel-foundry", "Company",
               ["Intel Foundry", "IFS", "Intel Foundry Services",
                "intel foundry"]),
    EntitySpec("globalfoundries", "Company",
               ["GlobalFoundries", "GF", "globalfoundries", "格芯"]),
    EntitySpec("smic", "Company",
               ["SMIC", "Semiconductor Manufacturing International",
                "smic", "中芯国际"]),
    EntitySpec("umc", "Company",
               ["UMC", "United Microelectronics", "umc", "联电"]),
    EntitySpec("rapidus", "Company",
               ["Rapidus", "rapidus", "Rapidus Japan"]),
]

# -- Memory / HBM makers ---------------------------------------------
L2_MEMORY: list[EntitySpec] = [
    EntitySpec("sk-hynix", "Company",
               ["SK Hynix", "SK Hynix Semiconductor", "Hynix",
                "sk hynix", "海力士"]),
    EntitySpec("micron", "Company",
               ["Micron", "Micron Technology", "MU", "micron", "美光"]),
    EntitySpec("samsung-memory", "Company",
               ["Samsung Memory", "Samsung DRAM", "Samsung semiconductor",
                "samsung memory", "三星存储"]),
    EntitySpec("yangtze-memory", "Company",
               ["YMTC", "Yangtze Memory", "Yangtze Memory Technologies",
                "ymtc", "长江存储"]),
]

# -- AI Chip designers -----------------------------------------------
L2_CHIP_DESIGNERS: list[EntitySpec] = [
    EntitySpec("nvidia", "Company",
               ["NVIDIA", "Nvidia", "NVDA", "nvidia", "英伟达"]),
    EntitySpec("amd", "Company",
               ["AMD", "Advanced Micro Devices", "amd", "超威半导体"]),
    EntitySpec("intel", "Company",
               ["Intel", "Intel Corp", "INTC", "intel", "英特尔"]),
    EntitySpec("broadcom", "Company",
               ["Broadcom", "Broadcom Inc", "AVGO", "broadcom", "博通"]),
    EntitySpec("marvell", "Company",
               ["Marvell", "Marvell Technology", "MRVL", "marvell", "美满"]),
    EntitySpec("qualcomm", "Company",
               ["Qualcomm", "QCOM", "qualcomm", "高通"]),
    EntitySpec("google-deepmind", "Company",
               ["Google DeepMind", "Google Brain", "DeepMind", "deepmind",
                "谷歌DeepMind"]),
    EntitySpec("aws-chips", "Company",
               ["AWS Custom Silicon", "Annapurna Labs",
                "Amazon Silicon", "aws silicon"]),
    EntitySpec("huawei-hisi", "Company",
               ["Huawei HiSilicon", "HiSilicon", "hisilicon",
                "华为海思", "海思"]),
    EntitySpec("cambricon", "Company",
               ["Cambricon", "cambricon", "寒武纪"]),
]

# -- Packaging processes ---------------------------------------------
L2_PACKAGING: list[EntitySpec] = [
    EntitySpec("cowos", "PackagingProcess",
               ["CoWoS", "Chip on Wafer on Substrate",
                "cowos", "CoWoS-S", "CoWoS-R", "CoWoS-L"]),
    EntitySpec("soic", "PackagingProcess",
               ["SoIC", "System on Integrated Chips",
                "soic", "TSMC SoIC"]),
    EntitySpec("info", "PackagingProcess",
               ["InFO", "Integrated Fan-Out", "InFO-LSI",
                "info packaging", "info"]),
    EntitySpec("2-5d-packaging", "PackagingProcess",
               ["2.5D packaging", "2.5D interposer", "silicon interposer",
                "2.5d", "advanced packaging"]),
    EntitySpec("3d-packaging", "PackagingProcess",
               ["3D packaging", "3D IC", "3D stacking", "3d packaging"]),
]

# -- AI chips / accelerators ----------------------------------------
L2_CHIPS: list[EntitySpec] = [
    EntitySpec("nvidia-h100", "GPU",
               ["H100", "NVIDIA H100", "h100", "SXM5", "PCIe H100"]),
    EntitySpec("nvidia-h200", "GPU",
               ["H200", "NVIDIA H200", "h200", "SXM5 H200"]),
    EntitySpec("nvidia-b200", "GPU",
               ["B200", "NVIDIA B200", "Blackwell B200", "b200"]),
    EntitySpec("nvidia-gb200", "GPU",
               ["GB200", "NVIDIA GB200 NVL72", "GB200 NVL72",
                "Blackwell GB200", "gb200"]),
    EntitySpec("amd-mi300x", "GPU",
               ["MI300X", "AMD MI300X", "mi300x", "Instinct MI300X"]),
    EntitySpec("amd-mi325x", "GPU",
               ["MI325X", "AMD MI325X", "mi325x", "Instinct MI325X"]),
    EntitySpec("google-tpu-v5", "Hardware",
               ["TPU v5", "Google TPU v5", "TPUv5", "tpu v5"]),
    EntitySpec("google-tpu-v5p", "Hardware",
               ["TPU v5p", "Google TPU v5p", "TPUv5p", "tpu v5p"]),
    EntitySpec("aws-trainium2", "Hardware",
               ["Trainium2", "AWS Trainium 2", "trainium2", "Trn2"]),
    EntitySpec("intel-gaudi3", "Hardware",
               ["Gaudi 3", "Intel Gaudi 3", "gaudi3", "Gaudi3"]),
    EntitySpec("huawei-ascend910b", "Hardware",
               ["Ascend 910B", "Huawei Ascend 910B", "910B",
                "ascend910b", "昇腾910B"]),
    EntitySpec("huawei-ascend910c", "Hardware",
               ["Ascend 910C", "Huawei Ascend 910C", "910C",
                "ascend910c", "昇腾910C"]),
]

# -- Memory products -------------------------------------------------
L2_MEMORY_PRODUCTS: list[EntitySpec] = [
    EntitySpec("hbm3e", "HBM",
               ["HBM3e", "HBM 3e", "High Bandwidth Memory 3e", "hbm3e"]),
    EntitySpec("hbm4", "HBM",
               ["HBM4", "High Bandwidth Memory 4", "hbm4"]),
    EntitySpec("hbm3", "HBM",
               ["HBM3", "High Bandwidth Memory 3", "hbm3"]),
    EntitySpec("lpddr5x", "Semiconductor",
               ["LPDDR5X", "lpddr5x", "LPDDR5"]),
]

# ====================================================================
# L3: Model Efficiency
# ====================================================================

L3_ENTITIES: list[EntitySpec] = [
    # AI Labs
    EntitySpec("anthropic", "Company",
               ["Anthropic", "anthropic", "Anthropic PBC"]),
    EntitySpec("openai", "Company",
               ["OpenAI", "openai", "Open AI"]),
    EntitySpec("meta-ai", "Company",
               ["Meta AI", "Meta", "meta ai", "FAIR", "Facebook AI"]),
    EntitySpec("mistral-ai", "Company",
               ["Mistral AI", "Mistral", "mistral", "mistral ai"]),
    EntitySpec("xai", "Company",
               ["xAI", "Elon Musk AI", "xai", "x.ai"]),
    EntitySpec("zhipu-ai", "Company",
               ["Zhipu AI", "Zhipu", "zhipu", "zhipu ai",
                "智谱AI", "智谱", "GLM"]),
    EntitySpec("moonshot-ai", "Company",
               ["Moonshot AI", "Kimi", "moonshot", "moonshot ai",
                "月之暗面", "kimi"]),
    EntitySpec("minimax", "Company",
               ["MiniMax", "Minimax", "minimax", "海螺AI"]),
    EntitySpec("baidu-ai", "Company",
               ["Baidu AI", "Baidu", "ERNIE", "baidu", "百度AI", "文心"]),
    EntitySpec("alibaba-ai", "Company",
               ["Alibaba AI", "Qwen", "Tongyi", "alibaba ai",
                "阿里云", "通义千问", "qwen"]),
    EntitySpec("deepseek", "Company",
               ["DeepSeek", "deepseek", "深度求索"]),
    EntitySpec("01-ai", "Company",
               ["01.AI", "Yi", "01 ai", "零一万物", "yi model"]),
    EntitySpec("cohere", "Company",
               ["Cohere", "cohere"]),
    EntitySpec("inflection-ai", "Company",
               ["Inflection AI", "Inflection", "Pi AI", "inflection"]),
    # Flagship models
    EntitySpec("gpt-4o", "AIModel",
               ["GPT-4o", "GPT4o", "gpt-4o", "GPT-4 Omni"]),
    EntitySpec("gpt-o1", "AIModel",
               ["o1", "OpenAI o1", "GPT-o1", "gpt o1", "o1-preview"]),
    EntitySpec("claude-35-sonnet", "AIModel",
               ["Claude 3.5 Sonnet", "claude 3.5 sonnet",
                "Claude Sonnet 3.5", "claude-3-5-sonnet"]),
    EntitySpec("claude-3-opus", "AIModel",
               ["Claude 3 Opus", "claude 3 opus", "Opus"]),
    EntitySpec("gemini-15-pro", "AIModel",
               ["Gemini 1.5 Pro", "gemini 1.5 pro", "Gemini Pro 1.5"]),
    EntitySpec("llama-3", "AIModel",
               ["Llama 3", "LLaMA 3", "llama3", "llama-3",
                "Meta Llama 3", "Llama-3.1"]),
    EntitySpec("deepseek-v3", "AIModel",
               ["DeepSeek V3", "deepseek v3", "DeepSeek-V3"]),
    EntitySpec("deepseek-r1", "AIModel",
               ["DeepSeek R1", "deepseek r1", "DeepSeek-R1"]),
    EntitySpec("qwen-max", "AIModel",
               ["Qwen Max", "Qwen2.5", "qwen max", "通义千问Max"]),
    EntitySpec("kimi-k1-5", "AIModel",
               ["Kimi k1.5", "kimi k1.5", "Moonshot k1.5"]),
]

# ====================================================================
# L4: Application Monetization
# ====================================================================

L4_ENTITIES: list[EntitySpec] = [
    EntitySpec("microsoft-azure", "Company",
               ["Microsoft Azure", "Azure AI", "Azure", "Microsoft",
                "MSFT", "azure", "微软"]),
    EntitySpec("amazon-aws", "Company",
               ["Amazon AWS", "AWS", "Amazon Web Services",
                "amazon aws", "aws", "亚马逊云"]),
    EntitySpec("google-cloud", "Company",
               ["Google Cloud", "GCP", "Google Cloud Platform",
                "google cloud", "谷歌云"]),
    EntitySpec("oracle-cloud", "Company",
               ["Oracle Cloud", "OCI", "Oracle Cloud Infrastructure",
                "oracle cloud", "oracle"]),
    EntitySpec("coreweave", "Company",
               ["CoreWeave", "coreweave"]),
    EntitySpec("lambda-labs", "Company",
               ["Lambda Labs", "Lambda", "lambda labs"]),
    EntitySpec("scale-ai", "Company",
               ["Scale AI", "Scale", "scale ai", "scale"]),
    EntitySpec("hugging-face", "Company",
               ["Hugging Face", "HuggingFace", "huggingface",
                "hugging face"]),
    EntitySpec("databricks", "Company",
               ["Databricks", "databricks"]),
    EntitySpec("snowflake", "Company",
               ["Snowflake", "SNOW", "snowflake"]),
    EntitySpec("palantir", "Company",
               ["Palantir", "PLTR", "palantir"]),
    EntitySpec("servicenow", "Company",
               ["ServiceNow", "NOW", "servicenow"]),
    EntitySpec("salesforce-ai", "Company",
               ["Salesforce AI", "Salesforce", "CRM", "Einstein AI",
                "salesforce"]),
]

# ====================================================================
# L5: Macro Regime
# ====================================================================

L5_ENTITIES: list[EntitySpec] = [
    # Regulatory bodies
    EntitySpec("us-bis", "GovernmentBody",
               ["BIS", "US BIS", "Bureau of Industry and Security",
                "bis", "Commerce BIS"]),
    EntitySpec("us-commerce", "GovernmentBody",
               ["US Commerce Department", "Commerce Department", "DOC",
                "US Department of Commerce", "us commerce"]),
    EntitySpec("us-treasury", "GovernmentBody",
               ["US Treasury", "OFAC", "Treasury Department",
                "us treasury"]),
    EntitySpec("china-miit", "GovernmentBody",
               ["MIIT", "China MIIT", "Ministry of Industry and IT",
                "miit", "工信部"]),
    EntitySpec("china-mofcom", "GovernmentBody",
               ["MOFCOM", "China MOFCOM", "Ministry of Commerce China",
                "mofcom", "商务部"]),
    EntitySpec("eu-ai-office", "GovernmentBody",
               ["EU AI Office", "European AI Office",
                "eu ai office", "欧盟AI办公室"]),
    EntitySpec("japan-meti", "GovernmentBody",
               ["METI", "Japan METI", "Ministry of Economy Trade Industry Japan",
                "meti", "経済産業省"]),
    EntitySpec("korea-msit", "GovernmentBody",
               ["Korea MSIT", "MSIT", "Ministry of Science ICT Korea",
                "msit", "과기부"]),
    # Regulatory frameworks
    EntitySpec("us-ear", "RegulatoryFramework",
               ["EAR", "Export Administration Regulations",
                "ear", "US export controls"]),
    EntitySpec("chips-act", "RegulatoryFramework",
               ["CHIPS Act", "US CHIPS Act", "CHIPS and Science Act",
                "chips act"]),
    EntitySpec("eu-ai-act", "RegulatoryFramework",
               ["EU AI Act", "European AI Act", "eu ai act"]),
    EntitySpec("ai-diffusion-rule", "RegulatoryFramework",
               ["AI Diffusion Rule", "Diffusion Rule",
                "interim final rule", "ai diffusion rule",
                "advanced computing diffusion rule"]),
    EntitySpec("entity-list", "RegulatoryFramework",
               ["Entity List", "BIS Entity List",
                "entity list", "US entity list"]),
    EntitySpec("chip4-alliance", "Organization",
               ["Chip 4", "Chip4 Alliance", "Fab 4",
                "chip4", "chip 4 alliance", "半导体四方联盟"]),
]

# ====================================================================
# Assemble all specs
# ====================================================================

ALL_ENTITY_SPECS: list[EntitySpec] = (
    L0_ENTITIES
    + L1_ENTITIES
    + L2_FOUNDRIES
    + L2_MEMORY
    + L2_CHIP_DESIGNERS
    + L2_PACKAGING
    + L2_CHIPS
    + L2_MEMORY_PRODUCTS
    + L3_ENTITIES
    + L4_ENTITIES
    + L5_ENTITIES
)

# ====================================================================
# Structural relationships
# (current-state claims like "CoWoS is tight" belong in the pipeline,
#  not here. These are permanent structural facts.)
# ====================================================================

ALL_RELATION_SPECS: list[RelationSpec] = [

    # ── manufactures ─────────────────────────────────────────────
    # Foundries manufacture packaging processes and chips
    RelationSpec("tsmc",           "manufactures", "cowos",
                 "TSMC is the sole HVM provider of CoWoS"),
    RelationSpec("tsmc",           "manufactures", "soic",
                 "TSMC SoIC 3D packaging"),
    RelationSpec("tsmc",           "manufactures", "info",
                 "TSMC InFO fan-out packaging"),
    RelationSpec("tsmc",           "manufactures", "nvidia-h100",
                 "TSMC N4 process for H100"),
    RelationSpec("tsmc",           "manufactures", "nvidia-h200",
                 "TSMC N4 process, H200 is H100 + HBM3e upgrade"),
    RelationSpec("tsmc",           "manufactures", "nvidia-b200",
                 "TSMC N4P process for B200 Blackwell"),
    RelationSpec("tsmc",           "manufactures", "amd-mi300x",
                 "TSMC N5 for MI300X die"),
    RelationSpec("tsmc",           "manufactures", "amd-mi325x",
                 "TSMC N5/N6 for MI325X"),
    RelationSpec("tsmc",           "manufactures", "google-tpu-v5",
                 "TSMC N5 for TPU v5"),
    RelationSpec("tsmc",           "manufactures", "google-tpu-v5p",
                 "TSMC N4 for TPU v5p"),
    RelationSpec("tsmc",           "manufactures", "aws-trainium2",
                 "TSMC N5 for Trainium2"),
    RelationSpec("tsmc",           "manufactures", "intel-gaudi3",
                 "TSMC N5 for Gaudi 3"),
    RelationSpec("samsung-foundry","manufactures", "amd-mi300x",
                 "Samsung also produces some MI300X capacity"),
    RelationSpec("sk-hynix",       "manufactures", "hbm3e",
                 "SK Hynix is primary HBM3e supplier; ships to NVIDIA"),
    RelationSpec("sk-hynix",       "manufactures", "hbm3",
                 "SK Hynix HBM3 supply"),
    RelationSpec("sk-hynix",       "manufactures", "hbm4",
                 "SK Hynix HBM4 roadmap"),
    RelationSpec("micron",         "manufactures", "hbm3e",
                 "Micron HBM3e entered volume production 2024"),
    RelationSpec("samsung-memory", "manufactures", "hbm3e",
                 "Samsung HBM3e; yield issues noted 2024"),
    RelationSpec("samsung-memory", "manufactures", "hbm3",
                 "Samsung HBM3 supply"),
    RelationSpec("huawei-hisi",    "manufactures", "huawei-ascend910b",
                 "HiSilicon designs Ascend; SMIC manufactures"),
    RelationSpec("huawei-hisi",    "manufactures", "huawei-ascend910c",
                 "HiSilicon Ascend 910C; SMIC N+2 process"),
    RelationSpec("smic",           "manufactures", "huawei-ascend910b",
                 "SMIC N+2 (roughly 7nm) foundry for Ascend 910B"),
    RelationSpec("smic",           "manufactures", "huawei-ascend910c",
                 "SMIC manufactures Ascend 910C"),

    # ── dependsOn (hardware component dependencies) ───────────────
    RelationSpec("nvidia-h100",    "dependsOn", "hbm3",
                 "H100 requires HBM3 stacks"),
    RelationSpec("nvidia-h200",    "dependsOn", "hbm3e",
                 "H200 = H100 die + HBM3e upgrade; supply gated by HBM3e"),
    RelationSpec("nvidia-h200",    "dependsOn", "cowos",
                 "H200 uses CoWoS-L interposer for HBM integration"),
    RelationSpec("nvidia-b200",    "dependsOn", "hbm3e",
                 "B200 Blackwell requires HBM3e at launch"),
    RelationSpec("nvidia-b200",    "dependsOn", "cowos",
                 "B200 uses CoWoS for 2.5D integration"),
    RelationSpec("nvidia-gb200",   "dependsOn", "nvidia-b200",
                 "GB200 NVL72 pairs two B200 dies"),
    RelationSpec("nvidia-gb200",   "dependsOn", "cowos",
                 "GB200 NVL72 uses TSMC CoWoS at scale"),
    RelationSpec("amd-mi300x",     "dependsOn", "hbm3",
                 "MI300X uses HBM3 (192 GB per card)"),
    RelationSpec("amd-mi325x",     "dependsOn", "hbm3e",
                 "MI325X upgrades to HBM3e"),
    RelationSpec("google-tpu-v5p", "dependsOn", "hbm3",
                 "TPU v5p uses HBM memory"),
    RelationSpec("cowos",          "dependsOn", "tsmc",
                 "CoWoS production capacity is entirely TSMC-controlled"),
    RelationSpec("hbm3e",          "dependsOn", "sk-hynix",
                 "SK Hynix holds ~50-55% of HBM3e supply"),
    RelationSpec("hbm3e",          "dependsOn", "micron",
                 "Micron second-source HBM3e supplier"),

    # ── ownedBy (corporate structure) ────────────────────────────
    RelationSpec("google-deepmind",  "ownedBy", "google-cloud",
                 "DeepMind is part of Alphabet / Google"),
    RelationSpec("aws-chips",        "ownedBy", "amazon-aws",
                 "Annapurna Labs is Amazon subsidiary"),
    RelationSpec("huawei-hisi",      "ownedBy", "huawei-ascend910b",
                 note="HiSilicon is Huawei's chip design arm"),
    RelationSpec("google-tpu-v5",    "ownedBy", "google-cloud",
                 "TPU used in Google Cloud TPU pods"),
    RelationSpec("aws-trainium2",    "ownedBy", "amazon-aws",
                 "Trainium2 is AWS proprietary"),
    RelationSpec("intel-gaudi3",     "ownedBy", "intel",
                 "Gaudi3 is Intel's AI accelerator"),

    # ── AI model <-> lab relationships (derivedFrom used
    #    structurally; actual training is not a derivation but
    #    "madeBy" semantics are captured via ownedBy of lab) ───────
    RelationSpec("claude-35-sonnet", "ownedBy", "anthropic",
                 "Claude 3.5 Sonnet made by Anthropic"),
    RelationSpec("claude-3-opus",    "ownedBy", "anthropic",
                 "Claude 3 Opus made by Anthropic"),
    RelationSpec("gpt-4o",           "ownedBy", "openai",
                 "GPT-4o made by OpenAI"),
    RelationSpec("gpt-o1",           "ownedBy", "openai",
                 "o1 made by OpenAI"),
    RelationSpec("gemini-15-pro",    "ownedBy", "google-deepmind",
                 "Gemini 1.5 Pro made by Google DeepMind"),
    RelationSpec("llama-3",          "ownedBy", "meta-ai",
                 "Llama 3 made by Meta AI"),
    RelationSpec("deepseek-v3",      "ownedBy", "deepseek",
                 "DeepSeek V3 made by DeepSeek"),
    RelationSpec("deepseek-r1",      "ownedBy", "deepseek",
                 "DeepSeek R1 made by DeepSeek"),
    RelationSpec("qwen-max",         "ownedBy", "alibaba-ai",
                 "Qwen Max made by Alibaba"),
    RelationSpec("kimi-k1-5",        "ownedBy", "moonshot-ai",
                 "Kimi k1.5 made by Moonshot AI"),

    # ── regulates ────────────────────────────────────────────────
    RelationSpec("us-bis",      "regulates", "nvidia-h100",
                 "BIS export license required for H100 to certain countries"),
    RelationSpec("us-bis",      "regulates", "nvidia-h200",
                 "H200 under BIS export controls"),
    RelationSpec("us-bis",      "regulates", "nvidia-b200",
                 "B200 under BIS advanced computing rule"),
    RelationSpec("us-bis",      "regulates", "amd-mi300x",
                 "MI300X under BIS advanced computing rule"),
    RelationSpec("us-bis",      "regulates", "tsmc",
                 "BIS FDPR applies; TSMC cannot supply SMIC above certain nodes"),
    RelationSpec("us-bis",      "regulates", "smic",
                 "SMIC on entity list; restricted from advanced EUV tools"),
    RelationSpec("us-bis",      "regulates", "yangtze-memory",
                 "YMTC on entity list since 2022"),
    RelationSpec("china-miit",  "regulates", "huawei-hisi",
                 "MIIT oversees domestic chip programs"),
    RelationSpec("china-miit",  "regulates", "smic",
                 "MIIT supports SMIC as strategic national foundry"),
    RelationSpec("eu-ai-office","regulates", "openai",
                 "EU AI Act applies to GPT-4 class models"),
    RelationSpec("eu-ai-office","regulates", "anthropic",
                 "EU AI Act applies to Claude class models"),

    # ── causes (structural demand/supply causation) ───────────────
    RelationSpec("cowos",    "causes", "nvidia-h200",
                 "CoWoS capacity directly limits H200 production volume"),
    RelationSpec("cowos",    "causes", "nvidia-b200",
                 "CoWoS capacity directly limits B200 production volume"),
    RelationSpec("hbm3e",   "causes", "nvidia-h200",
                 "HBM3e supply is co-bottleneck with CoWoS for H200"),
    RelationSpec("hbm3e",   "causes", "nvidia-b200",
                 "HBM3e supply gates B200 production"),
    RelationSpec("us-ear",  "causes", "smic",
                 "EAR controls Dutch ASML EUV access; limits SMIC node roadmap"),
    RelationSpec("us-ear",  "causes", "huawei-hisi",
                 "EAR FDPR prevents TSMC/Samsung from serving HiSilicon"),
    RelationSpec("entity-list", "causes", "smic",
                 "Entity list blocks SMIC from advanced US equipment"),
    RelationSpec("entity-list", "causes", "yangtze-memory",
                 "Entity list limits YMTC equipment and customer access"),
    RelationSpec("chips-act", "causes", "tsmc",
                 "CHIPS Act funded TSMC Arizona fabs; changes US production capacity"),
    RelationSpec("chips-act", "causes", "intel-foundry",
                 "CHIPS Act primary beneficiary for Intel US expansion"),
    RelationSpec("chips-act", "causes", "samsung-foundry",
                 "CHIPS Act Samsung Texas fab funding"),

    # ── belongsToLayer ───────────────────────────────────────────
    # L0
    RelationSpec("nextera-energy",     "belongsToLayer", "l0-archetype",
                 note="L0 Energy Supply layer"),
    RelationSpec("aes-corp",           "belongsToLayer", "l0-archetype", note=""),
    RelationSpec("duke-energy",        "belongsToLayer", "l0-archetype", note=""),
    RelationSpec("nuclear-power",      "belongsToLayer", "l0-archetype", note=""),
    RelationSpec("natural-gas-power",  "belongsToLayer", "l0-archetype", note=""),
    RelationSpec("solar-power",        "belongsToLayer", "l0-archetype", note=""),
    # L1
    RelationSpec("pjm-interconnection","belongsToLayer", "l1-archetype", note=""),
    RelationSpec("ercot",              "belongsToLayer", "l1-archetype", note=""),
    RelationSpec("caiso",              "belongsToLayer", "l1-archetype", note=""),
    RelationSpec("high-voltage-substation","belongsToLayer","l1-archetype",note=""),
    # L2
    RelationSpec("tsmc",               "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("samsung-foundry",    "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("sk-hynix",           "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("micron",             "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("nvidia",             "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("amd",                "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("cowos",              "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("hbm3e",              "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("hbm4",               "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("nvidia-h100",        "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("nvidia-h200",        "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("nvidia-b200",        "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("nvidia-gb200",       "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("amd-mi300x",         "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("huawei-ascend910b",  "belongsToLayer", "l2-archetype", note=""),
    RelationSpec("huawei-ascend910c",  "belongsToLayer", "l2-archetype", note=""),
    # L3
    RelationSpec("anthropic",          "belongsToLayer", "l3-archetype", note=""),
    RelationSpec("openai",             "belongsToLayer", "l3-archetype", note=""),
    RelationSpec("meta-ai",            "belongsToLayer", "l3-archetype", note=""),
    RelationSpec("google-deepmind",    "belongsToLayer", "l3-archetype", note=""),
    RelationSpec("deepseek",           "belongsToLayer", "l3-archetype", note=""),
    RelationSpec("claude-35-sonnet",   "belongsToLayer", "l3-archetype", note=""),
    RelationSpec("gpt-4o",             "belongsToLayer", "l3-archetype", note=""),
    RelationSpec("deepseek-r1",        "belongsToLayer", "l3-archetype", note=""),
    # L4
    RelationSpec("microsoft-azure",    "belongsToLayer", "l4-archetype", note=""),
    RelationSpec("amazon-aws",         "belongsToLayer", "l4-archetype", note=""),
    RelationSpec("google-cloud",       "belongsToLayer", "l4-archetype", note=""),
    RelationSpec("coreweave",          "belongsToLayer", "l4-archetype", note=""),
    RelationSpec("scale-ai",           "belongsToLayer", "l4-archetype", note=""),
    # L5
    RelationSpec("us-bis",             "belongsToLayer", "l5-archetype", note=""),
    RelationSpec("china-miit",         "belongsToLayer", "l5-archetype", note=""),
    RelationSpec("eu-ai-office",       "belongsToLayer", "l5-archetype", note=""),
    RelationSpec("us-ear",             "belongsToLayer", "l5-archetype", note=""),
    RelationSpec("chips-act",          "belongsToLayer", "l5-archetype", note=""),
    RelationSpec("ai-diffusion-rule",  "belongsToLayer", "l5-archetype", note=""),
    RelationSpec("entity-list",        "belongsToLayer", "l5-archetype", note=""),
]

# Map layer archetype IDs to the individual IRIs created by bootstrap()
_LAYER_ARCHETYPE_ID_MAP = {
    "l0-archetype": "l0",
    "l1-archetype": "l1",
    "l2-archetype": "l2",
    "l3-archetype": "l3",
    "l4-archetype": "l4",
    "l5-archetype": "l5",
}


# ====================================================================
# Seed function
# ====================================================================

def seed(engine: "OntologyEngine", registry: EntityRegistry) -> dict:
    """
    Create all domain entities in the ontology and register all
    aliases in the entity registry.

    Call once after bootstrap():
        engine = bootstrap()
        result = seed(engine, registry)
        print(result)  # {"entities_created": 103, "relations_asserted": 67, ...}

    Returns a summary dict for logging / health checks.
    """
    from renzero_brain.bridge.asserter import Asserter
    from renzero_brain.core.graph_store import Provenance

    a        = Asserter(engine)
    prov     = Provenance(asserted_by="domain_seed", confidence=1.0)
    iri_map: dict[str, URIRef] = {}

    # 1. Add all layer archetypes created by bootstrap() to the IRI map
    for arch_id_key, arch_id in _LAYER_ARCHETYPE_ID_MAP.items():
        arch_iri = individual_iri("layer-archetype", arch_id)
        iri_map[arch_id_key] = arch_iri

    # 2. Create entity individuals + register aliases
    entities_created   = 0
    alias_errors       = 0
    for spec in ALL_ENTITY_SPECS:
        ent_iri = individual_iri(_kind_for_concept(spec.concept), spec.identifier)
        iri_map[spec.identifier] = ent_iri

        try:
            a.entity(
                kind=_kind_for_concept(spec.concept),
                concept=concept_iri(spec.concept),
                identifier=spec.identifier,
                asserted_by="domain_seed",
            )
            entities_created += 1
        except Exception:
            # Individual already exists (e.g., tsmc seeded by an earlier call)
            pass

        for alias in spec.aliases:
            try:
                registry.register(ent_iri, alias)
            except ValueError:
                # Alias collision with a different IRI -- skip + warn
                alias_errors += 1

    # 3. Assert structural relations
    relations_asserted = 0
    relations_skipped  = 0
    for rspec in ALL_RELATION_SPECS:
        subject_iri = iri_map.get(rspec.subject_id)
        object_iri  = iri_map.get(rspec.object_id)
        if subject_iri is None or object_iri is None:
            relations_skipped += 1
            continue
        try:
            engine.assert_relation(
                subject_iri,
                relation_iri(rspec.predicate),
                object_iri,
                provenance=prov,
            )
            relations_asserted += 1
        except Exception:
            relations_skipped += 1

    return {
        "entities_created":   entities_created,
        "entities_in_spec":   len(ALL_ENTITY_SPECS),
        "relations_asserted": relations_asserted,
        "relations_in_spec":  len(ALL_RELATION_SPECS),
        "relations_skipped":  relations_skipped,
        "alias_errors":       alias_errors,
    }


def _kind_for_concept(concept_name: str) -> str:
    """Map concept name to the IRI 'kind' segment used in individual_iri()."""
    _MAP = {
        "Company":             "company",
        "Organization":        "org",
        "ResearchInstitution": "org",
        "GovernmentBody":      "gov",
        "Hardware":            "hardware",
        "GPU":                 "hardware",
        "HBM":                 "hardware",
        "Semiconductor":       "hardware",
        "PackagingProcess":    "hardware",
        "AIModel":             "model",
        "InferencePlatform":   "platform",
        "EnergyResource":      "resource",
        "RegulatoryFramework": "regulation",
    }
    return _MAP.get(concept_name, "entity")
