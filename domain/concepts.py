"""
Domain concepts for Renzero Brain -- AI infrastructure ontology.

Each concept is registered with:
    - IRI (constructed via concept_iri helper)
    - bilingual labels (English + Chinese)
    - parent concept (for is-a hierarchy)
    - description

Hierarchy at a glance:
    Entity
        Organization
            Company / ResearchInstitution / GovernmentBody
        Technology
            Hardware
                Semiconductor (GPU, HBM)
                PackagingProcess
            Software (AIModel, InferencePlatform)
        Resource (EnergyResource -> Electricity)
        RegulatoryFramework

    Signal
        MarketSignal / PolicySignal / TechnicalSignal

    ConstraintLayer
        L0EnergySupply ... L5MacroRegime

    TrendState
        AcceleratingTrend / StableTrend / DeceleratingTrend / ReversingTrend

    Intelligence
        Judgment / Warning / Thesis / Action
"""

from __future__ import annotations

from typing import NamedTuple

from rdflib import URIRef

from renzero_brain.core.namespace import concept_iri


class ConceptDef(NamedTuple):
    iri:    URIRef
    label_en:    str
    label_zh:    str
    parent:      URIRef | None
    comment:     str


# Order matters -- parents must be registered before children.
DOMAIN_CONCEPTS: tuple[ConceptDef, ...] = (
    # -- root ------------------------------------------------------
    ConceptDef(concept_iri("Entity"),               "Entity",            "实体",
               None,
               "Anything that can be the subject or object of a relation"),

    # -- Organizations ---------------------------------------------
    ConceptDef(concept_iri("Organization"),         "Organization",      "组织",
               concept_iri("Entity"), ""),
    ConceptDef(concept_iri("Company"),              "Company",           "公司",
               concept_iri("Organization"), ""),
    ConceptDef(concept_iri("ResearchInstitution"),  "Research Institution", "研究机构",
               concept_iri("Organization"), ""),
    ConceptDef(concept_iri("GovernmentBody"),       "Government Body",   "政府机构",
               concept_iri("Organization"), ""),

    # -- Technologies ----------------------------------------------
    ConceptDef(concept_iri("Technology"),           "Technology",        "技术",
               concept_iri("Entity"), ""),
    ConceptDef(concept_iri("Hardware"),             "Hardware",          "硬件",
               concept_iri("Technology"), ""),
    ConceptDef(concept_iri("Semiconductor"),        "Semiconductor",     "半导体",
               concept_iri("Hardware"), ""),
    ConceptDef(concept_iri("GPU"),                  "GPU",               "图形处理器",
               concept_iri("Semiconductor"), ""),
    ConceptDef(concept_iri("HBM"),                  "HBM",               "高带宽内存",
               concept_iri("Semiconductor"), ""),
    ConceptDef(concept_iri("PackagingProcess"),     "Packaging Process", "封装工艺",
               concept_iri("Hardware"), "e.g., CoWoS, InFO-LSI"),
    ConceptDef(concept_iri("Software"),             "Software",          "软件",
               concept_iri("Technology"), ""),
    ConceptDef(concept_iri("AIModel"),              "AI Model",          "AI 模型",
               concept_iri("Software"), ""),
    ConceptDef(concept_iri("InferencePlatform"),    "Inference Platform","推理平台",
               concept_iri("Software"), ""),

    # -- Resources -------------------------------------------------
    ConceptDef(concept_iri("Resource"),             "Resource",          "资源",
               concept_iri("Entity"), ""),
    ConceptDef(concept_iri("EnergyResource"),       "Energy Resource",   "能源资源",
               concept_iri("Resource"), ""),
    ConceptDef(concept_iri("Electricity"),          "Electricity",       "电力",
               concept_iri("EnergyResource"), ""),

    # -- Regulatory ------------------------------------------------
    ConceptDef(concept_iri("RegulatoryFramework"),  "Regulatory Framework", "监管框架",
               concept_iri("Entity"), ""),

    # -- Signals ---------------------------------------------------
    ConceptDef(concept_iri("Signal"),               "Signal",            "信号",
               None,
               "A timestamped information unit consumable by layer analyses"),
    ConceptDef(concept_iri("MarketSignal"),         "Market Signal",     "市场信号",
               concept_iri("Signal"), ""),
    ConceptDef(concept_iri("PolicySignal"),         "Policy Signal",     "政策信号",
               concept_iri("Signal"), ""),
    ConceptDef(concept_iri("TechnicalSignal"),      "Technical Signal",  "技术信号",
               concept_iri("Signal"), ""),

    # -- Constraint Layers (L0-L5) ---------------------------------
    ConceptDef(concept_iri("ConstraintLayer"),      "Constraint Layer",  "约束层",
               None, ""),
    ConceptDef(concept_iri("L0EnergySupply"),       "L0 Energy Supply",  "L0 能源供给层",
               concept_iri("ConstraintLayer"), ""),
    ConceptDef(concept_iri("L1GridConstraint"),     "L1 Grid Constraint","L1 电网约束层",
               concept_iri("ConstraintLayer"), ""),
    ConceptDef(concept_iri("L2ComputeCapacity"),    "L2 Compute Capacity","L2 算力产能层",
               concept_iri("ConstraintLayer"), ""),
    ConceptDef(concept_iri("L3ModelEfficiency"),    "L3 Model Efficiency","L3 模型效率层",
               concept_iri("ConstraintLayer"), ""),
    ConceptDef(concept_iri("L4AppMonetization"),    "L4 App Monetization","L4 应用变现层",
               concept_iri("ConstraintLayer"), ""),
    ConceptDef(concept_iri("L5MacroRegime"),        "L5 Macro Regime",   "L5 宏观制度层",
               concept_iri("ConstraintLayer"), ""),

    # -- Trend states ----------------------------------------------
    ConceptDef(concept_iri("TrendState"),           "Trend State",       "趋势状态",
               None, ""),
    ConceptDef(concept_iri("AcceleratingTrend"),    "Accelerating Trend","加速趋势",
               concept_iri("TrendState"), ""),
    ConceptDef(concept_iri("StableTrend"),          "Stable Trend",      "稳定趋势",
               concept_iri("TrendState"), ""),
    ConceptDef(concept_iri("DeceleratingTrend"),    "Decelerating Trend","减速趋势",
               concept_iri("TrendState"), ""),
    ConceptDef(concept_iri("ReversingTrend"),       "Reversing Trend",   "反转趋势",
               concept_iri("TrendState"), ""),

    # -- Intelligence outputs --------------------------------------
    ConceptDef(concept_iri("Intelligence"),         "Intelligence",      "情报",
               None, ""),
    ConceptDef(concept_iri("Judgment"),             "Judgment",          "判断",
               concept_iri("Intelligence"), "Today's view (with confidence interval)"),
    ConceptDef(concept_iri("Warning"),              "Warning",           "预警",
               concept_iri("Intelligence"), "What is changing"),
    ConceptDef(concept_iri("Thesis"),               "Thesis",            "论点",
               concept_iri("Intelligence"), "What change implies (opportunity/risk)"),
    ConceptDef(concept_iri("Action"),               "Action",            "行动建议",
               concept_iri("Intelligence"), "What to do now"),

    # -- Verification ----------------------------------------------
    ConceptDef(concept_iri("Prediction"),           "Prediction",        "预测",
               None, ""),
    ConceptDef(concept_iri("VerificationOutcome"),  "Verification Outcome","验证结果",
               None, ""),

    # -- Evolution -------------------------------------------------
    ConceptDef(concept_iri("EvolutionProposal"),    "Evolution Proposal","演化提案",
               None, ""),
)
