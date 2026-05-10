"""
Pharmaceutical Supply Chain Domain.

Proof of concept: the same engine, zero code changes,
applied to a completely different causal world.

Causal structure:
  Raw Material → API Manufacturing → Drug Production
  → Regulatory Approval → Hospital Formulary → Pricing

Key causal chains to track:
  - API shortage → generic drug supply disruption
  - FDA inspection failure → manufacturing shutdown → supply gap
  - China API export restriction → US drug shortage
  - Patent cliff → generic entry → price collapse
"""

from __future__ import annotations
from renzero_brain.domain.base import (
    DomainConfig, LayerSpec, EntitySpec, CausalEdgeSpec,
    SignalSourceSpec, PredictionTemplateSpec,
)


class PharmaSupplyChainDomain(DomainConfig):

    @property
    def domain_id(self) -> str:
        return "pharma_supply_chain"

    @property
    def domain_name(self) -> str:
        return "Pharmaceutical Supply Chain Intelligence"

    @property
    def domain_description(self) -> str:
        return (
            "Tracks causal constraints from raw material sourcing through API manufacturing, "
            "finished drug production, regulatory compliance, and hospital formulary decisions "
            "to drug pricing and availability. Focus: early detection of supply disruptions "
            "and non-consensus signals about drug shortage risk."
        )

    def layers(self) -> list[LayerSpec]:
        return [
            LayerSpec("L0","Raw Materials","Chemical precursors and minerals for drug synthesis","1B3A6B",
                      ["precursor","raw material","chemical","mineral","fermentation","feedstock"]),
            LayerSpec("L1","API Manufacturing","Active Pharmaceutical Ingredient production","0E6B8C",
                      ["API","active pharmaceutical ingredient","bulk drug","synthesis","fermentation plant"]),
            LayerSpec("L2","Finished Drug","Drug formulation, fill-finish, packaging","1A7A4A",
                      ["formulation","fill finish","packaging","generic","branded","tablet","capsule"]),
            LayerSpec("L3","Regulatory","FDA, EMA approval, inspection, manufacturing compliance","5B2D8E",
                      ["FDA","EMA","cGMP","warning letter","import alert","inspection","ANDA","NDA"]),
            LayerSpec("L4","Distribution","Wholesalers, pharmacy chains, hospital systems","D97A00",
                      ["wholesaler","McKesson","Cardinal","AmerisourceBergen","pharmacy","hospital","GPO"]),
            LayerSpec("L5","Pricing & Policy","Drug pricing, insurance formulary, government policy","B22020",
                      ["drug pricing","formulary","PBM","Medicare","Medicaid","rebate","IRA","price negotiation"]),
        ]

    def entities(self) -> list[EntitySpec]:
        return [
            # L0 — Raw materials
            EntitySpec("material","china-api-precursor","Chinese API Precursors",
                       ["china precursor","chinese api","中国原料药前体"],"L0",
                       "China supplies ~80% of global API precursors for generic drugs."),
            EntitySpec("material","fermentation-capacity","Global Fermentation Capacity",
                       ["fermentation","bioreactor","fermentation plant"],"L0"),

            # L1 — API manufacturers
            EntitySpec("company","sun-pharma-api","Sun Pharma API",
                       ["sun pharma","sun pharmaceutical api"],"L1"),
            EntitySpec("company","divi-labs","Divi's Laboratories",
                       ["divis","divi laboratories","divis labs"],"L1",
                       "India's largest API exporter. Supplies generic drug makers globally."),
            EntitySpec("company","teva-api","Teva API",
                       ["teva api","teva pharmaceutical api"],"L1"),
            EntitySpec("company","aurobindo","Aurobindo Pharma",
                       ["aurobindo","aurobindo pharma"],"L1"),
            EntitySpec("country","india-api","Indian API Industry",
                       ["india api","indian api","indian pharmaceutical","india generic"],"L1",
                       "India produces ~30% of global generics by volume."),
            EntitySpec("country","china-api","Chinese API Industry",
                       ["china api industry","chinese pharmaceutical sector","中国制药"],"L1",
                       "China produces ~20% of global APIs, ~80% of precursors."),

            # L2 — Drugs (generics + branded)
            EntitySpec("drug","amoxicillin","Amoxicillin",
                       ["amoxicillin","amoxil"],"L2","Top antibiotic. Sole-source API risk."),
            EntitySpec("drug","ciprofloxacin","Ciprofloxacin",
                       ["ciprofloxacin","cipro"],"L2"),
            EntitySpec("drug","metformin","Metformin",
                       ["metformin","glucophage"],"L2"),
            EntitySpec("drug","glp1","GLP-1 Agonists",
                       ["GLP-1","semaglutide","tirzepatide","ozempic","wegovy","mounjaro"],"L2",
                       "High demand shortage drug. Manufacturing capacity constraint."),
            EntitySpec("company","novo-nordisk","Novo Nordisk",
                       ["novo nordisk","novo","novonordisk"],"L2"),
            EntitySpec("company","eli-lilly","Eli Lilly",
                       ["eli lilly","lilly"],"L2"),

            # L3 — Regulatory
            EntitySpec("regulator","fda","US FDA",
                       ["FDA","food and drug administration","CDER"],"L3"),
            EntitySpec("regulator","ema","European EMA",
                       ["EMA","european medicines agency"],"L3"),
            EntitySpec("regulation","cgmp","FDA cGMP Standards",
                       ["cGMP","good manufacturing practice","GMP"],"L3"),
            EntitySpec("regulation","import-alert","FDA Import Alert",
                       ["import alert","FDA import alert","automatic detention"],"L3"),

            # L4 — Distribution
            EntitySpec("company","mckesson","McKesson",
                       ["mckesson"],"L4","Largest US drug wholesaler."),
            EntitySpec("company","cardinal-health","Cardinal Health",
                       ["cardinal health","cardinal"],"L4"),

            # L5 — Policy
            EntitySpec("policy","ira-negotiation","IRA Drug Price Negotiation",
                       ["IRA","inflation reduction act","drug price negotiation","CMS negotiation"],"L5"),
            EntitySpec("policy","medicare-part-d","Medicare Part D",
                       ["Medicare Part D","part d","medicare drug"],"L5"),
        ]

    def causal_edges(self) -> list[CausalEdgeSpec]:
        return [
            # Raw material → API
            CausalEdgeSpec("country","china-api","company","divi-labs", 0.70,
                "Chinese precursor exports supply ~60-70% of Divi's raw material inputs. "
                "Export restrictions directly constrain Indian API output.",
                lag_min_days=30, lag_max_days=90,
                conditions=["No Indian domestic precursor substitution at scale"],
                invalidation=["India establishes domestic precursor manufacturing"]),
            CausalEdgeSpec("country","china-api","country","india-api", 0.70,
                "India's generic drug industry depends on Chinese precursors for ~80% of inputs. "
                "China API restriction → Indian API shortage within 3-6 months.",
                lag_min_days=60, lag_max_days=180),

            # API → Drug
            CausalEdgeSpec("country","india-api","drug","amoxicillin", 0.70,
                "India produces ~70% of global amoxicillin API. "
                "Indian API disruption (flooding, cGMP failure) creates shortage in 2-4 months.",
                lag_min_days=30, lag_max_days=120,
                invalidation=["European or US domestic API capacity expands"]),
            CausalEdgeSpec("country","india-api","drug","ciprofloxacin", 0.70,
                "Ciprofloxacin is predominantly India-sourced. Concentrated supplier base.",
                lag_min_days=30, lag_max_days=120),
            CausalEdgeSpec("company","novo-nordisk","drug","glp1", 1.0,
                "Novo Nordisk is the primary manufacturer of semaglutide (Ozempic/Wegovy). "
                "Manufacturing capacity is the binding constraint for GLP-1 supply.",
                lag_min_days=0, lag_max_days=14),
            CausalEdgeSpec("company","eli-lilly","drug","glp1", 0.70,
                "Eli Lilly tirzepatide (Mounjaro/Zepbound) provides second-source GLP-1. "
                "Lilly capacity expansion relieves some shortage pressure.",
                lag_min_days=30, lag_max_days=90),

            # Regulatory → Drug availability
            CausalEdgeSpec("regulation","import-alert","country","india-api", 0.70,
                "FDA import alerts on Indian facilities block US drug imports from that site. "
                "Multiple simultaneous alerts create systemic shortage risk.",
                lag_min_days=0, lag_max_days=30,
                conditions=["No alternate FDA-approved site available"]),
            CausalEdgeSpec("regulator","fda","regulation","import-alert", 0.70,
                "FDA inspection failures trigger import alerts within 30-90 days. "
                "India has historically received 40-50% of FDA Warning Letters.",
                lag_min_days=30, lag_max_days=90),

            # Drug → Pricing/Policy
            CausalEdgeSpec("drug","glp1","policy","ira-negotiation", 0.70,
                "GLP-1 high expenditure and shortage make them prime IRA negotiation targets. "
                "Medicare price negotiation could reduce list price 40-60%.",
                lag_min_days=180, lag_max_days=730),
            CausalEdgeSpec("drug","glp1","company","novo-nordisk", 0.70,
                "Novo Nordisk revenue is 60%+ dependent on GLP-1 drugs (Ozempic/Wegovy). "
                "GLP-1 supply constraints directly affect Novo financials.",
                lag_min_days=30, lag_max_days=90),
        ]

    def signal_sources(self) -> list[SignalSourceSpec]:
        return [
            SignalSourceSpec("https://www.fda.gov/feeds/fdamainfeeds.rss","FDA RSS",0.95,1,
                ["L2","L3"],["MECHANISM","INVALIDATION","REGULATORY"],
                "Official FDA warning letters, import alerts, shortage notices"),
            SignalSourceSpec("https://www.raps.org/raps/news?feed=rss","RAPS",0.82,1,
                ["L3"],["MECHANISM"],
                "Regulatory affairs news: inspection outcomes, GMP issues"),
            SignalSourceSpec("https://www.fiercepharma.com/rss/xml","Fierce Pharma",0.72,2,
                ["L2","L4"],["INDEPENDENT_EFFECT"]),
            SignalSourceSpec("https://www.statnews.com/feed/","STAT News",0.80,2,
                ["L2","L3","L5"],["MECHANISM","INDEPENDENT_EFFECT"]),
            SignalSourceSpec("https://feeds.reuters.com/reuters/healthNews","Reuters Health",0.75,2,
                ["L2","L5"],["INDEPENDENT_EFFECT"]),
            SignalSourceSpec("https://www.drugshortagedirectory.com/api/rss","FDA Drug Shortage DB",0.95,1,
                ["L2"],["CAUSE","INDEPENDENT_EFFECT"],
                "Official FDA drug shortage database - primary effect signal"),
            SignalSourceSpec("https://www.bloomberg.com/feeds/podcasts/health.xml","Bloomberg Health",0.72,3,
                ["L5"],["INDEPENDENT_EFFECT"]),
        ]

    def prediction_templates(self) -> list[PredictionTemplateSpec]:
        return [
            PredictionTemplateSpec("china-api","india-api","CONSTRAINT_HOLD",30,
                "Chinese API precursor exports to India will not face new restrictions before {date}, "
                "maintaining current Indian API output levels.",
                "No Chinese export restriction announcement for pharmaceutical precursors in official channels",
                "China MOFCOM, FDA drug shortage database"),
            PredictionTemplateSpec("india-api","amoxicillin","CONSTRAINT_HOLD",21,
                "Amoxicillin will NOT appear on the FDA shortage list before {date}.",
                "FDA Drug Shortage Database: amoxicillin not listed",
                "FDA Drug Shortage Database"),
            PredictionTemplateSpec("novo-nordisk","glp1","CAPACITY",21,
                "Novo Nordisk will not announce additional semaglutide manufacturing capacity "
                "sufficient to eliminate the GLP-1 shortage before {date}.",
                "Novo Nordisk IR: no capacity announcement eliminating shortage",
                "Novo Nordisk IR, FDA shortage database"),
            PredictionTemplateSpec("regulator","fda","REGULATORY",30,
                "FDA will not issue a new import alert on a major Indian API facility before {date}.",
                "FDA import alert database: no new Indian pharma facility alert",
                "FDA import alert database"),
        ]

    def critical_chains(self):
        from renzero_brain.core.namespace import individual_iri
        return [
            (individual_iri("country","china-api"),   individual_iri("country","india-api")),
            (individual_iri("country","india-api"),   individual_iri("drug","amoxicillin")),
            (individual_iri("company","novo-nordisk"),individual_iri("drug","glp1")),
            (individual_iri("regulator","fda"),       individual_iri("regulation","import-alert")),
        ]
