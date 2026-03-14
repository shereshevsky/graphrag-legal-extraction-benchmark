"""
Evaluation dataset for GraphRAG structured extraction benchmark — Legal Domain.

50 passages of varying complexity with gold-standard entity-relation triples,
covering contracts, case law, regulatory compliance, corporate governance,
intellectual property, employment law, litigation, and international law.

Passages are original compositions inspired by public-domain legal knowledge
to avoid copyright issues. Each sample includes:
  - text: the input passage
  - complexity: "simple" | "moderate" | "complex" | "edge"
  - domain: legal sub-domain tag
  - gold_entities: list of canonical entity names
  - gold_triples: list of (subject, predicate, object) tuples
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Sample:
    id: str
    text: str
    complexity: str  # simple | moderate | complex | edge
    gold_entities: List[str]
    gold_triples: List[Tuple[str, str, str]]
    domain: str = ""


DATASET: List[Sample] = [
    # ══════════════════════════════════════════════════════════════════
    # SIMPLE — single clause or straightforward legal fact (15 samples)
    # ══════════════════════════════════════════════════════════════════

    Sample(
        id="simple_01",
        text="Acme Corporation filed a patent infringement lawsuit against "
             "Widget Industries in the United States District Court for the "
             "Northern District of California on March 15, 2024.",
        complexity="simple",
        domain="litigation",
        gold_entities=[
            "Acme Corporation", "Widget Industries",
            "United States District Court for the Northern District of California",
        ],
        gold_triples=[
            ("Acme Corporation", "filed_lawsuit_against", "Widget Industries"),
            ("Acme Corporation", "filed_in", "United States District Court for the Northern District of California"),
        ],
    ),

    Sample(
        id="simple_02",
        text="The General Data Protection Regulation, enacted by the European "
             "Union in 2016, requires data controllers to obtain explicit consent "
             "from data subjects before processing personal data.",
        complexity="simple",
        domain="regulatory",
        gold_entities=[
            "General Data Protection Regulation", "European Union",
            "data controllers", "data subjects",
        ],
        gold_triples=[
            ("General Data Protection Regulation", "enacted_by", "European Union"),
            ("General Data Protection Regulation", "requires", "data controllers"),
            ("data controllers", "must_obtain_consent_from", "data subjects"),
        ],
    ),

    Sample(
        id="simple_03",
        text="Attorney Sarah Chen represented Greenfield LLC in the breach of "
             "contract dispute. The case was settled for $2.3 million.",
        complexity="simple",
        domain="litigation",
        gold_entities=[
            "Sarah Chen", "Greenfield LLC",
        ],
        gold_triples=[
            ("Sarah Chen", "represented", "Greenfield LLC"),
            ("Greenfield LLC", "settled_for", "$2.3 million"),
        ],
    ),

    Sample(
        id="simple_04",
        text="The Securities and Exchange Commission imposed a $500,000 fine "
             "on Trident Capital for failing to disclose material conflicts of "
             "interest to investors.",
        complexity="simple",
        domain="regulatory",
        gold_entities=[
            "Securities and Exchange Commission", "Trident Capital",
        ],
        gold_triples=[
            ("Securities and Exchange Commission", "fined", "Trident Capital"),
            ("Trident Capital", "failed_to_disclose", "material conflicts of interest"),
        ],
    ),

    Sample(
        id="simple_05",
        text="Under Section 101 of the United States Bankruptcy Code, a debtor "
             "may file a voluntary petition for Chapter 7 liquidation in any "
             "federal bankruptcy court.",
        complexity="simple",
        domain="bankruptcy",
        gold_entities=[
            "Section 101", "United States Bankruptcy Code", "Chapter 7",
        ],
        gold_triples=[
            ("Section 101", "part_of", "United States Bankruptcy Code"),
            ("United States Bankruptcy Code", "authorizes", "Chapter 7"),
        ],
    ),

    Sample(
        id="simple_06",
        text="Judge Maria Torres of the Ninth Circuit Court of Appeals ruled "
             "that the non-compete clause in the employment agreement was "
             "unenforceable under California law.",
        complexity="simple",
        domain="employment",
        gold_entities=[
            "Maria Torres", "Ninth Circuit Court of Appeals",
            "non-compete clause", "California",
        ],
        gold_triples=[
            ("Maria Torres", "member_of", "Ninth Circuit Court of Appeals"),
            ("Maria Torres", "ruled_unenforceable", "non-compete clause"),
            ("non-compete clause", "unenforceable_under", "California"),
        ],
    ),

    Sample(
        id="simple_07",
        text="Landlord Pacific Realty granted tenant CloudStart Inc. a five-year "
             "commercial lease for office space at 200 Market Street, San Francisco.",
        complexity="simple",
        domain="real_estate",
        gold_entities=[
            "Pacific Realty", "CloudStart Inc.",
            "200 Market Street", "San Francisco",
        ],
        gold_triples=[
            ("Pacific Realty", "granted_lease_to", "CloudStart Inc."),
            ("CloudStart Inc.", "leased_property_at", "200 Market Street"),
            ("200 Market Street", "located_in", "San Francisco"),
        ],
    ),

    Sample(
        id="simple_08",
        text="The United States Patent and Trademark Office granted Patent "
             "No. US11,234,567 to NeuralTech Corp. for a method of training "
             "large language models using federated learning.",
        complexity="simple",
        domain="intellectual_property",
        gold_entities=[
            "United States Patent and Trademark Office", "NeuralTech Corp.",
            "Patent No. US11,234,567",
        ],
        gold_triples=[
            ("United States Patent and Trademark Office", "granted", "Patent No. US11,234,567"),
            ("Patent No. US11,234,567", "assigned_to", "NeuralTech Corp."),
        ],
    ),

    Sample(
        id="simple_09",
        text="The attorney-client privilege protects confidential communications "
             "between a lawyer and their client from compelled disclosure in court "
             "proceedings.",
        complexity="simple",
        domain="legal_doctrine",
        gold_entities=[
            "attorney-client privilege",
        ],
        gold_triples=[
            ("attorney-client privilege", "protects", "confidential communications"),
        ],
    ),

    Sample(
        id="simple_10",
        text="Morrison & Foerster LLP advised Quantum Dynamics on its $800 million "
             "initial public offering listed on the New York Stock Exchange.",
        complexity="simple",
        domain="corporate",
        gold_entities=[
            "Morrison & Foerster LLP", "Quantum Dynamics",
            "New York Stock Exchange",
        ],
        gold_triples=[
            ("Morrison & Foerster LLP", "advised", "Quantum Dynamics"),
            ("Quantum Dynamics", "listed_on", "New York Stock Exchange"),
        ],
    ),

    Sample(
        id="simple_11",
        text="The arbitration clause in the service agreement requires all "
             "disputes between Vendor Solutions Ltd. and its clients to be "
             "resolved through binding arbitration administered by the American "
             "Arbitration Association.",
        complexity="simple",
        domain="contract",
        gold_entities=[
            "Vendor Solutions Ltd.", "American Arbitration Association",
        ],
        gold_triples=[
            ("Vendor Solutions Ltd.", "subject_to_arbitration_by", "American Arbitration Association"),
        ],
    ),

    Sample(
        id="simple_12",
        text="The Sarbanes-Oxley Act of 2002 requires public companies to "
             "maintain internal controls over financial reporting and mandates "
             "CEO and CFO certification of annual reports.",
        complexity="simple",
        domain="regulatory",
        gold_entities=[
            "Sarbanes-Oxley Act of 2002",
        ],
        gold_triples=[
            ("Sarbanes-Oxley Act of 2002", "requires", "internal controls over financial reporting"),
            ("Sarbanes-Oxley Act of 2002", "mandates", "CEO and CFO certification"),
        ],
    ),

    Sample(
        id="simple_13",
        text="The Supreme Court of the United States granted certiorari in "
             "Henderson v. DataFlow Corp., agreeing to review the Sixth Circuit's "
             "interpretation of the Computer Fraud and Abuse Act.",
        complexity="simple",
        domain="litigation",
        gold_entities=[
            "Supreme Court of the United States",
            "Henderson v. DataFlow Corp.",
            "Sixth Circuit", "Computer Fraud and Abuse Act",
        ],
        gold_triples=[
            ("Supreme Court of the United States", "granted_certiorari_in", "Henderson v. DataFlow Corp."),
            ("Henderson v. DataFlow Corp.", "appealed_from", "Sixth Circuit"),
            ("Henderson v. DataFlow Corp.", "interprets", "Computer Fraud and Abuse Act"),
        ],
    ),

    Sample(
        id="simple_14",
        text="Delaware's Court of Chancery is widely recognized as the preeminent "
             "forum for corporate governance disputes in the United States, with "
             "jurisdiction over more than 60% of Fortune 500 companies incorporated "
             "in the state.",
        complexity="simple",
        domain="corporate",
        gold_entities=[
            "Court of Chancery", "Delaware", "United States",
        ],
        gold_triples=[
            ("Court of Chancery", "located_in", "Delaware"),
            ("Court of Chancery", "has_jurisdiction_over", "corporate governance disputes"),
        ],
    ),

    Sample(
        id="simple_15",
        text="The Freedom of Information Act entitles any person to request access "
             "to federal agency records, unless the records fall within one of nine "
             "statutory exemptions.",
        complexity="simple",
        domain="administrative",
        gold_entities=[
            "Freedom of Information Act",
        ],
        gold_triples=[
            ("Freedom of Information Act", "grants_right_to", "access to federal agency records"),
        ],
    ),

    # ══════════════════════════════════════════════════════════════════
    # MODERATE — multi-party relationships, contract provisions (15)
    # ══════════════════════════════════════════════════════════════════

    Sample(
        id="moderate_01",
        text="In the merger agreement between Apex Pharmaceuticals and BioVista "
             "Therapeutics, Apex agreed to pay $4.2 billion in cash and stock. "
             "The deal was subject to approval by the Federal Trade Commission "
             "and the European Commission. Skadden, Arps, Slate, Meagher & Flom "
             "served as legal counsel to Apex, while Wachtell, Lipton, Rosen & "
             "Katz represented BioVista.",
        complexity="moderate",
        domain="mergers_acquisitions",
        gold_entities=[
            "Apex Pharmaceuticals", "BioVista Therapeutics",
            "Federal Trade Commission", "European Commission",
            "Skadden, Arps, Slate, Meagher & Flom",
            "Wachtell, Lipton, Rosen & Katz",
        ],
        gold_triples=[
            ("Apex Pharmaceuticals", "acquiring", "BioVista Therapeutics"),
            ("Apex Pharmaceuticals", "subject_to_approval_by", "Federal Trade Commission"),
            ("Apex Pharmaceuticals", "subject_to_approval_by", "European Commission"),
            ("Skadden, Arps, Slate, Meagher & Flom", "represented", "Apex Pharmaceuticals"),
            ("Wachtell, Lipton, Rosen & Katz", "represented", "BioVista Therapeutics"),
        ],
    ),

    Sample(
        id="moderate_02",
        text="The Employment Non-Discrimination Act proposed by Senator Marcus "
             "Webb would amend Title VII of the Civil Rights Act of 1964 to "
             "prohibit workplace discrimination based on sexual orientation and "
             "gender identity. The bill has been endorsed by the American Bar "
             "Association and opposed by the National Federation of Independent "
             "Business.",
        complexity="moderate",
        domain="employment",
        gold_entities=[
            "Employment Non-Discrimination Act", "Marcus Webb",
            "Title VII", "Civil Rights Act of 1964",
            "American Bar Association",
            "National Federation of Independent Business",
        ],
        gold_triples=[
            ("Employment Non-Discrimination Act", "proposed_by", "Marcus Webb"),
            ("Employment Non-Discrimination Act", "amends", "Title VII"),
            ("Title VII", "part_of", "Civil Rights Act of 1964"),
            ("American Bar Association", "endorsed", "Employment Non-Discrimination Act"),
            ("National Federation of Independent Business", "opposed", "Employment Non-Discrimination Act"),
        ],
    ),

    Sample(
        id="moderate_03",
        text="Under the master services agreement, Zenith Consulting agreed to "
             "provide IT infrastructure services to First National Bank for a "
             "term of three years, with automatic renewal unless either party "
             "provides 90 days' written notice. The agreement includes a "
             "limitation of liability capped at $10 million and requires Zenith "
             "to maintain cyber liability insurance with a minimum coverage of "
             "$5 million through Lloyd's of London.",
        complexity="moderate",
        domain="contract",
        gold_entities=[
            "Zenith Consulting", "First National Bank", "Lloyd's of London",
        ],
        gold_triples=[
            ("Zenith Consulting", "provides_services_to", "First National Bank"),
            ("Zenith Consulting", "liability_capped_at", "$10 million"),
            ("Zenith Consulting", "insured_by", "Lloyd's of London"),
        ],
    ),

    Sample(
        id="moderate_04",
        text="In Ortega v. Pinnacle Health Systems, the plaintiff alleged that "
             "Pinnacle violated the Americans with Disabilities Act by failing "
             "to provide reasonable accommodations for her chronic fatigue "
             "syndrome. The Equal Employment Opportunity Commission filed an "
             "amicus brief supporting Ortega's position, citing its 2023 guidance "
             "on long-duration health conditions.",
        complexity="moderate",
        domain="employment",
        gold_entities=[
            "Ortega v. Pinnacle Health Systems",
            "Pinnacle Health Systems",
            "Americans with Disabilities Act",
            "Equal Employment Opportunity Commission",
            "Ortega",
        ],
        gold_triples=[
            ("Ortega", "filed_suit_against", "Pinnacle Health Systems"),
            ("Pinnacle Health Systems", "alleged_to_violate", "Americans with Disabilities Act"),
            ("Equal Employment Opportunity Commission", "filed_amicus_in", "Ortega v. Pinnacle Health Systems"),
            ("Equal Employment Opportunity Commission", "supported", "Ortega"),
        ],
    ),

    Sample(
        id="moderate_05",
        text="The shareholders' agreement of Vertex Holdings requires that any "
             "transfer of shares by a founding member must first be offered to "
             "existing shareholders under a right of first refusal. The agreement "
             "was drafted by Kirkland & Ellis and is governed by the laws of the "
             "State of Delaware.",
        complexity="moderate",
        domain="corporate",
        gold_entities=[
            "Vertex Holdings", "Kirkland & Ellis", "Delaware",
        ],
        gold_triples=[
            ("Vertex Holdings", "has_provision", "right of first refusal"),
            ("Kirkland & Ellis", "drafted", "shareholders' agreement"),
            ("shareholders' agreement", "governed_by", "Delaware"),
        ],
    ),

    Sample(
        id="moderate_06",
        text="Following the data breach at Meridian Financial Group, the "
             "California Attorney General's office launched an investigation "
             "under the California Consumer Privacy Act. Meridian retained "
             "Gibson, Dunn & Crutcher to handle the regulatory response and "
             "engaged CrowdStrike for the forensic analysis. Approximately "
             "3.2 million customer records were compromised.",
        complexity="moderate",
        domain="regulatory",
        gold_entities=[
            "Meridian Financial Group", "California Attorney General",
            "California Consumer Privacy Act",
            "Gibson, Dunn & Crutcher", "CrowdStrike",
        ],
        gold_triples=[
            ("California Attorney General", "investigating", "Meridian Financial Group"),
            ("California Attorney General", "investigating_under", "California Consumer Privacy Act"),
            ("Gibson, Dunn & Crutcher", "retained_by", "Meridian Financial Group"),
            ("CrowdStrike", "retained_by", "Meridian Financial Group"),
        ],
    ),

    Sample(
        id="moderate_07",
        text="The World Intellectual Property Organization administered the "
             "domain name dispute between TechNova Inc. and CyberSquat Holdings "
             "under the Uniform Domain-Name Dispute-Resolution Policy. The "
             "three-member panel, chaired by arbitrator Dr. Klaus Fischer, "
             "ordered the transfer of the disputed domain technova.com to "
             "TechNova Inc.",
        complexity="moderate",
        domain="intellectual_property",
        gold_entities=[
            "World Intellectual Property Organization", "TechNova Inc.",
            "CyberSquat Holdings",
            "Uniform Domain-Name Dispute-Resolution Policy",
            "Klaus Fischer",
        ],
        gold_triples=[
            ("World Intellectual Property Organization", "administered", "domain name dispute"),
            ("TechNova Inc.", "disputed_with", "CyberSquat Holdings"),
            ("Klaus Fischer", "chaired", "panel"),
            ("panel", "ordered_transfer_to", "TechNova Inc."),
        ],
    ),

    Sample(
        id="moderate_08",
        text="The indemnification clause in the asset purchase agreement between "
             "Sterling Manufacturing and Orion Industrial provides that Sterling "
             "shall indemnify Orion against any losses arising from pre-closing "
             "environmental liabilities at the Riverside plant. The clause "
             "survives for 36 months after closing and is subject to a "
             "$2 million deductible basket.",
        complexity="moderate",
        domain="mergers_acquisitions",
        gold_entities=[
            "Sterling Manufacturing", "Orion Industrial", "Riverside plant",
        ],
        gold_triples=[
            ("Sterling Manufacturing", "sold_assets_to", "Orion Industrial"),
            ("Sterling Manufacturing", "indemnifies", "Orion Industrial"),
            ("Sterling Manufacturing", "liable_for", "environmental liabilities"),
            ("environmental liabilities", "located_at", "Riverside plant"),
        ],
    ),

    Sample(
        id="moderate_09",
        text="In its 2024 enforcement action, the Federal Energy Regulatory "
             "Commission found that Pacific Gas & Electric Company had engaged "
             "in market manipulation in the Western wholesale electricity market. "
             "FERC imposed a civil penalty of $28 million and required PG&E to "
             "implement a comprehensive compliance program monitored by an "
             "independent compliance officer appointed by the Commission.",
        complexity="moderate",
        domain="regulatory",
        gold_entities=[
            "Federal Energy Regulatory Commission",
            "Pacific Gas & Electric Company",
        ],
        gold_triples=[
            ("Federal Energy Regulatory Commission", "found_violation_by", "Pacific Gas & Electric Company"),
            ("Pacific Gas & Electric Company", "engaged_in", "market manipulation"),
            ("Federal Energy Regulatory Commission", "fined", "Pacific Gas & Electric Company"),
        ],
    ),

    Sample(
        id="moderate_10",
        text="The joint venture agreement between Sumitomo Chemical and BASF "
             "established AgriSynth LLC, a Delaware limited liability company, "
             "to develop next-generation crop protection products. Each party "
             "holds a 50% membership interest. Disputes are to be resolved by "
             "ICC arbitration seated in Singapore.",
        complexity="moderate",
        domain="corporate",
        gold_entities=[
            "Sumitomo Chemical", "BASF", "AgriSynth LLC",
            "Delaware", "ICC", "Singapore",
        ],
        gold_triples=[
            ("Sumitomo Chemical", "formed_joint_venture", "AgriSynth LLC"),
            ("BASF", "formed_joint_venture", "AgriSynth LLC"),
            ("AgriSynth LLC", "incorporated_in", "Delaware"),
            ("AgriSynth LLC", "disputes_resolved_by", "ICC"),
            ("ICC", "seated_in", "Singapore"),
        ],
    ),

    Sample(
        id="moderate_11",
        text="The consent decree entered in United States v. TechComm Solutions "
             "requires TechComm to divest its cloud storage division within "
             "180 days. The Department of Justice Antitrust Division negotiated "
             "the decree after finding that TechComm's acquisition of DataVault "
             "Corp. substantially lessened competition in the enterprise cloud "
             "storage market.",
        complexity="moderate",
        domain="antitrust",
        gold_entities=[
            "United States v. TechComm Solutions", "TechComm Solutions",
            "Department of Justice Antitrust Division", "DataVault Corp.",
        ],
        gold_triples=[
            ("TechComm Solutions", "must_divest", "cloud storage division"),
            ("Department of Justice Antitrust Division", "negotiated", "consent decree"),
            ("TechComm Solutions", "acquired", "DataVault Corp."),
            ("TechComm Solutions", "lessened_competition_in", "enterprise cloud storage market"),
        ],
    ),

    Sample(
        id="moderate_12",
        text="The licensing agreement grants PharmaCo Ltd. an exclusive, "
             "worldwide license to manufacture and sell products covered by "
             "the patent portfolio of University of Cambridge. In exchange, "
             "PharmaCo shall pay a 6% royalty on net sales and a $15 million "
             "upfront fee. The license terminates upon expiration of the last "
             "patent in the portfolio.",
        complexity="moderate",
        domain="intellectual_property",
        gold_entities=[
            "PharmaCo Ltd.", "University of Cambridge",
        ],
        gold_triples=[
            ("PharmaCo Ltd.", "licensed_from", "University of Cambridge"),
            ("PharmaCo Ltd.", "pays_royalty_to", "University of Cambridge"),
        ],
    ),

    Sample(
        id="moderate_13",
        text="The class action complaint filed in the Southern District of "
             "New York alleges that Goldman Sachs misled investors about the "
             "risks of its mortgage-backed securities. Lead plaintiff the "
             "Ohio Public Employees Retirement System seeks damages under "
             "Sections 11 and 12 of the Securities Act of 1933.",
        complexity="moderate",
        domain="litigation",
        gold_entities=[
            "Southern District of New York", "Goldman Sachs",
            "Ohio Public Employees Retirement System",
            "Securities Act of 1933",
        ],
        gold_triples=[
            ("Ohio Public Employees Retirement System", "filed_suit_against", "Goldman Sachs"),
            ("Ohio Public Employees Retirement System", "filed_in", "Southern District of New York"),
            ("Goldman Sachs", "alleged_to_mislead", "investors"),
            ("Ohio Public Employees Retirement System", "claims_under", "Securities Act of 1933"),
        ],
    ),

    Sample(
        id="moderate_14",
        text="The extradition treaty between the United Kingdom and the United "
             "States permits extradition for offenses punishable by imprisonment "
             "of at least one year in both jurisdictions. The Home Secretary must "
             "approve any extradition request, subject to review by the High "
             "Court of Justice.",
        complexity="moderate",
        domain="international",
        gold_entities=[
            "United Kingdom", "United States",
            "Home Secretary", "High Court of Justice",
        ],
        gold_triples=[
            ("United Kingdom", "has_extradition_treaty_with", "United States"),
            ("Home Secretary", "approves", "extradition request"),
            ("High Court of Justice", "reviews", "extradition request"),
        ],
    ),

    Sample(
        id="moderate_15",
        text="Whistleblower protections under the Dodd-Frank Wall Street Reform "
             "Act entitle individuals who report securities violations to the SEC "
             "to receive between 10% and 30% of monetary sanctions exceeding "
             "$1 million. Since 2011, the SEC's Office of the Whistleblower has "
             "awarded over $1.5 billion to qualifying tipsters.",
        complexity="moderate",
        domain="regulatory",
        gold_entities=[
            "Dodd-Frank Wall Street Reform Act",
            "SEC", "Office of the Whistleblower",
        ],
        gold_triples=[
            ("Dodd-Frank Wall Street Reform Act", "provides", "whistleblower protections"),
            ("Office of the Whistleblower", "part_of", "SEC"),
            ("Office of the Whistleblower", "awarded", "$1.5 billion"),
        ],
    ),

    # ══════════════════════════════════════════════════════════════════
    # COMPLEX — regulatory chains, multi-jurisdictional, nested (15)
    # ══════════════════════════════════════════════════════════════════

    Sample(
        id="complex_01",
        text="The cross-border acquisition of London-based FinSecure PLC by "
             "Tokyo-headquartered Nomura Holdings required regulatory approvals "
             "from the Financial Conduct Authority in the United Kingdom, the "
             "Japan Financial Services Agency, and the Committee on Foreign "
             "Investment in the United States. Freshfields Bruckhaus Deringer "
             "advised Nomura on UK regulatory matters, while Sullivan & Cromwell "
             "handled US CFIUS clearance. The FCA imposed conditions requiring "
             "FinSecure to maintain a separate UK-regulated subsidiary with an "
             "independent board of directors for at least five years post-closing.",
        complexity="complex",
        domain="mergers_acquisitions",
        gold_entities=[
            "FinSecure PLC", "Nomura Holdings", "London", "Tokyo",
            "Financial Conduct Authority", "United Kingdom",
            "Japan Financial Services Agency",
            "Committee on Foreign Investment in the United States",
            "Freshfields Bruckhaus Deringer", "Sullivan & Cromwell",
        ],
        gold_triples=[
            ("Nomura Holdings", "acquiring", "FinSecure PLC"),
            ("FinSecure PLC", "headquartered_in", "London"),
            ("Nomura Holdings", "headquartered_in", "Tokyo"),
            ("Nomura Holdings", "subject_to_approval_by", "Financial Conduct Authority"),
            ("Nomura Holdings", "subject_to_approval_by", "Japan Financial Services Agency"),
            ("Nomura Holdings", "subject_to_approval_by", "Committee on Foreign Investment in the United States"),
            ("Freshfields Bruckhaus Deringer", "advised", "Nomura Holdings"),
            ("Sullivan & Cromwell", "advised", "Nomura Holdings"),
            ("Financial Conduct Authority", "imposed_conditions_on", "FinSecure PLC"),
        ],
    ),

    Sample(
        id="complex_02",
        text="In the landmark antitrust case European Commission v. Alphabet Inc., "
             "the Commission's Directorate-General for Competition found that "
             "Google Search had abused its dominant position by systematically "
             "favoring its own comparison shopping service, Google Shopping, over "
             "competing services such as Foundem, Kelkoo, and PriceRunner. "
             "Commissioner Margrethe Vestager announced a fine of EUR 2.42 billion "
             "and ordered Alphabet to apply equal treatment to rival comparison "
             "shopping services within 90 days. Alphabet appealed the decision to "
             "the General Court of the European Union, which largely upheld the "
             "Commission's findings in November 2021.",
        complexity="complex",
        domain="antitrust",
        gold_entities=[
            "European Commission", "Alphabet Inc.",
            "Directorate-General for Competition",
            "Google Search", "Google Shopping",
            "Foundem", "Kelkoo", "PriceRunner",
            "Margrethe Vestager",
            "General Court of the European Union",
        ],
        gold_triples=[
            ("European Commission", "brought_case_against", "Alphabet Inc."),
            ("Directorate-General for Competition", "investigated", "Google Search"),
            ("Google Search", "favored", "Google Shopping"),
            ("Foundem", "competed_with", "Google Shopping"),
            ("Kelkoo", "competed_with", "Google Shopping"),
            ("PriceRunner", "competed_with", "Google Shopping"),
            ("Margrethe Vestager", "announced_fine_against", "Alphabet Inc."),
            ("Alphabet Inc.", "appealed_to", "General Court of the European Union"),
            ("General Court of the European Union", "upheld", "European Commission"),
        ],
    ),

    Sample(
        id="complex_03",
        text="The syndicated loan facility arranged by JPMorgan Chase as lead "
             "arranger provides Consolidated Energy Holdings with a $3.5 billion "
             "revolving credit facility and a $1.5 billion term loan. The facility "
             "is guaranteed by all domestic subsidiaries of Consolidated and "
             "secured by substantially all assets. Bank of America and Citigroup "
             "serve as co-syndication agents. The credit agreement contains "
             "financial covenants requiring a maximum leverage ratio of 4.0x and "
             "a minimum interest coverage ratio of 2.5x, tested quarterly. "
             "Davis Polk & Wardwell represented the lender syndicate.",
        complexity="complex",
        domain="finance",
        gold_entities=[
            "JPMorgan Chase", "Consolidated Energy Holdings",
            "Bank of America", "Citigroup",
            "Davis Polk & Wardwell",
        ],
        gold_triples=[
            ("JPMorgan Chase", "lead_arranger_for", "Consolidated Energy Holdings"),
            ("Bank of America", "co_syndication_agent_for", "Consolidated Energy Holdings"),
            ("Citigroup", "co_syndication_agent_for", "Consolidated Energy Holdings"),
            ("Davis Polk & Wardwell", "represented", "lender syndicate"),
            ("Consolidated Energy Holdings", "subject_to", "maximum leverage ratio"),
        ],
    ),

    Sample(
        id="complex_04",
        text="The multi-district litigation In re: National Opioid Crisis "
             "Litigation consolidated over 2,000 lawsuits from state attorneys "
             "general, municipalities, and hospital systems against Purdue Pharma, "
             "Johnson & Johnson, McKesson Corporation, and AmerisourceBergen. "
             "Judge Dan Aaron Polster of the Northern District of Ohio oversaw "
             "the proceedings. The Sackler family, as majority owners of Purdue "
             "Pharma, agreed to contribute $6 billion to a settlement trust, "
             "contingent upon receiving a release from civil liability. The "
             "Department of Justice intervened, arguing that the non-debtor "
             "third-party releases violated principles established in Czyzewski "
             "v. Jevic Holding Corp.",
        complexity="complex",
        domain="litigation",
        gold_entities=[
            "In re: National Opioid Crisis Litigation",
            "Purdue Pharma", "Johnson & Johnson",
            "McKesson Corporation", "AmerisourceBergen",
            "Dan Aaron Polster", "Northern District of Ohio",
            "Sackler family", "Department of Justice",
            "Czyzewski v. Jevic Holding Corp.",
        ],
        gold_triples=[
            ("Dan Aaron Polster", "oversaw", "In re: National Opioid Crisis Litigation"),
            ("Dan Aaron Polster", "member_of", "Northern District of Ohio"),
            ("Sackler family", "owns", "Purdue Pharma"),
            ("Sackler family", "contributed_to", "settlement trust"),
            ("Department of Justice", "intervened_in", "In re: National Opioid Crisis Litigation"),
            ("Department of Justice", "cited", "Czyzewski v. Jevic Holding Corp."),
        ],
    ),

    Sample(
        id="complex_05",
        text="The GDPR transfer impact assessment conducted by Deloitte for "
             "Nordic Bank ASA concluded that the bank's use of Amazon Web "
             "Services data centers in the United States required supplementary "
             "measures following the Schrems II ruling by the Court of Justice "
             "of the European Union. The assessment recommended implementing "
             "standard contractual clauses approved by the European Data "
             "Protection Board, combined with encryption where the keys are "
             "held exclusively within the European Economic Area. The Norwegian "
             "Data Protection Authority subsequently approved the bank's "
             "transfer mechanism under Article 46 of the GDPR.",
        complexity="complex",
        domain="regulatory",
        gold_entities=[
            "Deloitte", "Nordic Bank ASA", "Amazon Web Services",
            "United States", "Schrems II",
            "Court of Justice of the European Union",
            "European Data Protection Board",
            "European Economic Area",
            "Norwegian Data Protection Authority", "GDPR",
        ],
        gold_triples=[
            ("Deloitte", "conducted_assessment_for", "Nordic Bank ASA"),
            ("Nordic Bank ASA", "uses", "Amazon Web Services"),
            ("Amazon Web Services", "located_in", "United States"),
            ("Schrems II", "decided_by", "Court of Justice of the European Union"),
            ("European Data Protection Board", "approved", "standard contractual clauses"),
            ("Norwegian Data Protection Authority", "approved", "transfer mechanism"),
        ],
    ),

    Sample(
        id="complex_06",
        text="The trade secret misappropriation claim in Waymo LLC v. Uber "
             "Technologies arose when Anthony Levandowski, a former Waymo "
             "engineer, allegedly downloaded 14,000 proprietary files related "
             "to LiDAR sensor technology before founding Otto Trucking, which "
             "Uber subsequently acquired for $680 million. Judge William Alsup "
             "of the Northern District of California issued a preliminary "
             "injunction barring Levandowski from working on LiDAR projects "
             "at Uber. The case settled during trial for approximately "
             "$245 million in Uber equity, and Levandowski was later indicted "
             "by a federal grand jury on 33 counts of trade secret theft.",
        complexity="complex",
        domain="intellectual_property",
        gold_entities=[
            "Waymo LLC", "Uber Technologies", "Anthony Levandowski",
            "Otto Trucking", "William Alsup",
            "Northern District of California",
        ],
        gold_triples=[
            ("Waymo LLC", "filed_suit_against", "Uber Technologies"),
            ("Anthony Levandowski", "formerly_employed_by", "Waymo LLC"),
            ("Anthony Levandowski", "founded", "Otto Trucking"),
            ("Uber Technologies", "acquired", "Otto Trucking"),
            ("William Alsup", "issued_injunction_in", "Waymo LLC v. Uber Technologies"),
            ("William Alsup", "member_of", "Northern District of California"),
        ],
    ),

    Sample(
        id="complex_07",
        text="The SPAC merger between Churchill Capital Corp IV and Lucid "
             "Motors resulted in Lucid Group Inc. becoming a publicly traded "
             "company on the NASDAQ. The SEC subsequently investigated whether "
             "Lucid had made materially misleading projections in the proxy "
             "statement filed with the commission. The securities class action "
             "Atieva v. Lucid Group, filed in the Northern District of Texas, "
             "alleged violations of Section 10(b) of the Securities Exchange "
             "Act of 1934 and Rule 10b-5. Latham & Watkins defended Lucid while "
             "Bernstein Litowitz Berger & Grossmann represented the plaintiff class.",
        complexity="complex",
        domain="litigation",
        gold_entities=[
            "Churchill Capital Corp IV", "Lucid Motors", "Lucid Group Inc.",
            "NASDAQ", "SEC",
            "Atieva v. Lucid Group", "Northern District of Texas",
            "Securities Exchange Act of 1934", "Rule 10b-5",
            "Latham & Watkins",
            "Bernstein Litowitz Berger & Grossmann",
        ],
        gold_triples=[
            ("Churchill Capital Corp IV", "merged_with", "Lucid Motors"),
            ("Lucid Group Inc.", "listed_on", "NASDAQ"),
            ("SEC", "investigated", "Lucid Group Inc."),
            ("Atieva v. Lucid Group", "filed_in", "Northern District of Texas"),
            ("Atieva v. Lucid Group", "claims_under", "Securities Exchange Act of 1934"),
            ("Latham & Watkins", "defended", "Lucid Group Inc."),
            ("Bernstein Litowitz Berger & Grossmann", "represented", "plaintiff class"),
        ],
    ),

    Sample(
        id="complex_08",
        text="The bilateral investment treaty between the Republic of Argentina "
             "and the Kingdom of Spain provides that investors may submit "
             "disputes to the International Centre for Settlement of Investment "
             "Disputes. In Repsol S.A. v. Argentine Republic, the tribunal "
             "found that Argentina's nationalization of YPF S.A. constituted "
             "an expropriation in violation of Article 5 of the treaty. The "
             "tribunal, presided over by Judge Yves Fortier, awarded Repsol "
             "$5 billion in compensation. Argentina challenged the award at "
             "the ICSID annulment committee, which declined to annul.",
        complexity="complex",
        domain="international",
        gold_entities=[
            "Argentina", "Spain",
            "International Centre for Settlement of Investment Disputes",
            "Repsol S.A.", "YPF S.A.",
            "Yves Fortier", "ICSID annulment committee",
        ],
        gold_triples=[
            ("Argentina", "has_treaty_with", "Spain"),
            ("Repsol S.A.", "filed_claim_against", "Argentina"),
            ("Argentina", "nationalized", "YPF S.A."),
            ("Yves Fortier", "presided_over", "tribunal"),
            ("tribunal", "awarded_compensation_to", "Repsol S.A."),
            ("Argentina", "challenged_at", "ICSID annulment committee"),
            ("ICSID annulment committee", "declined_to_annul", "award"),
        ],
    ),

    Sample(
        id="complex_09",
        text="The environmental remediation consent order between the "
             "Environmental Protection Agency and ChemWorks International "
             "requires ChemWorks to remediate PCB contamination at three "
             "Superfund sites along the Hudson River. The order, issued under "
             "Section 106 of the Comprehensive Environmental Response, "
             "Compensation, and Liability Act, establishes a phased cleanup "
             "timeline spanning 15 years. General Electric, as a prior operator "
             "of the sites, bears joint and several liability with ChemWorks. "
             "The New York State Department of Environmental Conservation is "
             "co-enforcing the order alongside the EPA.",
        complexity="complex",
        domain="environmental",
        gold_entities=[
            "Environmental Protection Agency", "ChemWorks International",
            "Hudson River", "Section 106",
            "Comprehensive Environmental Response, Compensation, and Liability Act",
            "General Electric",
            "New York State Department of Environmental Conservation",
        ],
        gold_triples=[
            ("Environmental Protection Agency", "issued_order_against", "ChemWorks International"),
            ("ChemWorks International", "must_remediate", "PCB contamination"),
            ("Section 106", "part_of", "Comprehensive Environmental Response, Compensation, and Liability Act"),
            ("General Electric", "jointly_liable_with", "ChemWorks International"),
            ("New York State Department of Environmental Conservation", "co_enforcing_with", "Environmental Protection Agency"),
        ],
    ),

    Sample(
        id="complex_10",
        text="The SEC's Division of Corporation Finance issued a Wells notice "
             "to Terraform Labs and its CEO Do Kwon, signaling an intent to "
             "bring enforcement action for alleged violations of the Securities "
             "Act of 1933 in connection with the marketing of the TerraUSD "
             "stablecoin. The Southern District of New York subsequently entered "
             "a default judgment after Kwon failed to appear, awarding "
             "disgorgement of $3.6 billion. Singapore's Monetary Authority had "
             "previously issued a prohibition order against Kwon, while South "
             "Korea's Seoul Southern District Prosecutors' Office obtained an "
             "Interpol Red Notice for his arrest.",
        complexity="complex",
        domain="regulatory",
        gold_entities=[
            "Division of Corporation Finance", "SEC",
            "Terraform Labs", "Do Kwon", "TerraUSD",
            "Securities Act of 1933",
            "Southern District of New York",
            "Monetary Authority of Singapore",
            "Seoul Southern District Prosecutors' Office", "Interpol",
        ],
        gold_triples=[
            ("Division of Corporation Finance", "part_of", "SEC"),
            ("Division of Corporation Finance", "issued_wells_notice_to", "Terraform Labs"),
            ("Do Kwon", "ceo_of", "Terraform Labs"),
            ("Terraform Labs", "alleged_to_violate", "Securities Act of 1933"),
            ("Southern District of New York", "entered_judgment_against", "Terraform Labs"),
            ("Monetary Authority of Singapore", "issued_prohibition_against", "Do Kwon"),
            ("Seoul Southern District Prosecutors' Office", "obtained", "Interpol Red Notice"),
        ],
    ),

    Sample(
        id="complex_11",
        text="The complex restructuring of Celestica Group under Chapter 11 of "
             "the United States Bankruptcy Code involved a debtor-in-possession "
             "financing facility of $400 million provided by Apollo Global "
             "Management. The pre-packaged plan of reorganization converted "
             "$2.8 billion of unsecured debt into equity, giving creditors "
             "represented by the ad hoc bondholder group led by Elliott "
             "Management a 72% ownership stake. Judge Robert Drain of the "
             "United States Bankruptcy Court for the Southern District of "
             "New York confirmed the plan over objections from the U.S. Trustee "
             "and a group of minority equity holders represented by Akin Gump "
             "Strauss Hauer & Feld.",
        complexity="complex",
        domain="bankruptcy",
        gold_entities=[
            "Celestica Group", "Chapter 11",
            "United States Bankruptcy Code",
            "Apollo Global Management", "Elliott Management",
            "Robert Drain",
            "United States Bankruptcy Court for the Southern District of New York",
            "U.S. Trustee", "Akin Gump Strauss Hauer & Feld",
        ],
        gold_triples=[
            ("Celestica Group", "filed_under", "Chapter 11"),
            ("Chapter 11", "part_of", "United States Bankruptcy Code"),
            ("Apollo Global Management", "provided_financing_to", "Celestica Group"),
            ("Elliott Management", "led", "ad hoc bondholder group"),
            ("Robert Drain", "confirmed", "plan of reorganization"),
            ("Robert Drain", "member_of", "United States Bankruptcy Court for the Southern District of New York"),
            ("Akin Gump Strauss Hauer & Feld", "represented", "minority equity holders"),
        ],
    ),

    Sample(
        id="complex_12",
        text="Under the EU AI Act adopted in 2024, providers of high-risk AI "
             "systems must conduct a conformity assessment before placing their "
             "product on the European market. The European Artificial Intelligence "
             "Board, established under Article 65 of the regulation, oversees "
             "national supervisory authorities in each member state. France's "
             "CNIL and Germany's Federal Commissioner for Data Protection have "
             "been designated as lead supervisory authorities for AI systems "
             "that process personal data. Non-compliance may result in fines "
             "of up to EUR 35 million or 7% of worldwide annual turnover, "
             "whichever is greater.",
        complexity="complex",
        domain="regulatory",
        gold_entities=[
            "EU AI Act",
            "European Artificial Intelligence Board", "Article 65",
            "CNIL", "France",
            "Federal Commissioner for Data Protection", "Germany",
        ],
        gold_triples=[
            ("EU AI Act", "requires", "conformity assessment"),
            ("European Artificial Intelligence Board", "established_under", "Article 65"),
            ("European Artificial Intelligence Board", "oversees", "national supervisory authorities"),
            ("CNIL", "designated_authority_in", "France"),
            ("Federal Commissioner for Data Protection", "designated_authority_in", "Germany"),
        ],
    ),

    Sample(
        id="complex_13",
        text="The patent infringement trial in Caltech v. Broadcom Corp. and "
             "Apple Inc. resulted in a $1.1 billion verdict for the California "
             "Institute of Technology. The jury in the Central District of "
             "California found that Broadcom's Wi-Fi chips, used in Apple's "
             "iPhone and iPad products, infringed three Caltech patents related "
             "to IRA/LDPC error-correction coding. Judge George Wu denied "
             "post-trial motions for judgment as a matter of law filed by both "
             "defendants. The Federal Circuit subsequently vacated the damages "
             "award and remanded for a new trial on the question of reasonable "
             "royalty calculation.",
        complexity="complex",
        domain="intellectual_property",
        gold_entities=[
            "Caltech v. Broadcom Corp.", "California Institute of Technology",
            "Broadcom Corp.", "Apple Inc.",
            "Central District of California", "George Wu",
            "Federal Circuit",
        ],
        gold_triples=[
            ("California Institute of Technology", "filed_suit_against", "Broadcom Corp."),
            ("California Institute of Technology", "filed_suit_against", "Apple Inc."),
            ("George Wu", "presided_over", "Caltech v. Broadcom Corp."),
            ("George Wu", "denied", "post-trial motions"),
            ("Federal Circuit", "vacated", "damages award"),
            ("Federal Circuit", "remanded", "Caltech v. Broadcom Corp."),
        ],
    ),

    Sample(
        id="complex_14",
        text="The Real Estate Settlement Procedures Act and the Truth in Lending "
             "Act jointly govern the closing process for residential mortgage "
             "loans in the United States. The Consumer Financial Protection "
             "Bureau, which administers both statutes, issued Regulation Z "
             "implementing TILA's disclosure requirements and Regulation X "
             "implementing RESPA's servicing standards. In PHH Corp. v. CFPB, "
             "the D.C. Circuit Court of Appeals held that the CFPB's single-"
             "director structure was constitutional, reversing the panel decision "
             "authored by Judge Brett Kavanaugh that had found the structure "
             "violated the separation of powers.",
        complexity="complex",
        domain="regulatory",
        gold_entities=[
            "Real Estate Settlement Procedures Act", "Truth in Lending Act",
            "United States", "Consumer Financial Protection Bureau",
            "Regulation Z", "Regulation X",
            "PHH Corp. v. CFPB",
            "D.C. Circuit Court of Appeals", "Brett Kavanaugh",
        ],
        gold_triples=[
            ("Consumer Financial Protection Bureau", "administers", "Real Estate Settlement Procedures Act"),
            ("Consumer Financial Protection Bureau", "administers", "Truth in Lending Act"),
            ("Consumer Financial Protection Bureau", "issued", "Regulation Z"),
            ("Consumer Financial Protection Bureau", "issued", "Regulation X"),
            ("D.C. Circuit Court of Appeals", "decided", "PHH Corp. v. CFPB"),
            ("Brett Kavanaugh", "authored_panel_decision_in", "PHH Corp. v. CFPB"),
        ],
    ),

    Sample(
        id="complex_15",
        text="The sanctions compliance investigation by the Office of Foreign "
             "Assets Control revealed that Eurobank AG had processed $2.1 billion "
             "in transactions involving entities on the Specially Designated "
             "Nationals list maintained by OFAC, including payments routed through "
             "correspondent accounts at Deutsche Bank and HSBC to shell companies "
             "linked to Iranian petrochemical exports. The Department of the "
             "Treasury imposed a $900 million civil penalty. Eurobank entered "
             "into a deferred prosecution agreement with the Department of "
             "Justice, overseen by compliance monitor former judge Michael "
             "Mukasey, who serves a three-year term reporting directly to the "
             "Deputy Attorney General.",
        complexity="complex",
        domain="regulatory",
        gold_entities=[
            "Office of Foreign Assets Control", "Eurobank AG",
            "Specially Designated Nationals list",
            "Deutsche Bank", "HSBC",
            "Department of the Treasury", "Department of Justice",
            "Michael Mukasey", "Deputy Attorney General",
        ],
        gold_triples=[
            ("Office of Foreign Assets Control", "investigated", "Eurobank AG"),
            ("Eurobank AG", "processed_transactions_via", "Deutsche Bank"),
            ("Eurobank AG", "processed_transactions_via", "HSBC"),
            ("Department of the Treasury", "fined", "Eurobank AG"),
            ("Eurobank AG", "entered_dpa_with", "Department of Justice"),
            ("Michael Mukasey", "compliance_monitor_for", "Eurobank AG"),
            ("Michael Mukasey", "reports_to", "Deputy Attorney General"),
        ],
    ),

    # ══════════════════════════════════════════════════════════════════
    # EDGE CASES — ambiguous references, negation, temporal shifts (5)
    # ══════════════════════════════════════════════════════════════════

    Sample(
        id="edge_01",
        text="The court held that neither the plaintiff nor the defendant had "
             "standing to challenge the regulation. The motion to dismiss was "
             "granted without prejudice, meaning the case was not decided on "
             "the merits.",
        complexity="edge",
        domain="litigation",
        gold_entities=[],
        gold_triples=[],
        # Edge case: no specific named entities — tests whether the model
        # correctly returns empty results instead of hallucinating
    ),

    Sample(
        id="edge_02",
        text="Prior to the 2019 amendment, Section 230 of the Communications "
             "Decency Act provided broad immunity to internet platforms. After "
             "the amendment introduced by the EARN IT Act proposed by Senator "
             "Lindsey Graham, platforms could lose that immunity if they failed "
             "to comply with best practices established by a newly created "
             "commission. However, the EARN IT Act was not enacted into law "
             "during the 116th Congress and was reintroduced in 2022.",
        complexity="edge",
        domain="regulatory",
        gold_entities=[
            "Section 230", "Communications Decency Act",
            "EARN IT Act", "Lindsey Graham",
        ],
        gold_triples=[
            ("Section 230", "part_of", "Communications Decency Act"),
            ("EARN IT Act", "proposed_by", "Lindsey Graham"),
            ("EARN IT Act", "would_amend", "Section 230"),
            # Note: the EARN IT Act was NOT enacted — models should not
            # produce triples stating it was enacted
        ],
    ),

    Sample(
        id="edge_03",
        text="The merger between Sprint Corporation and T-Mobile US was "
             "initially opposed by the Department of Justice in 2014 under "
             "the Obama administration. When the companies resubmitted their "
             "proposal in 2018, the DOJ under Attorney General William Barr "
             "approved the merger in 2019, subject to the divestiture of "
             "Sprint's prepaid business to Dish Network. The FCC, chaired by "
             "Ajit Pai, also approved the deal. A coalition of state attorneys "
             "general led by New York and California challenged the merger in "
             "the Southern District of New York but lost before Judge Victor "
             "Marrero.",
        complexity="edge",
        domain="antitrust",
        gold_entities=[
            "Sprint Corporation", "T-Mobile US",
            "Department of Justice", "William Barr",
            "Dish Network", "FCC", "Ajit Pai",
            "New York", "California",
            "Southern District of New York", "Victor Marrero",
        ],
        gold_triples=[
            ("Sprint Corporation", "merged_with", "T-Mobile US"),
            ("Department of Justice", "initially_opposed", "merger"),
            ("William Barr", "approved", "merger"),
            ("Sprint Corporation", "divested_to", "Dish Network"),
            ("Ajit Pai", "chaired", "FCC"),
            ("FCC", "approved", "merger"),
            ("Victor Marrero", "ruled_in_favor_of", "merger"),
        ],
    ),

    Sample(
        id="edge_04",
        text="Although the confidentiality agreement signed by both GlobalTech "
             "and Nexus Innovations on January 5, 2023 purported to be governed "
             "by New York law, GlobalTech argued before the tribunal that Swiss "
             "law should apply because the negotiations took place in Zurich and "
             "the subject matter concerned a Swiss subsidiary. The tribunal "
             "seated in Geneva ultimately applied Swiss law, holding that the "
             "choice-of-law clause was superseded by the parties' subsequent "
             "agreement reflected in email correspondence drafted by GlobalTech's "
             "general counsel, Robert Hartmann.",
        complexity="edge",
        domain="international",
        gold_entities=[
            "GlobalTech", "Nexus Innovations",
            "New York", "Switzerland", "Zurich", "Geneva",
            "Robert Hartmann",
        ],
        gold_triples=[
            ("GlobalTech", "signed_agreement_with", "Nexus Innovations"),
            ("confidentiality agreement", "purportedly_governed_by", "New York"),
            ("tribunal", "seated_in", "Geneva"),
            ("tribunal", "applied", "Swiss law"),
            ("Robert Hartmann", "general_counsel_of", "GlobalTech"),
        ],
    ),

    Sample(
        id="edge_05",
        text="The same attorney, David Park, represented both the buyer "
             "Silverlake Partners and the seller Horizon Media Group in the "
             "preliminary stages of the transaction before a conflict of "
             "interest was identified. Park then withdrew from representing "
             "Horizon, which retained Quinn Emanuel Urquhart & Sullivan as "
             "replacement counsel. The State Bar of California subsequently "
             "opened a disciplinary investigation into whether Park's dual "
             "representation violated Rule 1.7 of the California Rules of "
             "Professional Conduct.",
        complexity="edge",
        domain="ethics",
        gold_entities=[
            "David Park", "Silverlake Partners", "Horizon Media Group",
            "Quinn Emanuel Urquhart & Sullivan",
            "State Bar of California", "Rule 1.7",
            "California Rules of Professional Conduct",
        ],
        gold_triples=[
            ("David Park", "represented", "Silverlake Partners"),
            ("David Park", "formerly_represented", "Horizon Media Group"),
            ("David Park", "withdrew_from_representing", "Horizon Media Group"),
            ("Quinn Emanuel Urquhart & Sullivan", "retained_by", "Horizon Media Group"),
            ("State Bar of California", "investigating", "David Park"),
            ("Rule 1.7", "part_of", "California Rules of Professional Conduct"),
        ],
    ),
]


# ── Convenience accessors ────────────────────────────────────────────

def get_dataset() -> List[Sample]:
    """Return the full benchmark dataset."""
    return DATASET


def get_by_complexity(complexity: str) -> List[Sample]:
    """Filter dataset by complexity level."""
    return [s for s in DATASET if s.complexity == complexity]


def get_by_domain(domain: str) -> List[Sample]:
    """Filter dataset by legal sub-domain."""
    return [s for s in DATASET if s.domain == domain]


def dataset_stats() -> dict:
    """Return summary statistics for the dataset."""
    total_entities = sum(len(s.gold_entities) for s in DATASET)
    total_triples = sum(len(s.gold_triples) for s in DATASET)
    complexities = {}
    domains = {}
    for s in DATASET:
        complexities[s.complexity] = complexities.get(s.complexity, 0) + 1
        domains[s.domain] = domains.get(s.domain, 0) + 1
    return {
        "num_samples": len(DATASET),
        "total_gold_entities": total_entities,
        "total_gold_triples": total_triples,
        "by_complexity": complexities,
        "by_domain": domains,
    }


if __name__ == "__main__":
    stats = dataset_stats()
    print(f"Dataset: {stats['num_samples']} samples")
    print(f"  Gold entities: {stats['total_gold_entities']}")
    print(f"  Gold triples:  {stats['total_gold_triples']}")
    print(f"  By complexity: {stats['by_complexity']}")
    print(f"  By domain:     {stats['by_domain']}")
