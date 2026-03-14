"""
Evaluation metrics for structured extraction quality.

Implements fuzzy matching for entities and triples, and computes:
  - JSON validity rate
  - Schema conformance rate
  - Entity precision / recall / F1
  - Triple precision / recall / F1
  - Hallucination rate (entities/triples not grounded in text)
  - Latency statistics
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from rapidfuzz import fuzz

from dataset import Sample
from extraction import ExtractionResult

# Fuzzy match threshold (0-100). Tuned for entity name variations.
ENTITY_MATCH_THRESHOLD = 75
PREDICATE_MATCH_THRESHOLD = 65  # predicates have more variation

# Predicate synonym groups — predicates within the same group are considered
# equivalent. This reflects that GraphRAG cares about semantic correctness,
# not exact predicate strings. Models produce valid but lexically different
# relation names (e.g., "was_born_in" vs "born_in" vs "birthplace").
PREDICATE_SYNONYMS = [
    # ── General relationship predicates ──────────────────────────────
    {"located_in", "is_in", "is_located_in", "situated_in", "in", "location",
     "based_in", "headquartered_in", "hq_in"},
    {"part_of", "belongs_to", "component_of", "member_of", "within",
     "division_of", "unit_of", "branch_of"},
    {"also_known_as", "aka", "alias", "alternate_name"},

    # ── Litigation & court proceedings ───────────────────────────────
    {"filed_suit_against", "sued", "brought_action_against", "filed_lawsuit_against",
     "filed_claim_against", "commenced_litigation_against", "brought_case_against"},
    {"filed_in", "brought_in", "commenced_in", "filed_before",
     "litigated_in", "heard_in", "heard_by"},
    {"presided_over", "oversaw", "adjudicated", "heard_case"},
    {"ruled", "held", "decided", "found", "determined", "concluded"},
    {"ruled_unenforceable", "struck_down", "invalidated", "voided",
     "found_unenforceable", "declared_unenforceable"},
    {"ruled_in_favor_of", "found_for", "decided_for", "sided_with", "supported_party"},
    {"appealed_to", "brought_appeal_to", "sought_review_by", "appealed_before"},
    {"appealed_from", "on_appeal_from", "reviewed_decision_of"},
    {"upheld", "affirmed", "sustained", "confirmed_ruling"},
    {"vacated", "overturned", "reversed", "set_aside"},
    {"remanded", "sent_back", "returned_to_lower_court"},
    {"granted_certiorari_in", "agreed_to_hear", "accepted_review_of"},
    {"issued_injunction_in", "enjoined", "issued_restraining_order"},
    {"entered_judgment_against", "rendered_judgment_against", "issued_judgment_against"},
    {"denied", "rejected", "dismissed", "declined"},
    {"settled_for", "resolved_for", "agreed_to_pay", "paid_settlement_of"},
    {"intervened_in", "joined_as_intervenor", "entered_as_party"},

    # ── Representation & counsel ─────────────────────────────────────
    {"represented", "served_as_counsel_for", "acted_for", "defended",
     "counsel_for", "legal_counsel_for", "attorney_for"},
    {"advised", "counseled", "provided_legal_advice_to", "served_as_advisor_to"},
    {"retained_by", "engaged_by", "hired_by", "appointed_by"},
    {"drafted", "prepared", "authored", "wrote"},

    # ── Regulatory & enforcement ─────────────────────────────────────
    {"fined", "imposed_fine_on", "penalized", "sanctioned",
     "levied_penalty_on", "imposed_penalty_on", "imposed_civil_penalty_on"},
    {"investigated", "probed", "examined", "conducted_investigation_of",
     "launched_investigation_into", "investigating"},
    {"investigating_under", "enforcing", "acting_under",
     "proceeding_under", "bringing_action_under"},
    {"enacted_by", "passed_by", "adopted_by", "promulgated_by", "issued_by"},
    {"requires", "mandates", "obligates", "compels", "directs"},
    {"authorizes", "permits", "allows", "empowers", "enables"},
    {"prohibits", "bans", "forbids", "restricts", "bars"},
    {"enforced", "enforced_by", "administered_by", "regulated_by"},
    {"found_violation_by", "found_noncompliance_by", "cited_violation_by"},
    {"alleged_to_violate", "accused_of_violating", "charged_with_violating"},
    {"issued_wells_notice_to", "notified", "served_notice_on"},
    {"issued_prohibition_against", "barred", "prohibited", "banned"},

    # ── Corporate & M&A ─────────────────────────────────────────────
    {"acquiring", "acquired", "purchased", "bought", "took_over"},
    {"merged_with", "combined_with", "merged_into"},
    {"formed_joint_venture", "co_founded", "jointly_established",
     "co_created", "established_joint_venture"},
    {"incorporated_in", "organized_in", "formed_in", "registered_in",
     "chartered_in", "domiciled_in"},
    {"listed_on", "traded_on", "went_public_on", "ipo_on"},
    {"ceo_of", "chief_executive_of", "heads", "leads", "runs"},
    {"owns", "parent_of", "controls", "majority_owner_of"},
    {"divested_to", "sold_to", "transferred_to", "spun_off_to"},
    {"must_divest", "ordered_to_divest", "required_to_sell"},
    {"subject_to_approval_by", "requires_approval_from", "pending_approval_by",
     "must_be_approved_by", "conditional_on_approval_by"},
    {"sold_assets_to", "transferred_assets_to", "conveyed_to"},

    # ── Contract & agreement ─────────────────────────────────────────
    {"governed_by", "subject_to_laws_of", "under_law_of",
     "construed_under", "interpreted_under"},
    {"signed_agreement_with", "entered_agreement_with", "contracted_with",
     "executed_agreement_with"},
    {"provides_services_to", "contracted_to_serve", "engaged_to_provide_services"},
    {"indemnifies", "holds_harmless", "agrees_to_indemnify"},
    {"subject_to_arbitration_by", "arbitrated_by", "disputes_resolved_by"},
    {"has_provision", "contains_clause", "includes_provision"},
    {"liability_capped_at", "limited_liability_to", "maximum_liability_of"},
    {"insured_by", "covered_by", "insurance_provided_by"},
    {"granted_lease_to", "leased_to", "let_to"},
    {"leased_property_at", "occupies", "tenant_at"},
    {"purportedly_governed_by", "nominally_governed_by", "clause_designates"},

    # ── Intellectual property ────────────────────────────────────────
    {"granted", "issued", "awarded", "conferred"},
    {"assigned_to", "owned_by", "held_by", "patent_held_by"},
    {"licensed_from", "obtained_license_from", "licensed_by"},
    {"pays_royalty_to", "royalty_obligation_to", "owes_royalties_to"},
    {"infringed", "violated_patent", "misappropriated"},
    {"disputed_with", "in_dispute_with", "contested_by"},
    {"chaired", "led", "headed", "presided"},
    {"ordered_transfer_to", "domain_transferred_to", "awarded_domain_to"},

    # ── Employment & professional ────────────────────────────────────
    {"formerly_employed_by", "previously_at", "ex_employee_of",
     "former_employee_of", "worked_at"},
    {"member_of_court", "sits_on", "serves_on", "judge_of", "justice_of",
     "affiliated_with"},
    {"general_counsel_of", "chief_legal_officer_of", "in_house_counsel_for"},
    {"withdrew_from_representing", "recused_from", "stepped_down_from"},
    {"formerly_represented", "previously_represented", "prior_counsel_for"},
    {"compliance_monitor_for", "monitors_compliance_of", "oversees_compliance_of"},
    {"reports_to", "accountable_to", "answers_to"},

    # ── Legislation & regulation ─────────────────────────────────────
    {"proposed_by", "introduced_by", "sponsored_by", "authored_by"},
    {"amends", "modifies", "revises", "updates"},
    {"would_amend", "seeks_to_amend", "proposes_amendment_to"},
    {"endorsed", "backed", "approved_of", "supported_legislation"},
    {"opposed", "objected_to", "criticized", "voted_against"},
    {"claims_under", "brought_under", "invokes", "relies_on"},
    {"interprets", "construes", "applies", "addresses"},
    {"established_under", "created_by", "formed_under", "constituted_by"},
    {"administers", "oversees", "supervises", "regulates"},
    {"designated_authority_in", "supervisory_authority_in",
     "lead_authority_in", "regulator_in"},
    {"approved", "cleared", "authorized", "sanctioned_positively",
     "gave_approval_to"},

    # ── International & treaty ───────────────────────────────────────
    {"has_extradition_treaty_with", "extradition_agreement_with"},
    {"has_treaty_with", "party_to_treaty_with", "signatory_with"},
    {"approves_request", "consents_to", "signs_off_on"},
    {"reviews", "examines", "scrutinizes", "considers"},
    {"nationalized", "expropriated", "seized", "confiscated"},
    {"challenged_at", "sought_annulment_at", "sought_review_at"},
    {"declined_to_annul", "refused_annulment", "maintained_award"},
    {"awarded_compensation_to", "ordered_payment_to", "granted_damages_to"},
    {"seated_in", "located_in_city", "venue_in", "situs_in"},

    # ── Amicus, class action, whistleblower ──────────────────────────
    {"filed_amicus_in", "submitted_brief_in", "intervened_as_amicus_in"},
    {"supported", "backed_position_of", "aligned_with"},
    {"alleged_to_mislead", "accused_of_misleading", "charged_with_misleading"},
    {"contributed_to", "paid_into", "funded"},
    {"initially_opposed", "originally_blocked", "first_rejected"},

    # ── Liability & compliance ───────────────────────────────────────
    {"jointly_liable_with", "shares_liability_with", "co_liable_with",
     "joint_and_several_liability_with"},
    {"co_enforcing_with", "jointly_enforcing_with", "co_regulating_with"},
    {"must_remediate", "ordered_to_clean_up", "required_to_remediate"},
    {"liable_for", "responsible_for", "bears_liability_for"},
    {"engaged_in", "participated_in", "committed", "carried_out"},
    {"lessened_competition_in", "reduced_competition_in",
     "harmed_competition_in", "anticompetitive_in"},
    {"processed_transactions_via", "routed_through", "used_as_correspondent"},
    {"entered_dpa_with", "deferred_prosecution_with",
     "entered_deferred_prosecution_agreement_with"},
    {"conducted_assessment_for", "assessed", "evaluated_for"},
    {"uses", "utilizes", "employs", "relies_on_service_of"},

    # ── Procedural ───────────────────────────────────────────────────
    {"filed_under", "commenced_under", "petitioned_under"},
    {"provided_financing_to", "financed", "lent_to", "dip_financed"},
    {"confirmed", "approved_plan", "ratified"},
    {"negotiated", "brokered", "mediated"},
    {"cited", "referenced", "relied_on", "invoked_precedent_of"},
    {"decided_by", "adjudicated_by", "resolved_by", "determined_by"},
    {"authored_panel_decision_in", "wrote_opinion_in", "penned_decision_in"},
    {"applied", "used", "relied_on_law_of"},
    {"favored", "preferred", "gave_preferential_treatment_to"},
    {"competed_with", "rival_of", "competes_with", "competitor_of"},
    {"founded", "created", "established", "started"},
    {"grants_right_to", "entitles_to", "provides_right_of", "confers_right_to"},
    {"protects", "safeguards", "shields", "preserves"},
    {"failed_to_disclose", "omitted", "withheld", "concealed"},
    {"unenforceable_under", "void_under", "invalid_under", "prohibited_by"},
]

# Build a lookup: normalized predicate -> canonical (first in group)
_PREDICATE_CANON = {}
for group in PREDICATE_SYNONYMS:
    canonical = sorted(group)[0]  # alphabetically first as canonical
    for pred in group:
        _PREDICATE_CANON[pred] = canonical


# Auxiliary verb prefixes that models prepend to predicates.
# Stripped during canonicalization so "is_part_of" matches "part_of", etc.
_AUX_PREFIXES = [
    "has_been_", "have_been_", "had_been_",
    "was_", "were_", "is_", "are_",
    "has_", "have_", "had_",
]


def _strip_aux_prefix(pred: str) -> str:
    """Remove common auxiliary verb prefixes from a predicate."""
    for prefix in _AUX_PREFIXES:
        if pred.startswith(prefix) and len(pred) > len(prefix):
            return pred[len(prefix):]
    return pred


def _canonicalize_predicate(pred: str) -> str:
    """Map a predicate to its canonical synonym form.

    Tries the raw normalized form first, then strips auxiliary verb
    prefixes (e.g. "is_part_of" → "part_of") before looking up again.
    """
    normalized = pred.lower().strip().replace("-", "_").replace(" ", "_")
    if normalized in _PREDICATE_CANON:
        return _PREDICATE_CANON[normalized]
    # Try after stripping auxiliary prefix
    stripped = _strip_aux_prefix(normalized)
    return _PREDICATE_CANON.get(stripped, normalized)


@dataclass
class SampleMetrics:
    """Metrics for a single (sample, model, strategy) evaluation."""
    sample_id: str
    model: str
    strategy: str
    json_valid: bool = False
    schema_valid: bool = False
    entity_precision: float = 0.0
    entity_recall: float = 0.0
    entity_f1: float = 0.0
    triple_precision: float = 0.0
    triple_recall: float = 0.0
    triple_f1: float = 0.0
    hallucination_rate: float = 0.0
    latency_seconds: float = 0.0
    num_extracted_entities: int = 0
    num_extracted_triples: int = 0
    num_gold_entities: int = 0
    num_gold_triples: int = 0


@dataclass
class AggregateMetrics:
    """Aggregated metrics across multiple samples."""
    model: str
    strategy: str
    num_samples: int = 0
    json_validity_rate: float = 0.0
    schema_conformance_rate: float = 0.0
    avg_entity_precision: float = 0.0
    avg_entity_recall: float = 0.0
    avg_entity_f1: float = 0.0
    avg_triple_precision: float = 0.0
    avg_triple_recall: float = 0.0
    avg_triple_f1: float = 0.0
    avg_hallucination_rate: float = 0.0
    avg_latency: float = 0.0
    median_latency: float = 0.0
    # By complexity
    by_complexity: Dict[str, dict] = field(default_factory=dict)


def fuzzy_entity_match(extracted: str, gold: str,
                       allow_substring: bool = False) -> bool:
    """Check if two entity names are a fuzzy match.

    Args:
        allow_substring: If True, also accept when the gold entity appears
            as a substring in the extracted string (handles verbose objects
            like "Jennifer Doudna at UC Berkeley" matching gold "Jennifer Doudna").
    """
    e_lower = extracted.lower().strip()
    g_lower = gold.lower().strip()
    # Exact match first
    if e_lower == g_lower:
        return True
    # Token sort ratio handles word reordering
    score = fuzz.token_sort_ratio(e_lower, g_lower)
    if score >= ENTITY_MATCH_THRESHOLD:
        return True
    # Substring containment: gold entity fully contained in extracted string
    if allow_substring and len(g_lower) >= 3 and g_lower in e_lower:
        return True
    return False


def fuzzy_predicate_match(extracted: str, gold: str) -> bool:
    """
    Check if two predicates are a match using:
      1. Exact match after normalization
      2. Aux-prefix stripping (e.g., is_part_of → part_of)
      3. Synonym canonicalization (e.g., was_born_in == born_in)
      4. Fuzzy string matching as fallback (on stripped forms)
    """
    e = extracted.lower().strip().replace("-", "_").replace(" ", "_")
    g = gold.lower().strip().replace("-", "_").replace(" ", "_")
    # Direct match
    if e == g:
        return True
    # Also try with aux prefixes stripped
    es = _strip_aux_prefix(e)
    gs = _strip_aux_prefix(g)
    if es == gs:
        return True
    # Synonym match — both map to the same canonical form
    ce = _canonicalize_predicate(e)
    cg = _canonicalize_predicate(g)
    if ce == cg:
        return True
    # Fuzzy fallback for predicates not in the synonym table
    # Use stripped forms so "is_located_on_the_border_between" can fuzzy-match
    score = fuzz.token_sort_ratio(es, gs)
    return score >= PREDICATE_MATCH_THRESHOLD


def match_entities(
    extracted_entities: List[Dict[str, str]],
    gold_entities: List[str],
) -> Tuple[Set[int], Set[int]]:
    """
    Match extracted entities against gold entities.
    Returns (matched_extracted_indices, matched_gold_indices).
    """
    extracted_names = [e.get("name", "") for e in extracted_entities]
    matched_ext = set()
    matched_gold = set()

    for gi, gold in enumerate(gold_entities):
        best_score = 0
        best_ei = -1
        for ei, ext in enumerate(extracted_names):
            if ei in matched_ext:
                continue
            if fuzzy_entity_match(ext, gold):
                score = fuzz.token_sort_ratio(ext.lower(), gold.lower())
                if score > best_score:
                    best_score = score
                    best_ei = ei
        if best_ei >= 0:
            matched_ext.add(best_ei)
            matched_gold.add(gi)

    return matched_ext, matched_gold


def match_triples(
    extracted_triples: List[Dict[str, str]],
    gold_triples: List[Tuple[str, str, str]],
) -> Tuple[Set[int], Set[int]]:
    """
    Match extracted triples against gold triples using fuzzy matching
    on subject, predicate, and object independently.

    Uses allow_substring=True for subject/object so that verbose model
    outputs like "Jennifer Doudna at UC Berkeley" can match the gold
    entity "Jennifer Doudna".

    Returns (matched_extracted_indices, matched_gold_indices).
    """
    matched_ext = set()
    matched_gold = set()

    for gi, (gs, gp, go) in enumerate(gold_triples):
        for ei, ext in enumerate(extracted_triples):
            if ei in matched_ext:
                continue
            es = ext.get("subject", "")
            ep = ext.get("predicate", "")
            eo = ext.get("object", "")

            if (
                fuzzy_entity_match(es, gs, allow_substring=True)
                and fuzzy_predicate_match(ep, gp)
                and fuzzy_entity_match(eo, go, allow_substring=True)
            ):
                matched_ext.add(ei)
                matched_gold.add(gi)
                break

    return matched_ext, matched_gold


def compute_prf(matched_predicted: int, total_predicted: int, total_gold: int):
    """Compute precision, recall, F1."""
    precision = matched_predicted / total_predicted if total_predicted > 0 else 0.0
    recall = matched_predicted / total_gold if total_gold > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def check_grounding(text: str, entity_name: str) -> bool:
    """
    Check if an entity is grounded in the source text.
    Uses a relaxed substring check.
    """
    text_lower = text.lower()
    name_lower = entity_name.lower().strip()

    # Direct substring
    if name_lower in text_lower:
        return True

    # Check individual words (at least 60% should appear)
    words = [w for w in name_lower.split() if len(w) > 2]
    if not words:
        return True  # very short names get a pass
    found = sum(1 for w in words if w in text_lower)
    return found / len(words) >= 0.6


def evaluate_sample(
    result: ExtractionResult, sample: Sample
) -> SampleMetrics:
    """Evaluate a single extraction result against its gold standard."""
    metrics = SampleMetrics(
        sample_id=sample.id,
        model=result.model,
        strategy=result.strategy,
        json_valid=result.json_valid,
        schema_valid=result.schema_valid,
        latency_seconds=result.latency_seconds,
        num_gold_entities=len(sample.gold_entities),
        num_gold_triples=len(sample.gold_triples),
    )

    # Edge case: passage with no gold entities/triples
    if not sample.gold_entities and not sample.gold_triples:
        if result.schema_valid:
            # Perfect score if model correctly returns empty
            num_ext_ent = len(result.entities)
            num_ext_tri = len(result.triples)
            metrics.num_extracted_entities = num_ext_ent
            metrics.num_extracted_triples = num_ext_tri
            metrics.entity_precision = 1.0 if num_ext_ent == 0 else 0.0
            metrics.entity_recall = 1.0  # nothing to recall
            metrics.entity_f1 = 1.0 if num_ext_ent == 0 else 0.0
            metrics.triple_precision = 1.0 if num_ext_tri == 0 else 0.0
            metrics.triple_recall = 1.0
            metrics.triple_f1 = 1.0 if num_ext_tri == 0 else 0.0
            metrics.hallucination_rate = 1.0 if (num_ext_ent + num_ext_tri) > 0 else 0.0
        return metrics

    if not result.schema_valid:
        # Can't evaluate extraction quality without valid schema
        return metrics

    metrics.num_extracted_entities = len(result.entities)
    metrics.num_extracted_triples = len(result.triples)

    # Entity matching
    matched_ext_ent, matched_gold_ent = match_entities(
        result.entities, sample.gold_entities
    )
    ent_p, ent_r, ent_f1 = compute_prf(
        len(matched_ext_ent), len(result.entities), len(sample.gold_entities)
    )
    metrics.entity_precision = ent_p
    metrics.entity_recall = ent_r
    metrics.entity_f1 = ent_f1

    # Triple matching
    matched_ext_tri, matched_gold_tri = match_triples(
        result.triples, sample.gold_triples
    )
    tri_p, tri_r, tri_f1 = compute_prf(
        len(matched_ext_tri), len(result.triples), len(sample.gold_triples)
    )
    metrics.triple_precision = tri_p
    metrics.triple_recall = tri_r
    metrics.triple_f1 = tri_f1

    # Hallucination rate: entities not grounded in text
    ungrounded = 0
    total_check = len(result.entities)
    for ent in result.entities:
        name = ent.get("name", "")
        if not check_grounding(sample.text, name):
            ungrounded += 1
    metrics.hallucination_rate = ungrounded / total_check if total_check > 0 else 0.0

    return metrics


def aggregate_metrics(
    sample_metrics: List[SampleMetrics],
    model: str,
    strategy: str,
) -> AggregateMetrics:
    """Aggregate per-sample metrics into summary statistics."""
    relevant = [
        m for m in sample_metrics if m.model == model and m.strategy == strategy
    ]

    agg = AggregateMetrics(model=model, strategy=strategy, num_samples=len(relevant))
    if not relevant:
        return agg

    agg.json_validity_rate = sum(1 for m in relevant if m.json_valid) / len(relevant)
    agg.schema_conformance_rate = sum(1 for m in relevant if m.schema_valid) / len(
        relevant
    )

    # Only average over schema-valid results for quality metrics
    valid = [m for m in relevant if m.schema_valid]
    if valid:
        agg.avg_entity_precision = sum(m.entity_precision for m in valid) / len(valid)
        agg.avg_entity_recall = sum(m.entity_recall for m in valid) / len(valid)
        agg.avg_entity_f1 = sum(m.entity_f1 for m in valid) / len(valid)
        agg.avg_triple_precision = sum(m.triple_precision for m in valid) / len(valid)
        agg.avg_triple_recall = sum(m.triple_recall for m in valid) / len(valid)
        agg.avg_triple_f1 = sum(m.triple_f1 for m in valid) / len(valid)
        agg.avg_hallucination_rate = sum(m.hallucination_rate for m in valid) / len(
            valid
        )

    latencies = sorted([m.latency_seconds for m in relevant if m.latency_seconds > 0])
    if latencies:
        agg.avg_latency = sum(latencies) / len(latencies)
        agg.median_latency = latencies[len(latencies) // 2]

    # By complexity
    for complexity in ["simple", "moderate", "complex"]:
        cx = [m for m in valid if _get_complexity(m.sample_id) == complexity]
        if cx:
            agg.by_complexity[complexity] = {
                "count": len(cx),
                "avg_entity_f1": sum(m.entity_f1 for m in cx) / len(cx),
                "avg_triple_f1": sum(m.triple_f1 for m in cx) / len(cx),
                "avg_hallucination_rate": sum(m.hallucination_rate for m in cx)
                / len(cx),
            }

    return agg


def _get_complexity(sample_id: str) -> str:
    """Infer complexity from sample ID prefix."""
    if sample_id.startswith("simple"):
        return "simple"
    elif sample_id.startswith("moderate"):
        return "moderate"
    elif sample_id.startswith("complex"):
        return "complex"
    elif sample_id.startswith("edge"):
        # Map edge cases by number
        return "simple"  # conservative default
    return "unknown"
