"""Post-hoc interaction explanation methods and comparison baselines."""
from explanations.cosrec import CoSRecContext, explain_cosrec
from explanations.embedding_similarity import explain_embedding_similarity
from explanations.gnn_explainer import GNNExplainerContext, explain_gnn_explainer
from explanations.gradient_saliency import GradientSaliencyContext, explain_gradient_saliency
from explanations.leave_one_out import (
    UserPerturbationCache,
    build_user_perturbation_cache,
    evaluate_joint_removal,
    explain_counterfactual_search,
    explain_recommendation,
    explain_recommendation_details,
    explain_recommendation_from_cache,
    format_explanation,
)
from explanations.random_baseline import explain_random
from explanations.score_terms import ScoreTermsCache, explain_score_terms

__all__ = [
    "CoSRecContext",
    "GNNExplainerContext",
    "GradientSaliencyContext",
    "ScoreTermsCache",
    "UserPerturbationCache",
    "build_user_perturbation_cache",
    "evaluate_joint_removal",
    "explain_cosrec",
    "explain_counterfactual_search",
    "explain_embedding_similarity",
    "explain_gnn_explainer",
    "explain_gradient_saliency",
    "explain_random",
    "explain_recommendation",
    "explain_recommendation_details",
    "explain_recommendation_from_cache",
    "explain_score_terms",
    "format_explanation",
]
