"""Classify whether an event occurs in a single video clip using the full multi-modal pipeline."""
import logging
import os
from pathlib import Path

import cv2
import numpy as np

from src.data_models import Segment
from src.embedding_generator import EmbeddingGenerator
from src.gemini_flash_reranker import GeminiFlashReranker
from src.multimodal_retrieval_engine import MultiModalRetrievalEngine
from src.segment_enricher import SegmentEnricher

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS = {
    'visual': 0.4,
    'trajectory': 0.3,
    'events': 0.2,
    'metadata': 0.1,
}


def classify_clip(
    clip_path: str | Path,
    query: str,
    model: str = "gemini-2.0-flash",
    threshold: float = 7.0,
    google_api_key: str | None = None,
    openai_api_key: str | None = None,
    weights: dict | None = None,
) -> dict:
    """
    Classify whether an event occurs in a video clip using the full multi-modal
    pipeline: CLIP visual embeddings, GPT-4V metadata enrichment, trajectory
    embeddings, multi-modal score fusion, and Gemini reranking.

    Args:
        clip_path: Path to the video clip file.
        query: Natural language description of the event to detect.
        model: Gemini model to use for reranking.
        threshold: Gemini score >= this value means the event occurred (0-10).
        google_api_key: Google AI API key. Falls back to GOOGLE_API_KEY env var.
        openai_api_key: OpenAI API key. Falls back to OPENAI_API_KEY env var.
        weights: Fusion weights override (keys: visual, trajectory, events, metadata).

    Returns:
        {
            "match": bool,              # True if Gemini score >= threshold
            "score": float,             # 0-10 Gemini reranker score (final arbiter)
            "explanation": str,         # Gemini's reasoning
            "fusion_score": float,      # 0-1 weighted combination from multi-modal fusion
            "breakdown": {
                "visual_score": float,      # CLIP cosine similarity (clip vs query)
                "trajectory_score": float,  # CLIP cosine similarity (motion desc vs motion query)
                "events_score": float,      # Max matching event probability (0-1)
                "metadata_score": float,    # Zone/speed match score (0-1)
            },
            "metadata": { ... },        # Full SegmentMetadata dict from GPT-4V
        }
    """
    # --- Validate inputs ---
    clip_path = Path(clip_path)
    if not clip_path.exists():
        raise FileNotFoundError(f"Clip not found: {clip_path}")

    if google_api_key is None:
        google_api_key = os.environ.get("GOOGLE_API_KEY")
        if not google_api_key:
            raise ValueError(
                "No Google API key provided. Pass google_api_key or set GOOGLE_API_KEY env var."
            )

    if openai_api_key is None:
        openai_api_key = os.environ.get("OPENAI_API_KEY")
        if not openai_api_key:
            raise ValueError(
                "No OpenAI API key provided. Pass openai_api_key or set OPENAI_API_KEY env var."
            )

    fusion_weights = weights if weights else DEFAULT_WEIGHTS
    total = sum(fusion_weights.values())
    fusion_weights = {k: v / total for k, v in fusion_weights.items()}

    # --- Get clip duration via OpenCV ---
    cap = cv2.VideoCapture(str(clip_path))
    try:
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = frame_count / fps if fps > 0 else 0.0
    finally:
        cap.release()

    # --- Stage 1-2: CLIP visual + text embeddings → visual_score ---
    logger.info("Loading CLIP model...")
    emb_gen = EmbeddingGenerator()

    logger.info("Computing CLIP visual embedding of clip...")
    clip_emb = emb_gen.encode_video_clip(clip_path)

    logger.info("Computing CLIP text embedding of query...")
    query_emb = emb_gen.encode_text(query)

    visual_score = float(np.dot(clip_emb, query_emb))

    # --- Stage 3: GPT-4V enrichment → SegmentMetadata ---
    logger.info("Running GPT-4V metadata enrichment...")
    enricher = SegmentEnricher(api_key=openai_api_key)
    metadata = enricher.enrich_segment(clip_path)
    metadata_dict = metadata.to_dict()

    # --- Stage 4-5: Trajectory embeddings → trajectory_score ---
    # Parse query into components (reuse engine's parsing logic without Faiss)
    _engine = object.__new__(MultiModalRetrievalEngine)
    query_components = _engine._parse_query(query)

    logger.info("Computing trajectory embeddings...")
    traj_emb = emb_gen.encode_text(metadata.player_movements)
    motion_emb = emb_gen.encode_text(query_components['motion_query'])
    trajectory_score = float(np.dot(traj_emb, motion_emb))

    # --- Stage 6-7: Event + metadata scoring ---
    # Build a Segment with enriched metadata structured as the engine expects
    segment = Segment(
        game_id="clip",
        possession_id=0,
        segment_id="clip",
        start=0.0,
        end=duration,
        duration=duration,
        metadata={
            'weak_events': {
                'possible_screen': metadata.possible_screen,
                'possible_drive': metadata.possible_drive,
                'possible_shot': metadata.possible_shot,
                'possible_pass': metadata.possible_pass,
                'possible_rebound': metadata.possible_rebound,
                'possible_steal': metadata.possible_steal,
                'possible_block': metadata.possible_block,
                'possible_cut': metadata.possible_cut,
                'possible_post_up': metadata.possible_post_up,
                'possible_pick_and_roll': metadata.possible_pick_and_roll,
                'possible_fast_break': metadata.possible_fast_break,
                'possible_defensive_rotation': metadata.possible_defensive_rotation,
                'possible_assist': metadata.possible_assist,
                'possible_turnover': metadata.possible_turnover,
                'possible_dribble_move': metadata.possible_dribble_move,
            },
            'court_semantics': {
                'ball_zone': metadata.ball_zone,
                'primary_zone': metadata.primary_zone,
                'paint_occupied': metadata.paint_occupied,
            },
            'derived': {
                'ball_speed_estimate': metadata.ball_speed_estimate,
                'player_ball_proximity': metadata.player_ball_proximity,
                'offensive_spacing': metadata.offensive_spacing,
                'screen_angle_est': metadata.screen_angle_est,
            },
        },
    )

    events_score = _engine._score_events(segment, query_components['event_hints'])
    metadata_score = _engine._score_metadata(segment, query_components['metadata_filters'])

    # --- Stage 8: Weighted fusion ---
    fusion_score = (
        fusion_weights['visual'] * visual_score
        + fusion_weights['trajectory'] * trajectory_score
        + fusion_weights['events'] * events_score
        + fusion_weights['metadata'] * metadata_score
    )

    logger.info(
        f"Fusion score: {fusion_score:.4f} "
        f"(visual={visual_score:.4f}, trajectory={trajectory_score:.4f}, "
        f"events={events_score:.4f}, metadata={metadata_score:.4f})"
    )

    # --- Stage 9: Gemini reranking ---
    logger.info("Running Gemini reranking...")
    reranker = GeminiFlashReranker(api_key=google_api_key, model=model)
    result = reranker._score_relevance(query, clip_path, segment)

    logger.info(
        f"Gemini score: {result.relevance_score:.1f}/10 — {result.explanation}"
    )

    return {
        "match": result.relevance_score >= threshold,
        "score": result.relevance_score,
        "explanation": result.explanation,
        "fusion_score": float(fusion_score),
        "breakdown": {
            "visual_score": visual_score,
            "trajectory_score": trajectory_score,
            "events_score": events_score,
            "metadata_score": metadata_score,
        },
        "metadata": metadata_dict,
    }
