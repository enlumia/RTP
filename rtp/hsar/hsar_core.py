"""Model-independent mechanism shared by HSAR architecture adapters.

This module contains only the parts of HSAR that must not vary with the
backbone or benchmark: locator-phrase extraction, entity-token selection,
map normalization/fusion, and connected-component crop proposals.  A model
adapter is responsible only for exposing text-to-image attention and hidden
states on its native visual-token grid.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import label, regionprops


# Attention is smoothed before fusion; the main presets keep the semantic
# channel unsmoothed so it can recover small regions missed by attention.
ALGORITHM_VERSION = "hsar_v3_unsmoothed_semantic_round"
ENTITY_PARSER_VERSION = "locator_parser_v3_recover_truncated_open_tags"
ENTITY_SEARCH_PREFIX = "Search the following entity in the image: "
DEFAULT_COMPONENT_LIMIT = 100
PREFIX_NOISE_TOKEN_COUNT = 8
PROMPT_TRAILER_TOKEN_COUNT = 4


# This is the released locator prompt used by both current Qwen2.5 and Qwen3
# HSAR entry points.  It deliberately sees the question stem, never choices.
LOCATOR_ENTITY_PROMPT = """
You are a dataset-agnostic entity phrase extractor for visual localization. Read ONLY the question text below and output the visual referent phrase(s) that must be localized before a second-stage vision-language model can answer.

Goal:
- Extract the answer-bearing visual referent: the object, object part, person, region, mark, text, or compared objects that the question is about.
- The output should be precise enough to find the intended instance in an image, but it should not include candidate answers or properties that the second-stage model must infer after localization.

General rules:
1. Never use answer choices. If the input question text itself contains alternatives, discard alternatives when they are candidate answers rather than localization clues.
2. Keep modifiers that identify the target instance: color, size, material, owner, compound noun modifiers, body parts, clothing, accessories, local context, and phrases such as "with ...", "in ...", "on ...", "holding ...", "wearing ...".
3. Remove the attribute being asked for when it is the unknown answer: color, material, pose, breed, species/kind/type, number/count, shape, text content, brand/name, direction, distance/depth order, action/state, etc.
4. Preserve natural phrase order. Prefer "yellow backpack", "woman's scarf", "person in orange", "red car". Do not rewrite into artificial forms such as "backpack with yellow color".
5. If a question compares or relates multiple visual referents, output each referent separately and remove only the comparison/relation words.
6. If the question asks for content printed/written/displayed/on an object, localize the answer-bearing mark/text/number/logo/character with its support object as context, for example "text on sign" or "number on jersey".
7. If the question asks about an object part or possession, localize the part/possession phrase, for example "woman's scarf", "bottle cap", "body of bucket", "kid's hair".

Common question patterns:
- "What is the color/material/pose/breed/shape of X?" -> output X only.
- "What kind/type of object/animal/person is in/on/near Y?" -> output "object/animal/person in/on/near Y".
- "Is the color/material of X A or B?" -> output X only.
- "Is X red or white?", "Does X have two or three colors?" -> output X only.
- "Does the kid have curly hair or straight hair?" -> output "kid's hair".
- "How many X are in/on/near Y?" -> output "X in/on/near Y".
- "What text/logo/number/character is on X?" -> output "text/logo/number/character on X".
- "Is X left/right/above/below/behind/in front of Y?" -> output X, Y.
- "Which is closer/farther/larger/smaller, X or Y?" -> output X, Y.

Examples:
Question: What is the material of the glove?
<FINAL_OUTPUT>glove</FINAL_OUTPUT>

Question: What is the color of the woman's scarf?
<FINAL_OUTPUT>woman's scarf</FINAL_OUTPUT>

Question: What is the color of the plastic stool?
<FINAL_OUTPUT>plastic stool</FINAL_OUTPUT>

Question: What is the color of the body of the bucket?
<FINAL_OUTPUT>body of bucket</FINAL_OUTPUT>

Question: What is the pose of the woman with yellow backpack?
<FINAL_OUTPUT>woman with yellow backpack</FINAL_OUTPUT>

Question: Is the color of the motorcycle orange or green?
<FINAL_OUTPUT>motorcycle</FINAL_OUTPUT>

Question: Is the flag red or white?
<FINAL_OUTPUT>flag</FINAL_OUTPUT>

Question: Is the flag blue and yellow or red and yellow?
<FINAL_OUTPUT>flag</FINAL_OUTPUT>

Question: Does the flag have two or three colors?
<FINAL_OUTPUT>flag</FINAL_OUTPUT>

Question: Does the kid have curly hair or straight hair?
<FINAL_OUTPUT>kid's hair</FINAL_OUTPUT>

Question: How many people are in the oil painting?
<FINAL_OUTPUT>people in oil painting</FINAL_OUTPUT>

Question: What kind of animal is on the blue sail?
<FINAL_OUTPUT>animal on blue sail</FINAL_OUTPUT>

Question: What number is on the player's jersey?
<FINAL_OUTPUT>number on player's jersey</FINAL_OUTPUT>

Question: What is written on the sign held by the man?
<FINAL_OUTPUT>text on sign held by man</FINAL_OUTPUT>

Question: Is the red car on the left or right side of the police car?
<FINAL_OUTPUT>red car, police car</FINAL_OUTPUT>

Question: Is the person with white trousers on the left or right side of the person in blue?
<FINAL_OUTPUT>person with white trousers, person in blue</FINAL_OUTPUT>

Question: Which one is closer to the camera, the black vehicle or the silver vehicle?
<FINAL_OUTPUT>black vehicle, silver vehicle</FINAL_OUTPUT>

Output rules:
1. Output only one line enclosed by <FINAL_OUTPUT> and </FINAL_OUTPUT>.
2. Separate multiple entities with ", ".
3. Use lowercase.
4. Remove only leading articles (a, an, the). Do not remove possessives or useful prepositions inside a phrase.
5. Never output generic standalone words like "color", "material", "pose", "left", "right", "side", or "choice".

Question: {input_text}
"""


ENTITY_ATTENTION_STOPWORDS = {
    "",
    "a",
    "an",
    "the",
    "of",
    "with",
    "in",
    "on",
    "at",
    "to",
    "from",
    "by",
    "for",
    "and",
    "or",
    "is",
    "are",
    "search",
    "following",
    "entity",
    "entities",
    "image",
    "images",
    "user",
    "assistant",
    "system",
    "color",
    "material",
    "pose",
    "side",
    "left",
    "right",
    "above",
    "below",
    "choice",
    "choices",
}


def question_without_choices(question: object) -> str:
    """Return exactly the choice-free locator input used by current HSAR."""
    lines = []
    for line in str(question or "").splitlines():
        value = line.strip()
        if not value:
            continue
        if value.lower().startswith("answer with") or re.match(r"^\([A-Z]\)\s*", value):
            break
        lines.append(value)
    return " ".join(lines).strip()


def parse_entity_list(value: object) -> list[str]:
    """Parse the locator's tagged, comma-separated visual-role list."""
    text = str(value or "").strip()
    if "<FINAL_OUTPUT>" in text:
        text = text.split("<FINAL_OUTPUT>", 1)[-1].split("</FINAL_OUTPUT>", 1)[0]
    elif text.startswith("<"):
        # Greedy decoding can emit the opening delimiter but truncate its tag
        # name, e.g. ``<motorcycle, street</FINAL_OUTPUT>``.  That leading
        # delimiter is markup, not part of the first role.  Remove precisely
        # one delimiter here; splitting on every ``<`` would instead erase the
        # first role altogether.
        text = text[1:]
    entities = []
    seen = set()
    for item in text.split(","):
        # Some otherwise correct locator generations end with a truncated or
        # malformed closing tag (for example ``dustpan</FINAL_OUTPUT`` or
        # ``suv car</suv car``).  Markup is outside the visual-role grammar,
        # so remove a closing-tag fragment while retaining the role before it.
        entity = item.split("</", 1)[0].strip(" \n\t,;:.<>")
        if entity and entity not in seen:
            entities.append(entity)
            seen.add(entity)
    return entities


def is_entity_attention_token(value: object) -> bool:
    """The identical content-token predicate used by Qwen2.5 and Qwen3."""
    text = str(value or "").strip().lower()
    normalized = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", text)
    return bool(normalized) and normalized not in ENTITY_ATTENTION_STOPWORDS and any(
        character.isalnum() for character in normalized
    )


def select_entity_token_indices(
    indices: Iterable[int],
    token_text: Callable[[int], str],
    token_selection: str = "all",
) -> list[int]:
    """Select entity-bearing tokens from the adapter's purified token domain."""
    available = sorted(int(index) for index in indices)
    selected = [index for index in available if is_entity_attention_token(token_text(index))]
    if not selected:
        selected = available
    if token_selection == "last":
        return selected[-1:]
    if token_selection == "lastword":
        groups: list[list[int]] = []
        current: list[int] = []
        for index in selected:
            value = token_text(index)
            if current and value.startswith((" ", "\n", "\t")):
                groups.append(current)
                current = []
            current.append(index)
        if current:
            groups.append(current)
        return groups[-1] if groups else selected
    if token_selection != "all":
        raise ValueError(f"Unknown HSAR entity-token selection: {token_selection}")
    return selected


def normalize_map(values: object) -> np.ndarray | None:
    """Min-max normalize one evidence map, matching the Qwen HSAR utilities."""
    if values is None:
        return None
    output = np.asarray(values, dtype=np.float32)
    if output.ndim == 3 and output.shape[0] == 1:
        output = output[0]
    if not output.size:
        return output
    # Constant maps become zero maps, including a constant positive input.
    output = output - float(output.min())
    maximum = float(output.max())
    return output / maximum if maximum > 0.0 else output


def prompt_token_domains(start: int, end: int) -> tuple[list[int], list[int]]:
    """Return the exact Qwen HSAR prefix-noise and content-token domains.

    Both released Qwen adapters discard the final four chat-template tokens,
    then use the first eight remaining positions as the prefix-noise witness.
    The rule is positional by design; token-id filtering would silently change
    which word is treated as the searched entity.
    """
    start = int(start)
    content_end = max(start, int(end) - PROMPT_TRAILER_TOKEN_COUNT)
    split = min(content_end, start + PREFIX_NOISE_TOKEN_COUNT)
    return list(range(start, split)), list(range(split, content_end))


def scale_match_semantic_map(values: object | None, sigma: float) -> np.ndarray | None:
    """Put hidden semantic evidence on the routed-attention spatial scale."""
    semantic = normalize_map(values)
    if semantic is None or not semantic.size:
        return semantic
    if float(sigma) > 0.0:
        semantic = normalize_map(gaussian_filter(semantic, sigma=float(sigma)))
    return semantic


def softmax_quality_weights(values: Sequence[float], temperature: float = 4.0) -> np.ndarray:
    """Turn hidden-layer selectivities into the released HSAR layer weights."""
    output = np.asarray(values, dtype=np.float32)
    if not output.size:
        return output
    output = output * float(temperature)
    output -= float(output.max())
    weights = np.exp(output)
    total = float(weights.sum())
    return weights / total if total > 0.0 else np.full_like(weights, 1.0 / len(weights))


def fuse_token_maps(token_maps: Sequence[object]) -> np.ndarray | None:
    """Mean-fuse individually normalized content-token attention maps."""
    maps = [normalize_map(values) for values in token_maps]
    maps = [values for values in maps if values is not None and values.size and float(values.max()) > 0.0]
    if not maps:
        return None
    return normalize_map(np.stack(maps, axis=0).mean(axis=0))


def semantic_residual_fusion(
    attention: object,
    semantic: object | None,
    residual_strength: float,
) -> np.ndarray:
    """Fuse routed evidence with the semantic evidence attention did not explain.

    F = Norm(A + lambda * S * (1 - A)).
    """
    routed = normalize_map(attention)
    if routed is None:
        raise ValueError("HSAR semantic residual fusion requires an attention map")
    meaning = normalize_map(semantic)
    if meaning is None:
        return routed
    return normalize_map(routed + float(residual_strength) * meaning * (1.0 - routed))


HSAR_VARIANTS = (
    "attention_only",
    "hidden_state_only",
    "direct_addition",
    "full_hsar",
)


def select_hsar_variant(
    attention: object,
    semantic: object | None,
    residual_strength: float,
    variant: str = "full_hsar",
) -> np.ndarray:
    """Return a candidate map for one frozen HSAR mechanism ablation.

    The four options differ only in the evidence-fusion rule.  They retain the
    same entity parser, token domain, attention purification, connected-
    component rule, and downstream PSP procedure.  ``full_hsar`` is the
    released method; the remaining options are used exclusively by the
    reportable stage-one ablation and sensitivity entry points.
    """
    routed = normalize_map(attention)
    meaning = normalize_map(semantic)
    if routed is None:
        raise ValueError("HSAR requires a non-empty purified attention map")
    if variant == "attention_only":
        return routed
    if meaning is None:
        # A white-box adapter must expose semantic evidence for every variant
        # that uses it.  Failing explicitly avoids silently changing an
        # ablation into attention-only localization.
        raise ValueError(f"HSAR variant {variant!r} requires a semantic map")
    if variant == "hidden_state_only":
        return meaning
    if variant == "direct_addition":
        return normalize_map(routed + float(residual_strength) * meaning)
    if variant == "full_hsar":
        return semantic_residual_fusion(routed, meaning, residual_strength)
    raise ValueError(f"Unknown HSAR variant: {variant!r}")


def component_boxes(
    score_map: object,
    threshold: float,
    top_n: int = DEFAULT_COMPONENT_LIMIT,
) -> tuple[list[list[int]], int]:
    """Return mass-ranked 8-connected boxes and the pre-truncation count.

    Boxes are [x0, y0, x1, y1] in map cells, with exclusive upper bounds.
    Adapters convert these bounds to original-image pixels before rendering.
    """
    values = np.asarray(score_map, dtype=np.float32)
    foreground = values >= float(threshold)
    if not np.any(foreground):
        return [], 0
    components = label(foreground, connectivity=2)
    scored = []
    for region in regionprops(components):
        mask = components == region.label
        scored.append((float(values[mask].sum()), tuple(int(value) for value in region.bbox)))
    # Python's stable sort retains regionprops' label order on exact mass ties,
    # which is the behavior of both Qwen reference implementations.
    scored.sort(key=lambda item: item[0], reverse=True)
    boxes = [
        [x0, y0, x1, y1]
        for _score, (y0, x0, y1, x1) in scored[: int(top_n)]
    ]
    return boxes, len(scored)


__all__ = [
    "ALGORITHM_VERSION",
    "DEFAULT_COMPONENT_LIMIT",
    "ENTITY_ATTENTION_STOPWORDS",
    "ENTITY_PARSER_VERSION",
    "ENTITY_SEARCH_PREFIX",
    "LOCATOR_ENTITY_PROMPT",
    "PREFIX_NOISE_TOKEN_COUNT",
    "PROMPT_TRAILER_TOKEN_COUNT",
    "component_boxes",
    "fuse_token_maps",
    "is_entity_attention_token",
    "normalize_map",
    "parse_entity_list",
    "prompt_token_domains",
    "question_without_choices",
    "scale_match_semantic_map",
    "select_entity_token_indices",
    "semantic_residual_fusion",
    "select_hsar_variant",
    "HSAR_VARIANTS",
    "softmax_quality_weights",
]
