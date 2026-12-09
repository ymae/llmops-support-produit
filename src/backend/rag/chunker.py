"""Découpage intelligent des guides Markdown avec fil d'Ariane et étiquetage de version.

Ce module segmente les documents techniques de `donnees/sources_documentaires/*.md`
en respectant la hiérarchie des sections Markdown, les blocs de code et les fins
de phrases, tout en injectant un préfixe `[source_file | Section > Sous-section]`
et en affectant strictement la branche `product_version` (`v2`, `v3` ou `all`).
"""

from dataclasses import dataclass
from pathlib import Path
import re


# Table de correspondance déterministe garantissant l'étanchéité v2 / v3 / all
DOCUMENT_VERSION_MAP: dict[str, str] = {
    "guide_installation_v2.md": "v2",
    "guide_installation_v3.md": "v3",
    "release_notes_v3.md": "v3",
    "api_reference.md": "v3",
    "faq_erreurs_frequentes.md": "all",
}

_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class DocumentChunk:
    """Représentation immuable d'un chunk documentaire prêt pour l'ingestion vectorielle.

    Attributes:
        document_id: Identifiant logique du document source (nom de fichier sans extension).
        source_file: Nom exact du fichier Markdown d'origine.
        product_version: Branche de version cible (`'v2'`, `'v3'` ou `'all'`).
        title: Fil d'Ariane complet des sections Markdown du chunk.
        chunk_index: Index ordinal du chunk au sein du document (à partir de 0).
        content: Contenu textuel préfixé par `[source_file | fil_d_ariane]`.
    """

    document_id: str
    source_file: str
    product_version: str
    title: str
    chunk_index: int
    content: str


def resolve_document_version(source_file: str) -> str:
    """Détermine la branche de version produit (`v2`, `v3` ou `all`) d'un document.

    Args:
        source_file: Nom du fichier Markdown source (ex: `guide_installation_v2.md`).

    Returns:
        `'v2'`, `'v3'` ou `'all'` selon `DOCUMENT_VERSION_MAP` ou le nom de fichier.
    """
    normalized_name = Path(source_file).name.lower()
    if normalized_name in DOCUMENT_VERSION_MAP:
        return DOCUMENT_VERSION_MAP[normalized_name]
    if "_v2" in normalized_name or "v2." in normalized_name:
        return "v2"
    if "_v3" in normalized_name or "v3." in normalized_name:
        return "v3"
    return "all"


def _extract_markdown_sections(
    markdown_text: str,
    default_title: str,
) -> list[tuple[str, str]]:
    """Extrait les sections d'un document Markdown avec leur fil d'Ariane hiérarchique.

    Ignore les lignes `#` situées à l'intérieur des blocs de code délimités par
    ```` ``` ```` ou `~~~` afin de ne jamais casser la hiérarchie sur des commentaires bash.

    Args:
        markdown_text: Contenu brut complet du fichier Markdown.
        default_title: Titre de repli si du texte précède le premier titre `#`.

    Returns:
        Liste ordonnée de tuples `(breadcrumb, section_body)`.
    """
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buffer_lines: list[str] = []
    in_code_fence = False
    active_fence_marker = ""

    def _flush_buffer() -> None:
        """Enregistre le tampon courant s'il contient du texte utile hors séparateurs."""
        nonlocal buffer_lines
        body = "\n".join(buffer_lines).strip()
        buffer_lines = []
        if not body:
            return
        # Ignore les sections ne contenant qu'un filet horizontal Markdown
        meaningful_lines = [
            line for line in body.splitlines() if line.strip() not in ("---", "***")
        ]
        if not meaningful_lines:
            return
        breadcrumb = (
            " > ".join(heading for _, heading in heading_stack)
            if heading_stack
            else default_title
        )
        sections.append((breadcrumb, "\n".join(meaningful_lines).strip()))

    for raw_line in markdown_text.splitlines():
        stripped = raw_line.strip()

        # Suivi d'entrée/sortie des blocs de code pour ignorer les commentaires '#' internes
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if not in_code_fence:
                in_code_fence = True
                active_fence_marker = marker
            elif marker == active_fence_marker:
                in_code_fence = False
                active_fence_marker = ""
            buffer_lines.append(raw_line)
            continue

        if not in_code_fence:
            heading_match = _HEADING_PATTERN.match(stripped)
            if heading_match:
                _flush_buffer()
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                # Dépile les niveaux équivalents ou plus profonds pour reconstruire le fil d'Ariane
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_text))
                continue

        buffer_lines.append(raw_line)

    _flush_buffer()
    return sections


def _split_into_atomic_units(section_body: str) -> list[str]:
    """Découpe une section en unités logiques (paragraphes, blocs de code, tableaux).

    Args:
        section_body: Corps textuel d'une section Markdown.

    Returns:
        Liste de blocs textuels cohérents préservant l'ordre d'apparition.
    """
    units: list[str] = []
    current_lines: list[str] = []
    in_code_fence = False
    active_fence_marker = ""

    def _flush_unit() -> None:
        """Ajoute l'unité accumulée à la liste si elle est non vide."""
        nonlocal current_lines
        text = "\n".join(current_lines).strip()
        current_lines = []
        if text:
            units.append(text)

    for line in section_body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if not in_code_fence:
                if current_lines:
                    _flush_unit()
                in_code_fence = True
                active_fence_marker = marker
                current_lines.append(line)
            elif marker == active_fence_marker:
                current_lines.append(line)
                in_code_fence = False
                active_fence_marker = ""
                _flush_unit()
            else:
                current_lines.append(line)
            continue

        if in_code_fence:
            current_lines.append(line)
            continue

        if not stripped:
            _flush_unit()
        else:
            current_lines.append(line)

    _flush_unit()
    return units


def _split_oversized_unit(unit: str, max_chars: int) -> list[str]:
    """Fragmente une unité dépassant `max_chars` en respectant phrases, lignes et mots.

    Args:
        unit: Bloc textuel trop long pour tenir dans un seul chunk.
        max_chars: Budget maximal de caractères autorisé pour le corps du chunk.

    Returns:
        Liste de segments chacun inférieur ou égal à `max_chars` (hors mot indivisible).
    """
    if len(unit) <= max_chars:
        return [unit]

    is_code_or_table = unit.startswith("```") or unit.startswith("~~~") or unit.startswith("|")
    if not is_code_or_table:
        # Priorité au découpage par fin de phrase sur les paragraphes en prose
        raw_parts = [part.strip() for part in _SENTENCE_SPLIT_PATTERN.split(unit) if part.strip()]
        if len(raw_parts) > 1:
            packed: list[str] = []
            current = ""
            for part in raw_parts:
                if len(part) > max_chars:
                    if current:
                        packed.append(current)
                        current = ""
                    packed.extend(_split_by_lines_and_words(part, max_chars))
                    continue
                candidate = f"{current} {part}".strip() if current else part
                if len(candidate) <= max_chars:
                    current = candidate
                else:
                    if current:
                        packed.append(current)
                    current = part
            if current:
                packed.append(current)
            return packed

    return _split_by_lines_and_words(unit, max_chars)


def _split_by_lines_and_words(text: str, max_chars: int) -> list[str]:
    """Découpe un bloc ligne par ligne, puis mot par mot si une ligne dépasse `max_chars`.

    Args:
        text: Texte brut à segmenter.
        max_chars: Nombre maximal de caractères par segment.

    Returns:
        Liste de segments textuels non vides.
    """
    segments: list[str] = []
    current = ""
    for line in text.splitlines():
        stripped_line = line.rstrip()
        if not stripped_line:
            continue
        if len(stripped_line) > max_chars:
            if current:
                segments.append(current)
                current = ""
            # Découpage sur les espaces si une unique ligne dépasse le budget
            words = stripped_line.split(" ")
            word_acc = ""
            for word in words:
                candidate_word = f"{word_acc} {word}".strip() if word_acc else word
                if len(candidate_word) <= max_chars:
                    word_acc = candidate_word
                else:
                    if word_acc:
                        segments.append(word_acc)
                    word_acc = word
            if word_acc:
                segments.append(word_acc)
            continue

        candidate = f"{current}\n{stripped_line}".strip() if current else stripped_line
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                segments.append(current)
            current = stripped_line

    if current:
        segments.append(current)
    return segments


def _extract_tail_overlap(text: str, overlap_chars: int, max_overlap: int) -> str:
    """Extrait un suffixe de chevauchement propre aligné sur une frontière de mot.

    Args:
        text: Corps du chunk précédent.
        overlap_chars: Longueur cible du chevauchement en caractères.
        max_overlap: Plafond de sécurité évitant de saturer le chunk suivant.

    Returns:
        Sous-chaîne de recouvrement extraite en fin de `text`, éventuellement vide.
    """
    target_len = min(overlap_chars, max_overlap)
    if target_len <= 0 or not text:
        return ""
    if len(text) <= target_len:
        return text

    tail = text[-target_len:]
    # Alignement sur le premier séparateur blanc pour éviter de couper un mot
    first_space = tail.find(" ")
    first_newline = tail.find("\n")
    separators = [pos for pos in (first_space, first_newline) if pos >= 0]
    if separators:
        cut_pos = min(separators)
        aligned = tail[cut_pos + 1 :].strip()
        if aligned:
            return aligned
    return tail.strip()


def _pack_units_with_overlap(
    units: list[str],
    body_budget: int,
    chunk_overlap: int,
) -> list[str]:
    """Assemble des unités atomiques en corps de chunks bornés avec chevauchement.

    Args:
        units: Liste des unités logiques d'une section.
        body_budget: Taille maximale réservée au corps de chaque chunk.
        chunk_overlap: Nombre de caractères de recouvrement entre chunks consécutifs.

    Returns:
        Liste des corps textuels prêts à être préfixés par le fil d'Ariane.
    """
    granular_segments: list[str] = []
    for unit in units:
        granular_segments.extend(_split_oversized_unit(unit, body_budget))

    if not granular_segments:
        return []

    bodies: list[str] = []
    current_body = ""

    for segment in granular_segments:
        if not current_body:
            current_body = segment
            continue

        candidate = f"{current_body}\n\n{segment}"
        if len(candidate) <= body_budget:
            current_body = candidate
        else:
            bodies.append(current_body)
            # Préparation du recouvrement sans jamais bloquer l'ajout du segment suivant
            max_allowed_overlap = max(0, body_budget - len(segment) - 2)
            overlap_text = _extract_tail_overlap(
                current_body,
                overlap_chars=chunk_overlap,
                max_overlap=min(max_allowed_overlap, body_budget // 2),
            )
            current_body = f"{overlap_text}\n\n{segment}".strip() if overlap_text else segment

    if current_body:
        bodies.append(current_body)

    return bodies


def chunk_markdown_document(
    file_path: Path,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> list[DocumentChunk]:
    """Découpe un fichier Markdown en chunks enrichis du fil d'Ariane et de la version.

    Args:
        file_path: Chemin vers le document Markdown à segmenter.
        chunk_size: Taille maximale cible d'un chunk (préfixe inclus, défaut `512`).
        chunk_overlap: Chevauchement cible entre deux chunks d'une même section (`50`).

    Returns:
        Liste ordonnée d'objets `DocumentChunk` prêts pour l'embedding et PostgreSQL.

    Raises:
        FileNotFoundError: Si le fichier Markdown spécifié n'existe pas.
        ValueError: Si `chunk_size` est inférieur ou égal à 0 ou si `chunk_overlap < 0`.
    """
    if chunk_size <= 0:
        raise ValueError("Le paramètre 'chunk_size' doit être strictement positif.")
    if chunk_overlap < 0:
        raise ValueError("Le paramètre 'chunk_overlap' doit être positif ou nul.")
    if not file_path.exists():
        raise FileNotFoundError(f"Fichier documentaire introuvable : {file_path}")

    source_file = file_path.name
    document_id = file_path.stem
    product_version = resolve_document_version(source_file)
    raw_text = file_path.read_text(encoding="utf-8")

    sections = _extract_markdown_sections(raw_text, default_title=document_id)
    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for breadcrumb, section_body in sections:
        prefix = f"[{source_file} | {breadcrumb}]"
        # Calcul du budget disponible pour le corps tout en maintenant un seuil minimum utile
        if chunk_size > len(prefix) + 64:
            body_budget = chunk_size - len(prefix) - 1
        else:
            body_budget = max(64, chunk_size)

        effective_overlap = min(chunk_overlap, body_budget // 3)
        units = _split_into_atomic_units(section_body)
        chunk_bodies = _pack_units_with_overlap(
            units=units,
            body_budget=body_budget,
            chunk_overlap=effective_overlap,
        )

        for body in chunk_bodies:
            chunks.append(
                DocumentChunk(
                    document_id=document_id,
                    source_file=source_file,
                    product_version=product_version,
                    title=breadcrumb,
                    chunk_index=chunk_index,
                    content=f"{prefix}\n{body}",
                )
            )
            chunk_index += 1

    return chunks
