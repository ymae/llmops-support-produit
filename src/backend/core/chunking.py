"""Découpage des documents Markdown en fragments pour la chaîne RAG.
Comme tous les documents sont en Markdown, on découpe par sections (titres H1-H3) et on ne coupe jamais les blocs de code. 
Chaque fragment contient le titre complet de la section (ex: "Titre 1 > Titre 2 > Section 3") pour fournir un contexte suffisant au LLM.
"""

import re
from typing import Dict, List

HEADING = re.compile(r"^(#{1,3})\s+(.+)$")


def chunk_markdown(text: str, max_size: int = 1200) -> List[Dict[str, str]]:
    """Découpe un document Markdown par sections, sans couper les blocs de code."""
    chunks: List[Dict[str, str]] = []
    path: Dict[int, str] = {}  # titres en cours, par niveau
    blocks: List[str] = []     # paragraphes et blocs de code de la section
    lines: List[str] = []      # bloc en cours de lecture
    in_code = False

    # Fin d'un bloc de texte ou de code, on l'ajoute à la section en cours
    def end_block() -> None:
        block = "\n".join(lines).strip("\n")
        if block.strip() and block.strip() != "---":
            blocks.append(block)
        lines.clear()

    # Fin d'une section, on l'ajoute aux fragments
    def end_section() -> None:
        end_block()
        title = " > ".join(path[level] for level in sorted(path))
        part: List[str] = []
        for block in blocks:
            if part and len("\n\n".join(part + [block])) > max_size:
                chunks.append({"title": title, "content": f"{title}\n\n" + "\n\n".join(part)})
                part = []
            part.append(block)
        if part:
            chunks.append({"title": title, "content": f"{title}\n\n" + "\n\n".join(part)})
        blocks.clear()

    # Lecture ligne par ligne du document pour détecter les titres et les blocs de code et découper en sections.
    # On ne coupe jamais les blocs de code, même s'ils dépassent max_size.
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            lines.append(line)
            continue
        heading = None if in_code else HEADING.match(line)
        if heading:
            end_section()
            level = len(heading.group(1))
            for old in [key for key in path if key >= level]:
                del path[old]
            path[level] = heading.group(2).strip()
        elif not line.strip() and not in_code:
            end_block()
        else:
            lines.append(line)

    end_section()
    return chunks