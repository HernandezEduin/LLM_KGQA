"""Prompt-only label formatting and interchangeable navigation templates."""

from hashlib import sha256
from pathlib import Path
from string import Template

DISPLAY_MODES = ("hybrid", "title", "id")
DEFAULT_PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"

# Keep the controller-owned state and action interface present in every style.
REQUIRED_FIELDS = {
    "tuple": {
        "direction_rule", "evidence_scope", "demonstrations_str",
        "actual_question_header", "question", "start_entity_str",
        "current_entity_str", "step", "max_steps", "history_str",
        "actions_str", "selected_action_prompt",
    },
    "relation": {
        "evidence_scope", "question", "start_entity_str", "current_entity_str",
        "step", "max_steps", "history_str", "relations_str",
    },
}


def format_reference(identifier, title_map, mode="hybrid"):
    """Render a title, ID, or both; missing/identity mappings never duplicate IDs."""
    if mode not in DISPLAY_MODES:
        raise ValueError(f"Unsupported display mode: {mode}")
    identifier = str(identifier)
    if mode == "id":
        return identifier
    title = title_map.get(identifier)
    if title is None or not str(title).strip() or str(title) == identifier:
        return identifier
    if mode == "title":
        return str(title)
    return f"{title} ({identifier})"


class NavigationPromptStyle:
    """Load the two stage templates once, with strict placeholder validation."""

    def __init__(self, prompt_dir=None):
        self.directory = Path(prompt_dir or DEFAULT_PROMPT_DIR).resolve()
        self.templates = {}
        self.hashes = {}
        for stage, required in REQUIRED_FIELDS.items():
            path = self.directory / f"navigation_{stage}.txt"
            content = path.read_text(encoding="utf-8")
            template = Template(content)
            found = {
                match.group("named") or match.group("braced")
                for match in template.pattern.finditer(content)
                if match.group("named") or match.group("braced")
            }
            if found != required:
                raise ValueError(
                    f"{path}: missing placeholders {sorted(required - found)}, "
                    f"unknown placeholders {sorted(found - required)}."
                )
            # Catch malformed dollar expressions at startup rather than mid-run.
            template.substitute({key: "" for key in required})
            self.templates[stage] = template
            self.hashes[stage] = sha256(content.encode("utf-8")).hexdigest()
        self.fingerprint = sha256(
            "|".join(self.hashes[stage] for stage in sorted(self.hashes)).encode("ascii")
        ).hexdigest()

    def render(self, stage, **values):
        return self.templates[stage].substitute(values)
