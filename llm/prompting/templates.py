"""templates.py - Safe Named-Variable Prompt Templates.

AutoOps AI - Phase 6: LLM Engineering (Subphase 6.1)

Provides a reusable, validated prompt template engine:
1. Supports named variable placeholders using {variable_name} syntax.
2. Distinguishes required vs. optional variables with default values.
3. Detects missing variables and raises descriptive MissingVariableError.
4. Preserves double-brace escapes {{like_this}} for literal braces in templates.
5. Provides deterministic variable validation and safe rendering.
"""

from typing import Dict, Any, Set, List, Optional
import re


VARIABLE_REGEX = re.compile(r"(?<!\{)\{([a-zA-Z_][a-zA-Z0-9_]*)\}(?!\})")


class PromptTemplateError(Exception):
    """Base exception for prompt template errors."""
    pass


class MissingVariableError(PromptTemplateError, ValueError):
    """Raised when a required variable is not supplied during template rendering."""
    def __init__(self, missing_variables: List[str]):
        self.missing_variables = sorted(missing_variables)
        super().__init__(
            f"Missing required prompt variables: {', '.join(self.missing_variables)}"
        )


class PromptTemplate:
    """
    Template engine for parameterized LLM prompts.
    """

    def __init__(
        self,
        template_str: str,
        default_variables: Optional[Dict[str, Any]] = None,
        template_name: Optional[str] = None
    ):
        if not isinstance(template_str, str):
            raise TypeError(f"template_str must be a string, got {type(template_str).__name__}")

        self.template_str = template_str
        self.template_name = template_name or "unnamed_template"
        self.default_variables = dict(default_variables) if default_variables else {}

        # Extract all variable identifiers
        self.variables: Set[str] = set(VARIABLE_REGEX.findall(self.template_str))

        # Separate required vs optional
        self.required_variables: Set[str] = {
            v for v in self.variables if v not in self.default_variables
        }
        self.optional_variables: Set[str] = {
            v for v in self.variables if v in self.default_variables
        }

    def validate_inputs(self, **kwargs) -> Dict[str, Any]:
        """
        Inspects supplied kwargs against template variables without rendering.
        """
        supplied = set(kwargs.keys())
        missing = [v for v in self.required_variables if v not in supplied]
        extra = [v for v in supplied if v not in self.variables]

        return {
            "is_valid": len(missing) == 0,
            "missing_variables": sorted(missing),
            "extra_variables": sorted(extra),
            "required_variables": sorted(list(self.required_variables)),
            "optional_variables": sorted(list(self.optional_variables)),
        }

    def render(self, **kwargs) -> str:
        """
        Safely renders the prompt template with provided keyword arguments.

        Raises:
        -------
        MissingVariableError: If any required variable is missing.
        """
        # Check for missing required variables
        missing = [v for v in self.required_variables if v not in kwargs]
        if missing:
            raise MissingVariableError(missing)

        # Merge defaults with supplied values (supplied overrides defaults)
        merged_values = dict(self.default_variables)
        merged_values.update(kwargs)

        # Substitute variables while respecting double braces
        def _replace_var(match: re.Match) -> str:
            var_name = match.group(1)
            val = merged_values.get(var_name, "")
            return str(val)

        rendered = VARIABLE_REGEX.sub(_replace_var, self.template_str)
        # Unescape double braces {{ -> {, }} -> }
        rendered = rendered.replace("{{", "{").replace("}}", "}")

        return rendered
