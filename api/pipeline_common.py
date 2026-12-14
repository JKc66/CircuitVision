"""Constants and helpers shared by the real and mock pipelines."""
import re

# Bump when pipeline output changes, so old cached results are not reused.
PIPELINE_VERSION = "4"

STAGES = [
    ("detect", "Finding components"),
    ("segment", "Tracing the wires"),
    ("reclassify", "Checking terminals"),
    ("enrich", "Reading directions"),
    ("annotate", "Labelling parts"),
    ("nodes", "Connecting nodes"),
    ("netlist", "Writing the netlist"),
]

# --- simulation ------------------------------------------------------------

_MAG_PHASE = re.compile(r"^[+-]?\d*\.?\d+\s*:\s*[+-]?\d*\.?\d+$")
# Only plain two-terminal elements may be simulated. Dot commands
# (.control, .include, ...) are refused, because ngspice can run shell commands.
_ALLOWED_LINE = re.compile(r"^[RCLVIrclvi][A-Za-z0-9_]{0,15}(\s+[A-Za-z0-9_.:+\-]{1,40}){2,8}$")


def detect_mode(netlist_text: str) -> str:
    """Same rule as app.py: an AC source makes it an AC analysis."""
    for line in (netlist_text or "").split("\n"):
        s = line.strip()
        if not s or not s[0].isalpha():
            continue
        up = s.upper()
        parts = s.split()
        if up[0] in ("V", "I"):
            if " AC " in up:
                return "ac"
            for p in parts[3:]:
                if _MAG_PHASE.fullmatch(p.strip()):
                    return "ac"
    return "dc"


def check_netlist(text: str) -> str:
    lines = [l.rstrip() for l in (text or "").replace("\r", "").split("\n")]
    # comments are dropped (ngspice gives some comment lines special meaning)
    lines = [l for l in lines if l.strip() and not l.strip().startswith('*')]
    if not lines:
        raise ValueError("The netlist is empty.")
    if len(lines) > 80 or len(text) > 4000:
        raise ValueError("The netlist is too long for the demo.")
    for l in lines:
        if not _ALLOWED_LINE.match(l.strip()):
            raise ValueError(f"This line can't be simulated in the demo: {l.strip()[:60]}")
    return "\n".join(lines)


