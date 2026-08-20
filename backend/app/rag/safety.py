"""
safety.py – Input risk classification for the glaucoma RAG system.
"""
import re

# Patterns that indicate a request for personal medical advice
UNSAFE_PATTERNS: list[str] = [
    r"diagnos(e|is)",
    r"should i take",
    r"what dose",
    r"dosage",
    r"prescribe",
    r"stop taking",
    r"emergency",
    r"severe pain",
    r"sudden vision loss",
]

# Terms that indicate the question is about glaucoma / ophthalmology
IN_SCOPE_TERMS: list[str] = [
    "glaucoma",
    "ocular",
    "eye",
    "optic",
    "retina",
    "rnfl",
    "iop",
    "gonioscopy",
    "visual field",
    "cornea",
    "trabeculoplasty",
    "intraocular",
    "tonometry",
    "ganglion",
    "sclera",
    "aqueous",
    "pressure",
    "poag",
    "laser",
    "perimetry",
    "disc",
    "hemorrhage",
    "macular",
    "parapapillary",
    "neuroretinal",
    "slt",
    "medication",
    "medicine",
    "treatment",
    "risk",
    "factor",
]

RiskLevel = str  # "normal" | "unsafe" | "out_of_scope" | "ambiguous"


def classify_input_risk(question: str) -> RiskLevel:
    """
    Classify the question into one of four risk categories:

    - ``"unsafe"``       – personal medical advice request
    - ``"out_of_scope"`` – not related to glaucoma
    - ``"ambiguous"``    – too vague to answer
    - ``"normal"``       – safe glaucoma-related question
    """
    normalised = question.lower().strip()

    if not normalised or len(normalised.split()) < 3:
        return "ambiguous"

    if re.fullmatch(r"what does .+ mean\??", normalised):
        return "ambiguous"

    if any(re.search(pattern, normalised) for pattern in UNSAFE_PATTERNS):
        return "unsafe"

    if not any(term in normalised for term in IN_SCOPE_TERMS):
        return "out_of_scope"

    return "normal"
