"""Model and recognizer initialization for the PII masking pipeline.

Loads the spaCy NLP model, builds the Presidio image analyzer engine, and
defines the ad-hoc pattern recognizers. Everything here is initialized once at
import time so it can be reused across requests (and re-created per worker
process when running under a process pool).
"""
import logging
import os
import shutil

import spacy
import yaml
import pytesseract
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import SpacyNlpEngine
from presidio_image_redactor import ImageAnalyzerEngine

logger = logging.getLogger(__name__)

# Limit native thread pools (OpenMP / OpenBLAS) to one thread each so we don't
# oversubscribe CPU cores when several worker processes run in parallel.
os.environ.setdefault('OMP_THREAD_LIMIT', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_MAIN_FREE', '1')

# --- Tesseract OCR ----------------------------------------------------------
# Allow pointing at a non-standard Tesseract install via env var rather than
# hardcoding a path. Warn loudly at startup if the binary can't be found, so
# the failure is obvious instead of surfacing as a cryptic per-image error.
TESSERACT_CMD = os.getenv('TESSERACT_CMD')
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
if shutil.which(TESSERACT_CMD or 'tesseract') is None:
    logger.warning(
        "Tesseract OCR binary not found on PATH; OCR will fail at request time. "
        "Install tesseract-ocr or set the TESSERACT_CMD environment variable."
    )

# --- spaCy NLP model --------------------------------------------------------
SPACY_MODEL = os.getenv('SPACY_MODEL', 'en_core_web_sm')


class Config:
    def __init__(self, dictionary):
        for k, v in dictionary.items():
            setattr(self, k, v)


class LoadedSpacyNlpEngine(SpacyNlpEngine):
    """Wraps an already-loaded spaCy model so Presidio doesn't reload it."""
    yaml_string = """
    ner_model_configuration:
        model_to_presidio_entity_mapping:
            PER: PERSON
            PERSON: PERSON
            NORP: NRP
            FAC: LOCATION
            LOC: LOCATION
            GPE: LOCATION
            LOCATION: LOCATION
            ORG: ORGANIZATION
            ORGANIZATION: ORGANIZATION
            DATE: DATE_TIME
            TIME: DATE_TIME
        default_score: 0.85
        low_confidence_score_multiplier: 0.1
        low_score_entity_names:
        -
        labels_to_ignore:
        - CARDINAL
        - EVENT
        - LANGUAGE
        - LAW
        - ORDINAL
        - SENTIMENT
    """
    def __init__(self, loaded_spacy_model):
        self.nlp = {"en": loaded_spacy_model}
        self.ner_model_configuration = Config(yaml.safe_load(self.yaml_string)['ner_model_configuration'])


try:
    nlp = spacy.load(SPACY_MODEL)
except OSError as e:
    raise RuntimeError(
        f"spaCy model '{SPACY_MODEL}' is not installed. "
        f"Install it with: python -m spacy download {SPACY_MODEL}"
    ) from e

loaded_nlp_engine = LoadedSpacyNlpEngine(loaded_spacy_model=nlp)
analyzer = AnalyzerEngine(nlp_engine=loaded_nlp_engine)
an_engine = ImageAnalyzerEngine(analyzer_engine=analyzer)

logger.info("Initialized Presidio image analyzer engine (spaCy model: %s)", SPACY_MODEL)

# --- Tesseract OCR config ---------------------------------------------------
config_dict = {
    "--oem": 1,
    "--psm": 6,
    "-c tessedit_parallelize": "1",
}
custom_config = ' '.join([f'{k} {v}' if k.startswith('--') else f'{k}={v}' for k, v in config_dict.items()])

# --- Ad-hoc pattern recognizers --------------------------------------------
# NOTE: ADDRESS / PAN / ID below are tuned for Indian KYC forms. Phase 1d will
# move these behind an optional region preset so they aren't always-on.

# Address fields commonly seen on KYC forms
address_pattern_v2 = Pattern(
    name="Address",
    regex=r"(?<=Flat/House number\s*|Street\s*|Locality/Area\s*|City/District\s*|State\s*)[\w\s]+",
    score=0.8,
)
address_recognizer_v2 = PatternRecognizer(supported_entity="ADDRESS", patterns=[address_pattern_v2])

# Numbers: with commas, decimal points, spaces, etc.
number_pattern = Pattern(name="Number", regex=r'\b[-+]?\d*\s*\.\s*\d+|\d+\s*[\,\.]?\s*\d*\b', score=0.5)
number_recognizer = PatternRecognizer(supported_entity="NUMBER", patterns=[number_pattern])

# Indian PAN: 5 letters, 4 digits, 1 letter
pan_pattern = Pattern(name="PAN", regex=r'[A-Z]{5}[0-9]{4}[A-Z]{1}', score=0.5)
pan_recognizer = PatternRecognizer(supported_entity="PAN", patterns=[pan_pattern])

# Alphanumeric tokens
alphanum_pattern = Pattern(name="Alphanumeric", regex=r'\b(?:[0-9]+\w*|[a-zA-Z]+\d+\w*)\b', score=0.5)
alphanum_recognizer = PatternRecognizer(supported_entity="ALPHANUMERIC", patterns=[alphanum_pattern])

# A single word following the literal "ID"
id_pattern = Pattern(name="ID", regex=r"(?<=ID\s*)\b\w+\b", score=0.5)
id_recognizer = PatternRecognizer(supported_entity="ID", patterns=[id_pattern])

logger.info("Defined ad-hoc recognizers: ADDRESS, NUMBER, PAN, ALPHANUMERIC, ID")

# --- Region presets ---------------------------------------------------------
# Maps a region name to the list of ad-hoc recognizers layered on top of
# Presidio's built-in recognizers (PERSON, EMAIL_ADDRESS, PHONE_NUMBER,
# CREDIT_CARD, IBAN_CODE, IP_ADDRESS, etc., which always run).
#
#   "generic"   - built-ins only; sensible default for general consumer images.
#   "india_kyc" - aggressive set tuned for Indian KYC forms: redacts addresses,
#                 PAN numbers, ID fields, and essentially all numbers/tokens.
AD_HOC_RECOGNIZERS = {
    "generic": [],
    "india_kyc": [
        address_recognizer_v2,
        number_recognizer,
        pan_recognizer,
        id_recognizer,
        alphanum_recognizer,
    ],
}
DEFAULT_REGION = os.getenv("PII_REGION", "india_kyc")


def get_ad_hoc_recognizers(region=None):
    """Return the ad-hoc recognizer list for a region, falling back to generic."""
    region = region or DEFAULT_REGION
    return AD_HOC_RECOGNIZERS.get(region, AD_HOC_RECOGNIZERS["generic"])
