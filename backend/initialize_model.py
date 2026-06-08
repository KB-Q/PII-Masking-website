from PIL import Image
from presidio_image_redactor import ImageRedactorEngine, ImageAnalyzerEngine
from presidio_analyzer import Pattern, PatternRecognizer
import cv2
import os
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import SpacyNlpEngine
import spacy
import yaml
import cProfile, pstats
import concurrent.futures
import multiprocessing
import asyncio
import functools
import cProfile
import numpy as np
import threading
import dlib
from skimage import exposure
from pytesseract import Output
import pytesseract

os.environ['OMP_THREAD_LIMIT'] = '1'
# To point pytesseract at a non-standard Tesseract install, set TESSDATA_PREFIX
# and pytesseract.pytesseract.tesseract_cmd via environment variables instead of hardcoding paths.

# detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
# Download from http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2

class FaceDetectionModel:
    _instance = None
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.detector = dlib.get_frontal_face_detector()
            cls._instance.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        return cls._instance
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OPENBLAS_MAIN_FREE'] = '1'

print('Tesseract version: ', os.popen('tesseract --version').read().split('\n')[0])
print('Tesseract path: ', os.popen('which tesseract').read().split('\n')[0])
print('OMP_THREAD_LIMIT: ', os.getenv('OMP_THREAD_LIMIT'))
print('TESSDATA_PREFIX: ', os.getenv('TESSDATA_PREFIX'))


print('Loaded modules')

# Initialize the engine
class Config:
    def __init__(self, dictionary):
        for k, v in dictionary.items():
            setattr(self, k, v)

class LoadedSpacyNlpEngine(SpacyNlpEngine):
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

nlp = spacy.load("en_core_web_sm")

loaded_nlp_engine = LoadedSpacyNlpEngine(loaded_spacy_model = nlp)
analyzer = AnalyzerEngine(nlp_engine=loaded_nlp_engine)
engine = ImageRedactorEngine(ImageAnalyzerEngine(analyzer_engine=analyzer))

an_engine = ImageAnalyzerEngine(analyzer_engine=analyzer)

print('Initialized engine')

config_dict = {
            # "OEM_TESSERACT_ONLY": 1,
            # "PSM_AUTO_ONLY": 1,
            "--oem": 1,
            "--psm": 6,
            # "-c tessedit_char_whitelist": "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
            # "-c tessedit_do_invert": "0",
            "-c tessedit_parallelize": "1",
        }

custom_config = ' '.join([f'{k} {v}' if k.startswith('--') else f'{k}={v}' for k, v in config_dict.items()])

# Define recognizers
pattern = r"(?<=Flat/House number\s*|Street\s*|Locality/Area\s*|City/District\s*|State\s*)[\w\s]+"
address_pattern_v2 = Pattern(name="Address", regex=pattern, score=0.8)
address_recognizer_v2 = PatternRecognizer(supported_entity="ADDRESS", patterns=[address_pattern_v2])

# number recognizer for detecting numbers: with commas, decimal points, currency symbols, percentage, spaces, etc.
pattern = r'\b[-+]?\d*\s*\.\s*\d+|\d+\s*[\,\.]?\s*\d*\b'
number_pattern = Pattern(name="Number", regex=pattern, score=0.5)
number_recognizer = PatternRecognizer(supported_entity="NUMBER", patterns=[number_pattern])

pattern = r'[A-Z]{5}[0-9]{4}[A-Z]{1}'
pan_pattern = Pattern(name="PAN", regex=pattern, score=0.5)
pan_recognizer = PatternRecognizer(supported_entity="PAN", patterns=[pan_pattern])

pattern = r'\b(?:[0-9]+\w*|[a-zA-Z]+\d+\w*)\b'
alphanum_pattern = Pattern(name="Alphanumeric", regex=pattern, score=0.5)
alphanum_recognizer = PatternRecognizer(supported_entity="ALPHANUMERIC", patterns=[alphanum_pattern],
                                        # deny_list=["Aadhaar", "Aadhar", "PAN", "ID", "Name", "Date of Birth"]
                                        )

# create recognizer for detecting only one word after "ID"
pattern = r"(?<=ID\s*)\b\w+\b"
id_pattern = Pattern(name="ID", regex=pattern, score=0.5)
id_recognizer = PatternRecognizer(supported_entity="ID", patterns=[id_pattern])

print('Defined recognizers')
