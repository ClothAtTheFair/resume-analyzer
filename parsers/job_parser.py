import re
import requests

from pathlib import Path
from bs4 import BeautifulSoup


##
# One idea is to be able to scrape a job from a link. This will require a lot of work though as that could be against the rules of the website
# Certain phrases that are ambiguous should be deleted from the job


with open("bad_phrases.txt", "r", encoding="utf-8") as f:
    PHRASES = {line.strip() for line in f}


def remove_ambiguous_phrases(text: str) -> str:
    text = text.lower()

    return {
        phrase
        for phrase in PHRASES
        text = text.replace(phrase, "")}
