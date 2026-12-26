"""Compatibility implementation of the official VQA v2 answer evaluation.

Reference: GT-Vision-Lab/VQA, PythonEvaluationTools/vqaEvaluation/vqaEval.py
by Aishwarya Agrawal. The canonical contractions below are data defining the
benchmark's answer equivalence, including its original capitalization quirks.
No answer normalization is done by the public artifact checker.
"""
import re

CONTRACTIONS = {'aint': "ain't", 'arent': "aren't", 'cant': "can't", 'couldve': "could've", 'couldnt': "couldn't", "couldn'tve": "couldn't've", "couldnt've": "couldn't've", 'didnt': "didn't", 'doesnt': "doesn't", 'dont': "don't", 'hadnt': "hadn't", "hadnt've": "hadn't've", "hadn'tve": "hadn't've", 'hasnt': "hasn't", 'havent': "haven't", 'hed': "he'd", "hed've": "he'd've", "he'dve": "he'd've", 'hes': "he's", 'howd': "how'd", 'howll': "how'll", 'hows': "how's", "Id've": "I'd've", "I'dve": "I'd've", 'Im': "I'm", 'Ive': "I've", 'isnt': "isn't", 'itd': "it'd", "itd've": "it'd've", "it'dve": "it'd've", 'itll': "it'll", "let's": "let's", 'maam': "ma'am", 'mightnt': "mightn't", "mightnt've": "mightn't've", "mightn'tve": "mightn't've", 'mightve': "might've", 'mustnt': "mustn't", 'mustve': "must've", 'neednt': "needn't", 'notve': "not've", 'oclock': "o'clock", 'oughtnt': "oughtn't", "ow's'at": "'ow's'at", "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at", 'shant': "shan't", "shed've": "she'd've", "she'dve": "she'd've", "she's": "she's", 'shouldve': "should've", 'shouldnt': "shouldn't", "shouldnt've": "shouldn't've", "shouldn'tve": "shouldn't've", "somebody'd": 'somebodyd', "somebodyd've": "somebody'd've", "somebody'dve": "somebody'd've", 'somebodyll': "somebody'll", 'somebodys': "somebody's", 'someoned': "someone'd", "someoned've": "someone'd've", "someone'dve": "someone'd've", 'someonell': "someone'll", 'someones': "someone's", 'somethingd': "something'd", "somethingd've": "something'd've", "something'dve": "something'd've", 'somethingll': "something'll", 'thats': "that's", 'thered': "there'd", "thered've": "there'd've", "there'dve": "there'd've", 'therere': "there're", 'theres': "there's", 'theyd': "they'd", "theyd've": "they'd've", "they'dve": "they'd've", 'theyll': "they'll", 'theyre': "they're", 'theyve': "they've", 'twas': "'twas", 'wasnt': "wasn't", "wed've": "we'd've", "we'dve": "we'd've", 'weve': "we've", 'werent': "weren't", 'whatll': "what'll", 'whatre': "what're", 'whats': "what's", 'whatve': "what've", 'whens': "when's", 'whered': "where'd", 'wheres': "where's", 'whereve': "where've", 'whod': "who'd", "whod've": "who'd've", "who'dve": "who'd've", 'wholl': "who'll", 'whos': "who's", 'whove': "who've", 'whyll': "why'll", 'whyre': "why're", 'whys': "why's", 'wont': "won't", 'wouldve': "would've", 'wouldnt': "wouldn't", "wouldnt've": "wouldn't've", "wouldn'tve": "wouldn't've", 'yall': "y'all", "yall'll": "y'all'll", "y'allll": "y'all'll", "yall'd've": "y'all'd've", "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've", 'youd': "you'd", "youd've": "you'd've", "you'dve": "you'd've", 'youll': "you'll", 'youre': "you're", 'youve': "you've"}
NUMBER_WORDS = {"none": "0", **{word: str(i) for i, word in enumerate(
    ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"))}}
PUNCTUATION = [';', '/', '[', ']', '"', '{', '}', '(', ')', '=', '+',
               chr(92), '_', '-', '>', '<', '@', '`', ',', '?', '!']
PERIOD = re.compile(r"(?!<=\d)(\.)(?!\d)")
COMMA = re.compile(r"(\d)(\,)(\d)")


def normalize_answer(answer):
    """Official punctuation, number/article and contraction processing."""
    original = answer
    for mark in PUNCTUATION:
        replacement = "" if mark + " " in original or " " + mark in original or COMMA.search(original) else " "
        answer = answer.replace(mark, replacement)
    # The reference passes re.UNICODE as the third positional argument (count).
    answer = PERIOD.sub("", answer, re.UNICODE)
    words = [NUMBER_WORDS.get(word, word) for word in answer.lower().split()
             if word not in ("a", "an", "the")]
    return " ".join(CONTRACTIONS.get(word, word) for word in words)


def consensus_accuracy(prediction, answers):
    """Mean of ten leave-one-annotator-out accuracies, in [0,1].

    Three of ten matching annotators gives 0.9 (not 1.0). The official code's
    conditional normalization is retained; official annotations normally are
    already normalized. All-identical ground truth is only whitespace-cleaned.
    """
    clean = lambda value: value.replace("\n", " ").replace("\t", " ").strip()
    answers = [clean(value) for value in answers]
    prediction = clean(prediction)
    if len(set(answers)) > 1:
        answers = [normalize_answer(value) for value in answers]
        prediction = normalize_answer(prediction)
    return sum(min(1.0, sum(value == prediction for j, value in enumerate(answers) if j != i) / 3.0)
               for i in range(len(answers))) / len(answers)
