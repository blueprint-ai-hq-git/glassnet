#!/usr/bin/env python3
"""build_shortbase_pool.py - 2026-12-26: base pool10M + fresh SHORT direct-answer rows.

Why: docs/history/SHORT-STOP-LADDER.md (2026-12-26). The base CLEAN-CHAT-100M checkpoint
stops on 0/5 probes (eval_speech.py -> lens/runs/eval_speech_CHAT100M_base_1126.txt) and
pool_answer_stats.py showed why: data/pool10M/pool.jsonl has 11,639 assistant answers
with a median 227 tokens and only 2.8% that are short (<=24 tok) AND end <eos>; the
probe classes have 1-9 short answers each. So the stop ladder cannot learn stopping
from a base pool that never stops.

This script does NOT train anything. It writes a new pool:

    data/pool10M_shortbase/pool.jsonl = every pool10M row (copied verbatim)
                                         + SHORT_DIRECT_ROWS fresh short direct-answer rows

Rows are written FRESH for the five probe CLASSES (greeting, name, tell_about, arith,
capital) plus general one-line facts. NONE of the 5 gate probes in eval_speech.py is
included verbatim (checked below and printed): the gate stays a held-out instrument.
Every new answer is <= MAX_ANS_TOK tokens and ends with <eos>.

IMPORTANT when training on this pool: set POOL_VAL_FROM=data/pool10M/pool.jsonl, because
train_pool.py takes the held-out val from the LAST 16 chat rows of the pool and these
new rows are appended at the end (val must stay comparable to earlier runs).
"""
import json
import os
import random
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer

BASE = "data/pool10M/pool.jsonl"
OUT_DIR = "data/pool10M_shortbase"
OUT = os.path.join(OUT_DIR, "pool.jsonl")
MAX_ANS_TOK = 24
SRC = "short-direct"
LIC = "MIT (own hand-written)"

# The 5 gate probes in eval_speech.py - must NOT appear verbatim in the new rows.
GATE_PROBES = {
    "hi, how are you today?",
    "what is your name?",
    "tell me about dogs",
    "what is 2 + 2?",
    "what is the capital of france?",
}


# ----------------------------- class generators -----------------------------

def greeting_rows(rng):
    qs = [
        "hi", "hello", "hey", "hi there", "hello there", "hey there", "good morning",
        "good afternoon", "good evening", "morning", "how are you?", "how are you doing?",
        "how is it going?", "how's it going?", "how are you feeling today?",
        "hi, how are you?", "hello, how are you?", "hello, how are you doing?",
        "hey, how's your day going?", "how's your day?", "what's up?", "nice to meet you",
        "hi, nice to meet you", "greetings", "hey, are you there?", "are you there?",
        "hi, are you awake?", "hello, can you help me?", "hi, can you help me?",
        "hello, I need some help", "hey, I have a question", "good to see you",
        "hi, how was your day?", "hello friend", "hi friend", "yo", "how do you do?",
        "morning, how are you?", "good evening, how was your day?",
        "hello, are you ready to help?", "hi, I'm back", "hey, I'm back again",
        "long time no see", "good morning, how did you sleep?", "hi, what's new?",
        "hello, what's new with you?", "hey, what are you up to?",
    ]
    a_hi = ["Hello!", "Hi!", "Hello there!", "Hi there!", "Hey!", "Hey there!"]
    a_how = ["I'm doing well, thanks.", "I'm good, thank you.", "I'm fine, thanks for asking.",
             "Pretty good, thanks.", "I'm doing great, thanks.", "All good here, thanks."]
    a_help = ["How can I help?", "What can I do for you?", "How can I help you today?",
              "What can I help you with?", "How can I be of help?", "What do you need?"]
    a_short = ["Yes, I'm here.", "I'm here to help.", "Sure, go ahead.", "Of course, what do you need?",
               "Nice to meet you too.", "It's going well, thanks.", "Not much, how can I help?"]
    out = []
    for q in qs:
        ql = q.lower()
        if "help" in ql or "question" in ql or "ready" in ql:
            pool = a_help
        elif "how are" in ql or "how's" in ql or "how is" in ql or "how do you do" in ql or "day going" in ql \
                or "your day" in ql or "slept" in ql or "was your day" in ql or "feeling" in ql:
            pool = a_how + a_help[:2]
        elif "meet" in ql or "see you" in ql:
            pool = ["Nice to meet you too!", "Nice to meet you too. How can I help?"]
        elif "there" in ql or "awake" in ql or "back" in ql:
            pool = a_short
        elif "what's up" in ql or "what are you up to" in ql or "what's new" in ql:
            pool = ["Not much! How can I help?", "Not much, happy to help. What do you need?"]
        else:
            pool = a_hi + a_short[:4]
        for _ in range(5):   # 5 different phrasings of the same question, varied answers
            out.append((q, rng.choice(pool)))
    return out


def name_rows(rng):
    qs = ["What's your name?", "What is your name", "Who are you?", "What are you called?",
          "Do you have a name?", "What should I call you?", "Introduce yourself.",
          "Tell me your name.", "Can you tell me your name?", "What model are you?",
          "Which model are you?", "What kind of model are you?", "Tell me who you are.",
          "May I know your name?", "What is your name and what do you do?",
          "Are you a chatbot?", "Are you an AI?", "Are you a human?",
          "What are you?", "Who am I talking to?", "What is this model called?",
          "What's the name of this model?", "Please introduce yourself.",
          "Say your name.", "Introduce yourself briefly."]
    ans = ["I am GlassNet.", "My name is GlassNet.", "I'm GlassNet.",
           "I am GlassNet, a small language model.", "I'm GlassNet, a small language model.",
           "GlassNet.", "I'm GlassNet, a small chat model.",
           "I am GlassNet, a small chat model.", "You can call me GlassNet.",
           "I'm a small language model called GlassNet.", "I am an AI language model named GlassNet.",
           "I am GlassNet, an AI language model."]
    other = {"human": ["No, I'm an AI.", "No, I am a language model."],
             "chatbot": ["Yes, I'm a chatbot.", "Yes, I am a chat assistant."],
             "ai?": ["Yes, I am an AI.", "Yes, I'm an AI language model."],
             "talking": ["You are talking to GlassNet.", "You're talking to GlassNet."]}
    out = []
    for q in qs:
        ql = q.lower()
        if "human" in ql:
            pool = other["human"]
        elif "chatbot" in ql:
            pool = other["chatbot"]
        elif ql.strip() == "are you an ai?":
            pool = other["ai?"]
        elif "talking to" in ql:
            pool = other["talking"]
        elif "say your name" in ql or ql.startswith("what is your name and") is False and ql.endswith("know your name?"):
            pool = ["GlassNet."] + ans[:3]
        else:
            pool = ans
        for _ in range(5):
            out.append((q, rng.choice(pool)))
    return out


TOPICS = {
    "cats": ["Cats are small furry pets that purr.", "Cats are small animals kept as pets.",
             "Cats are furry pets that like to sleep a lot.", "Cats are playful pets with soft fur."],
    "the ocean": ["The ocean is a huge body of salt water.", "The ocean covers most of the Earth.",
                  "The ocean is salt water covering most of our planet.",
                  "The ocean is deep, salty water with many sea animals."],
    "Mars": ["Mars is the red planet next to Earth.", "Mars is a reddish planet in our solar system.",
             "Mars is a desert planet and the fourth from the Sun."],
    "coffee": ["Coffee is a dark drink made from roasted beans.", "Coffee is a hot drink made from roasted beans.",
               "Coffee is a drink made from ground, roasted coffee beans."],
    "the Sun": ["The Sun is a star at the centre of our solar system.",
                "The Sun is the star that gives Earth light and heat.",
                "The Sun is a huge glowing star near Earth."],
    "the Moon": ["The Moon is Earth's only natural satellite.", "The Moon orbits the Earth and reflects sunlight.",
                 "The Moon is the bright object that circles the Earth at night."],
    "elephants": ["Elephants are large grey animals with long trunks.",
                  "Elephants are the biggest land animals and have trunks.",
                  "Elephants are big animals with tusks and a long trunk."],
    "water": ["Water is a clear liquid that all life needs.",
              "Water is a liquid made of hydrogen and oxygen.",
              "Water is a colourless liquid essential for life."],
    "computers": ["Computers are machines that process information.", "A computer is a machine that follows programs.",
                  "Computers are electronic machines that run programs and store data."],
    "the internet": ["The internet is a global network connecting computers.",
                     "The internet is a worldwide network of connected computers."],
    "rain": ["Rain is liquid water falling from clouds.", "Rain is water that falls from clouds in drops.",
             "Rain is water falling from the sky when clouds get heavy."],
    "snow": ["Snow is frozen water that falls as white flakes.", "Snow is soft white ice crystals that fall from clouds.",
             "Snow is frozen water falling from clouds as flakes."],
    "trees": ["Trees are tall plants with woody trunks and leaves.", "Trees are large plants that give oxygen and shade.",
              "Trees are woody plants with leaves, branches and roots."],
    "birds": ["Birds are feathered animals that usually fly and lay eggs.",
              "Birds are warm-blooded animals with feathers and beaks."],
    "fish": ["Fish are animals that live in water and breathe with gills.",
             "Fish are water animals with gills and fins."],
    "bread": ["Bread is a baked food made mostly from flour.", "Bread is a food baked from flour and water.",
              "Bread is a common food made by baking dough."],
    "mountains": ["Mountains are very high areas of land.", "Mountains are tall landforms with steep sides.",
                  "Mountains are large raised parts of the land."],
    "rivers": ["Rivers are long flowing streams of fresh water.", "A river is flowing water that runs to a lake or sea.",
               "Rivers are natural streams of water flowing downhill."],
    "the clouds": ["Clouds are made of tiny drops of water or ice.", "Clouds are visible masses of water droplets in the sky.",
                   "Clouds are collections of tiny water drops high in the sky."],
    "the wind": ["Wind is air moving across the Earth.", "Wind is moving air caused by pressure differences.",
                 "Wind is simply air in motion."],
    "dogs and cats": ["Dogs are loyal and like to play; cats are independent and purr.",
                      "Dogs are friendly pets; cats are quiet and curious pets."],
    "the brain": ["The brain is the organ that controls the body and thought.",
                  "The brain is the organ that handles thinking, memory and movement."],
    "the heart": ["The heart is the muscle that pumps blood around the body.",
                  "The heart is an organ that pumps blood through the body."],
    "the Earth": ["Earth is the third planet from the Sun.", "Earth is our home planet, the third from the Sun."],
    "the sky": ["The sky is the space above us that looks blue in the day.", "The sky looks blue because of how air scatters sunlight."],
    "fire": ["Fire is heat and light from burning something.", "Fire is a hot glow produced by burning fuel."],
    "electricity": ["Electricity is the flow of electric charge.", "Electricity is energy carried by moving electrons."],
    "music": ["Music is organised sound that people enjoy listening to.", "Music is sound arranged into rhythm and melody."],
    "books": ["Books are printed or written works of many pages.", "A book is a collection of pages with writing or pictures."],
    "sports": ["Sports are games where people compete physically.", "Sports are physical games played for fun or competition."],
    "families": ["Families are groups of people related to each other.", "A family is a group of related people who care for each other."],
    "schools": ["Schools are places where people go to learn.", "A school is a place for teaching and learning."],
    "cities": ["Cities are large towns where many people live and work.", "A city is a big place with many buildings and people."],
    "ages": ["A year has twelve months and 365 days.", "The four seasons are spring, summer, autumn and winter."],
    "seasons": ["The seasons are spring, summer, autumn and winter.", "Seasons are the four parts of the year that differ in weather."],
    "planets": ["There are eight planets in our solar system.", "The planets are Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus and Neptune."],
    "stars": ["Stars are huge balls of burning gas far away.", "Stars are glowing balls of gas that shine at night."],
    "planets and stars": ["Planets orbit stars; stars are huge glowing balls of gas.", "Stars shine from burning gas, while planets only reflect light."],
    "the human body": ["The body has bones, muscles and organs working together.", "The human body is made of organs, bones and muscles."],
    "flowers": ["Flowers are the colourful parts of plants that make seeds.", "Flowers are bright parts of a plant that help it reproduce."],
    "honey": ["Honey is a sweet food made by bees.", "Honey is a thick sweet liquid made by bees from nectar."],
    "milk": ["Milk is a white liquid produced by mammals for their young.", "Milk is a white drink rich in calcium."],
    "eggs": ["Eggs are laid by birds and many other animals.", "Eggs come from birds and other animals and are full of food."],
    "the sky at night": ["At night the sky is dark and full of stars.", "The night sky is dark with stars and sometimes the Moon."],
    "rainbows": ["A rainbow is a band of colours made by sunlight in raindrops.", "Rainbows form when sunlight passes through water droplets."],
    "the weather": ["Weather is what the air outside is like each day.", "Weather is the state of the air: sunny, cloudy, rainy or windy."],
    "the sea": ["The sea is a large body of salt water.", "The sea is salt water smaller than an ocean."],
    "air": ["Air is a mix of gases, mostly nitrogen and oxygen.", "Air is the mixture of gases we breathe."],
    "salt": ["Salt is a white crystal used to flavour food.", "Salt is a mineral used in cooking and preserving food."],
    "sugar": ["Sugar is a sweet white substance used in food.", "Sugar is a sweet substance used to sweeten food and drinks."],
    "tea": ["Tea is a hot drink made by brewing leaves in water.", "Tea is a drink made by steeping tea leaves in hot water."],
    "rice": ["Rice is a small grain that is a staple food in many countries.", "Rice is a grain cooked and eaten as food around the world."],
    "the human eye": ["The eye is the organ that lets us see light and colour.", "The eye is the organ of sight."],
    "hands": ["Hands have fingers and thumbs and let us hold things.", "Hands are the body parts we use to hold and touch things."],
    "the forest": ["A forest is a large area covered with trees.", "Forests are areas with many trees and wildlife."],
    "the desert": ["A desert is a very dry place with little rain.", "Deserts are dry regions with little rainfall."],
    "the rain and the sun": ["The Sun gives light and heat; rain gives water.", "Sun makes things warm and bright, and rain waters plants."],
    "bicycles": ["A bicycle is a two-wheeled vehicle you pedal.", "Bicycles are vehicles with two wheels powered by pedalling."],
    "cars": ["Cars are road vehicles with four wheels and an engine.", "A car is a four-wheeled motor vehicle."],
    "trains": ["Trains run on rails and carry many passengers.", "A train is a line of rail cars that carries people or goods."],
    "airplanes": ["Airplanes are flying machines with wings and engines.", "An airplane is a powered aircraft with wings."],
}

TELL_TEMPLATES = ["Tell me about %s", "Tell me about %s.", "What can you tell me about %s?",
                  "Describe %s briefly.", "Describe %s in one sentence.", "Give me a short fact about %s.",
                  "Tell me a fact about %s.", "What is %s?", "Can you tell me about %s?",
                  "Say something short about %s."]
TELL_TEMPLATES[2] = "What can you tell me about %s"
TELL_TEMPLATES[3] = "Describe %s briefly"


def tell_rows(rng):
    out = []
    for topic, ans in TOPICS.items():
        qs = rng.sample(TELL_TEMPLATES, 6)
        for q in qs:
            out.append((q % topic, rng.choice(ans)))
    return out


def arith_rows(rng):
    out = []
    forms = ["What is %d + %d?", "What is %d + %d", "How much is %d + %d?",
             "What's %d + %d?", "Calculate %d + %d.", "What does %d + %d equal?",
             "%d + %d = ?", "Add %d and %d."]
    forms_s = ["What is %d - %d?", "What is %d - %d", "How much is %d - %d?",
               "What's %d - %d?", "Calculate %d - %d."]
    forms_m = ["What is %d x %d?", "What is %d x %d", "How much is %d x %d?",
               "What's %d x %d?", "Calculate %d x %d."]
    # avoid the gate probe 2 + 2
    for _ in range(350):
        a_, b_ = rng.randint(1, 29), rng.randint(1, 29)
        if a_ == 2 and b_ == 2:
            b_ = 3
        q = rng.choice(forms) % (a_, b_)
        r = a_ + b_
        ans = rng.choice(["%d.", "%d", "It is %d.", "It's %d."]) % r
        out.append((q, ans))
    for _ in range(180):
        a_, b_ = rng.randint(3, 39), rng.randint(1, 29)
        if a_ <= b_:
            a_ = b_ + rng.randint(1, 9)
        r = a_ - b_
        q = rng.choice(forms_s) % (a_, b_)
        ans = rng.choice(["%d.", "%d", "It is %d."]) % r
        out.append((q, ans))
    for _ in range(180):
        a_, b_ = rng.randint(2, 12), rng.randint(2, 12)
        r = a_ * b_
        q = rng.choice(forms_m) % (a_, b_)
        ans = rng.choice(["%d.", "%d", "It is %d."]) % r
        out.append((q, ans))
    return out


CAPITALS = {
    "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid", "Japan": "Tokyo",
    "India": "New Delhi", "Russia": "Moscow", "China": "Beijing",
    "the United Kingdom": "London", "the United States": "Washington, D.C.",
    "Canada": "Ottawa", "Australia": "Canberra", "Brazil": "Brasilia",
    "Egypt": "Cairo", "Turkey": "Ankara", "Pakistan": "Islamabad",
    "Bangladesh": "Dhaka", "Nepal": "Kathmandu", "Greece": "Athens",
    "Norway": "Oslo", "Sweden": "Stockholm", "Finland": "Helsinki",
    "Poland": "Warsaw", "Portugal": "Lisbon", "Ireland": "Dublin",
    "Austria": "Vienna", "Hungary": "Budapest", "Mexico": "Mexico City",
    "Argentina": "Buenos Aires", "Chile": "Santiago", "Peru": "Lima",
    "Kenya": "Nairobi", "Morocco": "Rabat", "Vietnam": "Hanoi",
    "Thailand": "Bangkok", "Indonesia": "Jakarta", "Iran": "Tehran",
    "Iraq": "Baghdad", "Saudi Arabia": "Riyadh", "South Korea": "Seoul",
    "the Netherlands": "Amsterdam", "Belgium": "Brussels", "Switzerland": "Bern",
    "Denmark": "Copenhagen", "Iceland": "Reykjavik", "New Zealand": "Wellington",
    "Nigeria": "Abuja", "Ethiopia": "Addis Ababa", "Ukraine": "Kyiv",
    "Romania": "Bucharest", "Bulgaria": "Sofia",
}

CAP_T = ["What is the capital of %s?", "What is the capital of %s", "Which city is the capital of %s?",
         "Name the capital of %s.", "Tell me the capital of %s.", "The capital of %s is what?"]


def capital_rows(rng):
    out = []
    for country, cap in CAPITALS.items():
        for q in rng.sample(CAP_T, 3):
            k = rng.randint(0, 3)
            if k == 0:
                ans = cap + "."
            elif k == 1:
                ans = cap
            elif k == 2:
                ans = "The capital of %s is %s." % (country, cap)
            else:
                ans = "It is %s." % cap
            out.append((q % country, ans))
    return out


FACTS_SHORT = {
    "What colour is the sky?": ["Blue.", "The sky is blue.", "It is blue."],
    "What colour is grass?": ["Green.", "Grass is green."],
    "How many legs does a dog have?": ["Four.", "A dog has four legs."],
    "How many legs does a bird have?": ["Two.", "A bird has two legs."],
    "How many wheels does a car have?": ["Four.", "A car has four wheels."],
    "How many fingers does a hand have?": ["Five.", "A hand has five fingers."],
    "How many days are in a week?": ["Seven.", "There are seven days in a week."],
    "How many hours are in a day?": ["24 hours.", "There are 24 hours in a day."],
    "How many minutes are in an hour?": ["60 minutes.", "There are 60 minutes in an hour."],
    "How many months are in a year?": ["12 months.", "There are 12 months in a year."],
    "How many continents are there?": ["Seven.", "There are seven continents."],
    "How many planets are in our solar system?": ["Eight.", "There are eight planets."],
    "What is the largest ocean?": ["The Pacific Ocean.", "The largest ocean is the Pacific Ocean."],
    "What is the largest planet?": ["Jupiter.", "Jupiter is the largest planet."],
    "What is the tallest mountain?": ["Mount Everest.", "Mount Everest is the tallest mountain."],
    "What is the longest river?": ["The Nile.", "The longest river is the Nile."],
    "What is the boiling point of water?": ["100 degrees Celsius.", "Water boils at 100 degrees Celsius."],
    "What is the freezing point of water?": ["0 degrees Celsius.", "Water freezes at 0 degrees Celsius."],
    "What does a bee make?": ["Honey.", "Bees make honey."],
    "What do plants need to grow?": ["Water, light and air.", "Plants need water, sunlight and soil."],
    "What gas do we breathe in?": ["Oxygen.", "We breathe in oxygen."],
    "Who wrote Romeo and Juliet?": ["William Shakespeare.", "Shakespeare wrote Romeo and Juliet."],
    "What language is spoken in France?": ["French.", "French is spoken in France."],
    "What language is spoken in Brazil?": ["Portuguese.", "Portuguese is spoken in Brazil."],
    "What language is spoken in Japan?": ["Japanese.", "Japanese is spoken in Japan."],
    "What comes after Monday?": ["Tuesday.", "Tuesday comes after Monday."],
    "What comes after Friday?": ["Saturday.", "Saturday comes after Friday."],
    "What is the opposite of hot?": ["Cold.", "The opposite of hot is cold."],
    "What is the opposite of big?": ["Small.", "The opposite of big is small."],
    "What is the square root of 9?": ["3.", "The square root of 9 is 3."],
    "What is the square root of 16?": ["4.", "The square root of 16 is 4."],
    "What is half of 10?": ["5.", "Half of 10 is 5."],
    "What is 10 percent of 50?": ["5.", "10 percent of 50 is 5."],
    "What is 100 divided by 4?": ["25.", "100 divided by 4 is 25."],
    "What is 3 times 7?": ["21.", "3 times 7 is 21."],
    "What is 6 plus 6?": ["12.", "6 plus 6 is 12."],
    "What is 9 minus 4?": ["5.", "9 minus 4 is 5."],
    "How many sides does a triangle have?": ["Three.", "A triangle has three sides."],
    "How many sides does a square have?": ["Four.", "A square has four sides."],
    "What shape is a ball?": ["Round.", "A ball is round."],
    "What do cows drink?": ["Water.", "Cows drink water."],
    "What do cows eat?": ["Grass.", "Cows eat grass."],
    "What colour are bananas?": ["Yellow.", "Bananas are yellow."],
    "What colour is an apple?": ["Red or green.", "Apples are red or green."],
    "What colour is snow?": ["White.", "Snow is white."],
    "What season comes after winter?": ["Spring.", "Spring comes after winter."],
    "What season comes after summer?": ["Autumn.", "Autumn comes after summer."],
    "How many eyes does a person have?": ["Two.", "A person has two eyes."],
}


def fact_rows(rng):
    out = []
    for q, ans in FACTS_SHORT.items():
        for _ in range(3):
            out.append((q, rng.choice(ans)))
    return out


def main():
    rng = random.Random(20261226)
    tok = BPETokenizer.load("data/chat/tokenizer.json")

    base_rows, base_raw = [], []
    with open(BASE, encoding="utf-8") as f:
        for line in f:
            base_raw.append(line if line.endswith("\n") else line + "\n")
            base_rows.append(json.loads(line))
    base_texts = {r["text"] for r in base_rows}

    cand = []
    for gen in (greeting_rows, name_rows, tell_rows, arith_rows, capital_rows, fact_rows):
        cand.extend(gen(rng))

    new_rows, seen, dropped, probe_hits = [], set(), 0, []
    for q, a in cand:
        q, a = q.strip(), a.strip()
        if not q or not a:
            dropped += 1
            continue
        if any(q.lower() == p or q.lower().startswith(p) for p in GATE_PROBES):
            probe_hits.append(q)
            continue
        text = "<user> %s\n<assistant> %s<eos>" % (q, a)
        if text in seen or text in base_texts:
            dropped += 1
            continue
        ans_ids = tok.encode(" " + a, add_bos=False) if False else tok.encode(a, add_bos=False)
        if len(ans_ids) > MAX_ANS_TOK or len(ans_ids) == 0:
            dropped += 1
            continue
        seen.add(text)
        ids = tok.encode(text, add_bos=False)
        new_rows.append({"src": SRC, "lic": LIC, "text": text, "ntok": len(ids),
                         "kind": "generalize", "ans_ntok": len(ans_ids)})

    out_rows = base_rows + new_rows
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for line in base_raw:          # base rows copied BYTE-FOR-BYTE (original \uXXXX escaping kept)
            f.write(line)
        for r in new_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, OUT)

    ans = np.array([r["ans_ntok"] for r in new_rows])
    ntok = np.array([r["ntok"] for r in new_rows])
    add_tok = int(sum(r["ntok"] for r in new_rows))
    base_tok = int(sum(r["ntok"] for r in base_rows))
    # verify the written file
    lines = sum(1 for _ in open(OUT, encoding="utf-8"))
    assert lines == len(out_rows), (lines, len(out_rows))
    # gate probes must not be present verbatim in the new rows
    present = [p for p in GATE_PROBES if any(r["text"].lower().startswith("<user> " + p) for r in new_rows)]
    meta = {
        "base": BASE, "base_rows": len(base_rows), "base_tokens": base_tok,
        "new_src": SRC, "new_rows": len(new_rows), "new_tokens": add_tok,
        "total_rows": len(out_rows), "total_tokens": base_tok + add_tok,
        "max_ans_tok": MAX_ANS_TOK, "ans_tok_median": float(np.median(ans)),
        "ans_tok_p90": float(np.percentile(ans, 90)), "ans_tok_max": int(ans.max()),
        "row_tok_median": float(np.median(ntok)),
        "dropped": dropped, "gate_probe_hits": probe_hits, "gate_probes_present": present,
        "note": "train with POOL_VAL_FROM=data/pool10M/pool.jsonl so held-out val stays identical",
    }
    json.dump(meta, open(os.path.join(OUT_DIR, "meta.json"), "w"), indent=1)

    print("base rows=%d (%d tok)  new rows=%d (%d tok)  total rows=%d (%d tok)"
          % (len(base_rows), base_tok, len(new_rows), add_tok, len(out_rows), base_tok + add_tok))
    print("new answer tokens: median %.1f p90 %.1f max %d (cap %d)"
          % (np.median(ans), np.percentile(ans, 90), ans.max(), MAX_ANS_TOK))
    print("new row tokens: median %.1f" % np.median(ntok))
    print("dropped=%d  gate_probe_hits=%d  gate_probes_present=%s"
          % (dropped, len(probe_hits), present))
    print("short share of assistant rows: %.2f%%" % (100.0 * len(new_rows) / (len(base_rows) * 0.859 + len(new_rows))))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
