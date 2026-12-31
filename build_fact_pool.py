#!/usr/bin/env python3
"""build_fact_pool.py - Build data/poolDIST/pool.jsonl for the DIST1 SFT arm.

Copies all rows of data/poolINTERPCTRL/pool.jsonl unchanged, then appends curated
short-fact rows (capitals across every continent, time/calendar, letters, square
roots 1..25, cubes 1..10, simple science & colours, opposites, animal facts,
polite chat, 30 "Tell me about X" entries, and 2-turn mini dialogues) using the
exact same JSON schema as the base pool.

Deduplicates internally and against existing rows by exact text (case-sensitive).
Never adds any arithmetic pair withheld in lens/runs/ANSWER-COV2-HELDOUT.json.
Idempotent: re-running deterministically rewrites data/poolDIST/pool.jsonl and
data/poolDIST/meta.json.
"""
from collections import Counter
import json
import os
import re
import sys

sys.path.insert(0, ".")
from bpe import BPETokenizer

BASE_POOL = "data/poolINTERPCTRL/pool.jsonl"
OUT_DIR = "data/poolDIST"
OUT_POOL = os.path.join(OUT_DIR, "pool.jsonl")
OUT_META = os.path.join(OUT_DIR, "meta.json")
HELD_OUT = "lens/runs/ANSWER-COV2-HELDOUT.json"
TOKENIZER_PATH = "data/chat/tokenizer.json"
LIC = "MIT (own hand-written, build_fact_pool.py 2026-12-31)"
BUILT_TAG = "2026-12-31 build_fact_pool.py"

# ---------------------------------------------------------------------------
# a) Countries and capitals (191 countries, every inhabited continent, ASCII)
# Note: multi-capital states (South Africa, Bolivia) omitted to stay single-answer.
# ---------------------------------------------------------------------------
CAPITALS = [
    # Europe (45)
    ("Albania", "Tirana"),
    ("Andorra", "Andorra la Vella"),
    ("Austria", "Vienna"),
    ("Belarus", "Minsk"),
    ("Belgium", "Brussels"),
    ("Bosnia and Herzegovina", "Sarajevo"),
    ("Bulgaria", "Sofia"),
    ("Croatia", "Zagreb"),
    ("Cyprus", "Nicosia"),
    ("Czechia", "Prague"),
    ("Denmark", "Copenhagen"),
    ("Estonia", "Tallinn"),
    ("Finland", "Helsinki"),
    ("France", "Paris"),
    ("Germany", "Berlin"),
    ("Greece", "Athens"),
    ("Hungary", "Budapest"),
    ("Iceland", "Reykjavik"),
    ("Ireland", "Dublin"),
    ("Italy", "Rome"),
    ("Latvia", "Riga"),
    ("Liechtenstein", "Vaduz"),
    ("Lithuania", "Vilnius"),
    ("Luxembourg", "Luxembourg City"),
    ("Malta", "Valletta"),
    ("Moldova", "Chisinau"),
    ("Monaco", "Monaco"),
    ("Montenegro", "Podgorica"),
    ("Netherlands", "Amsterdam"),
    ("North Macedonia", "Skopje"),
    ("Norway", "Oslo"),
    ("Poland", "Warsaw"),
    ("Portugal", "Lisbon"),
    ("Romania", "Bucharest"),
    ("Russia", "Moscow"),
    ("San Marino", "San Marino"),
    ("Serbia", "Belgrade"),
    ("Slovakia", "Bratislava"),
    ("Slovenia", "Ljubljana"),
    ("Spain", "Madrid"),
    ("Sweden", "Stockholm"),
    ("Switzerland", "Bern"),
    ("Ukraine", "Kyiv"),
    ("United Kingdom", "London"),
    ("Vatican City", "Vatican City"),
    # Asia (45)
    ("Afghanistan", "Kabul"),
    ("Armenia", "Yerevan"),
    ("Azerbaijan", "Baku"),
    ("Bahrain", "Manama"),
    ("Bangladesh", "Dhaka"),
    ("Bhutan", "Thimphu"),
    ("Brunei", "Bandar Seri Begawan"),
    ("Cambodia", "Phnom Penh"),
    ("China", "Beijing"),
    ("Georgia", "Tbilisi"),
    ("India", "New Delhi"),
    ("Indonesia", "Jakarta"),
    ("Iran", "Tehran"),
    ("Iraq", "Baghdad"),
    ("Japan", "Tokyo"),
    ("Jordan", "Amman"),
    ("Kazakhstan", "Astana"),
    ("Kuwait", "Kuwait City"),
    ("Kyrgyzstan", "Bishkek"),
    ("Laos", "Vientiane"),
    ("Lebanon", "Beirut"),
    ("Malaysia", "Kuala Lumpur"),
    ("Maldives", "Male"),
    ("Mongolia", "Ulaanbaatar"),
    ("Myanmar", "Naypyidaw"),
    ("Nepal", "Kathmandu"),
    ("North Korea", "Pyongyang"),
    ("Oman", "Muscat"),
    ("Pakistan", "Islamabad"),
    ("Philippines", "Manila"),
    ("Qatar", "Doha"),
    ("Saudi Arabia", "Riyadh"),
    ("Singapore", "Singapore"),
    ("South Korea", "Seoul"),
    ("Sri Lanka", "Sri Jayawardenepura Kotte"),
    ("Syria", "Damascus"),
    ("Tajikistan", "Dushanbe"),
    ("Thailand", "Bangkok"),
    ("Timor-Leste", "Dili"),
    ("Turkey", "Ankara"),
    ("Turkmenistan", "Ashgabat"),
    ("United Arab Emirates", "Abu Dhabi"),
    ("Uzbekistan", "Tashkent"),
    ("Vietnam", "Hanoi"),
    ("Yemen", "Sanaa"),
    # Africa (53)
    ("Algeria", "Algiers"),
    ("Angola", "Luanda"),
    ("Benin", "Porto-Novo"),
    ("Botswana", "Gaborone"),
    ("Burkina Faso", "Ouagadougou"),
    ("Burundi", "Gitega"),
    ("Cabo Verde", "Praia"),
    ("Cameroon", "Yaounde"),
    ("Central African Republic", "Bangui"),
    ("Chad", "N'Djamena"),
    ("Comoros", "Moroni"),
    ("Democratic Republic of the Congo", "Kinshasa"),
    ("Djibouti", "Djibouti"),
    ("Egypt", "Cairo"),
    ("Equatorial Guinea", "Malabo"),
    ("Eritrea", "Asmara"),
    ("Eswatini", "Mbabane"),
    ("Ethiopia", "Addis Ababa"),
    ("Gabon", "Libreville"),
    ("Ghana", "Accra"),
    ("Guinea", "Conakry"),
    ("Guinea-Bissau", "Bissau"),
    ("Ivory Coast", "Yamoussoukro"),
    ("Kenya", "Nairobi"),
    ("Lesotho", "Maseru"),
    ("Liberia", "Monrovia"),
    ("Libya", "Tripoli"),
    ("Madagascar", "Antananarivo"),
    ("Malawi", "Lilongwe"),
    ("Mali", "Bamako"),
    ("Mauritania", "Nouakchott"),
    ("Mauritius", "Port Louis"),
    ("Morocco", "Rabat"),
    ("Mozambique", "Maputo"),
    ("Namibia", "Windhoek"),
    ("Niger", "Niamey"),
    ("Nigeria", "Abuja"),
    ("Republic of the Congo", "Brazzaville"),
    ("Rwanda", "Kigali"),
    ("Sao Tome and Principe", "Sao Tome"),
    ("Senegal", "Dakar"),
    ("Seychelles", "Victoria"),
    ("Sierra Leone", "Freetown"),
    ("Somalia", "Mogadishu"),
    ("South Sudan", "Juba"),
    ("Sudan", "Khartoum"),
    ("Tanzania", "Dodoma"),
    ("The Gambia", "Banjul"),
    ("Togo", "Lome"),
    ("Tunisia", "Tunis"),
    ("Uganda", "Kampala"),
    ("Zambia", "Lusaka"),
    ("Zimbabwe", "Harare"),
    # North America and Caribbean (23)
    ("Antigua and Barbuda", "Saint John's"),
    ("Bahamas", "Nassau"),
    ("Barbados", "Bridgetown"),
    ("Belize", "Belmopan"),
    ("Canada", "Ottawa"),
    ("Costa Rica", "San Jose"),
    ("Cuba", "Havana"),
    ("Dominica", "Roseau"),
    ("Dominican Republic", "Santo Domingo"),
    ("El Salvador", "San Salvador"),
    ("Grenada", "Saint George's"),
    ("Guatemala", "Guatemala City"),
    ("Haiti", "Port-au-Prince"),
    ("Honduras", "Tegucigalpa"),
    ("Jamaica", "Kingston"),
    ("Mexico", "Mexico City"),
    ("Nicaragua", "Managua"),
    ("Panama", "Panama City"),
    ("Saint Kitts and Nevis", "Basseterre"),
    ("Saint Lucia", "Castries"),
    ("Saint Vincent and the Grenadines", "Kingstown"),
    ("Trinidad and Tobago", "Port of Spain"),
    ("United States", "Washington, D.C."),
    # South America (11)
    ("Argentina", "Buenos Aires"),
    ("Brazil", "Brasilia"),
    ("Chile", "Santiago"),
    ("Colombia", "Bogota"),
    ("Ecuador", "Quito"),
    ("Guyana", "Georgetown"),
    ("Paraguay", "Asuncion"),
    ("Peru", "Lima"),
    ("Suriname", "Paramaribo"),
    ("Uruguay", "Montevideo"),
    ("Venezuela", "Caracas"),
    # Oceania (14)
    ("Australia", "Canberra"),
    ("Fiji", "Suva"),
    ("Kiribati", "Tarawa"),
    ("Marshall Islands", "Majuro"),
    ("Micronesia", "Palikir"),
    ("Nauru", "Yaren"),
    ("New Zealand", "Wellington"),
    ("Palau", "Ngerulmud"),
    ("Papua New Guinea", "Port Moresby"),
    ("Samoa", "Apia"),
    ("Solomon Islands", "Honiara"),
    ("Tonga", "Nuku'alofa"),
    ("Tuvalu", "Funafuti"),
    ("Vanuatu", "Port Vila"),
]

# ---------------------------------------------------------------------------
# b) Time, days, and calendar facts
# ---------------------------------------------------------------------------
TIME_QA = [
    (["How many days are in a week?", "How many days in a week?", "How many days are there in a week?", "How many days does a week have?"],
     ["7.", "Seven.", "There are 7 days in a week.", "It is 7."]),
    (["How many days are in a month?", "How many days in a month?"],
     ["About 30 days.", "Usually 30 or 31 days."]),
    (["How many days are in a year?", "How many days in a year?", "How many days are there in a year?"],
     ["365.", "There are 365 days in a year."]),
    (["How many days are in a leap year?", "How many days in a leap year?"],
     ["366.", "There are 366 days in a leap year."]),
    (["How many days are in February?", "How many days in February?"],
     ["28, or 29 in a leap year."]),
    (["How many months are in a year?", "How many months in a year?", "How many months are there in a year?"],
     ["12.", "There are 12 months in a year."]),
    (["How many hours are in a day?", "How many hours in a day?", "How many hours are there in a day?"],
     ["24.", "There are 24 hours in a day."]),
    (["How many minutes are in an hour?", "How many minutes in an hour?", "How many minutes are there in an hour?"],
     ["60.", "There are 60 minutes in an hour."]),
    (["How many seconds are in a minute?", "How many seconds in a minute?", "How many seconds are there in a minute?"],
     ["60.", "There are 60 seconds in a minute."]),
    (["How many weeks are in a year?", "How many weeks in a year?", "How many weeks are there in a year?"],
     ["52.", "There are 52 weeks in a year."]),
    (["How many seasons are in a year?", "How many seasons are there in a year?"],
     ["Four: spring, summer, autumn, and winter."]),
    (["List the days of the week in order.", "What are the days of the week in order?", "What are the days of the week?"],
     ["Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday."]),
    (["List the months of the year in order.", "What are the months of the year in order?", "Name the months in order."],
     ["January, February, March, April, May, June, July, August, September, October, November, December."]),
    (["What day comes after Monday?"], ["Tuesday."]),
    (["What day comes after Tuesday?"], ["Wednesday."]),
    (["What day comes after Wednesday?"], ["Thursday."]),
    (["What day comes after Thursday?"], ["Friday."]),
    (["What day comes after Friday?"], ["Saturday."]),
    (["What day comes after Saturday?"], ["Sunday."]),
    (["What day comes after Sunday?"], ["Monday."]),
]

# ---------------------------------------------------------------------------
# c) Letters, science, colours, opposites, animals
# ---------------------------------------------------------------------------
LETTER_WORDS = [
    "cat", "dog", "sun", "moon", "book", "tree", "star", "water",
    "apple", "house", "river", "ocean", "earth", "cloud", "chair",
    "bread", "music", "smile", "hello", "planet", "school", "flower",
    "banana", "orange", "garden", "yellow", "purple", "winter", "summer",
]

SCIENCE_QA = [
    # Water phase changes
    (["What is the boiling point of water in Celsius?", "At what temperature does water boil in Celsius?"],
     ["100 degrees Celsius.", "It is 100 degrees Celsius."]),
    (["What is the boiling point of water in Fahrenheit?", "At what temperature does water boil in Fahrenheit?"],
     ["212 degrees Fahrenheit.", "It is 212 degrees Fahrenheit."]),
    (["What is the freezing point of water in Celsius?", "At what temperature does water freeze in Celsius?"],
     ["0 degrees Celsius.", "It is 0 degrees Celsius."]),
    (["What is the freezing point of water in Fahrenheit?", "At what temperature does water freeze in Fahrenheit?"],
     ["32 degrees Fahrenheit.", "It is 32 degrees Fahrenheit."]),
    # Physics / space
    (["What is the speed of light?", "Approximately what is the speed of light?"],
     ["About 300,000 kilometers per second.", "About 186,000 miles per second."]),
    (["List the planets in order from the Sun.", "What are the planets in order?", "Name the planets in order from the Sun."],
     ["Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune."]),
    (["How many planets are in our solar system?", "How many planets orbit the Sun?"],
     ["8.", "There are 8 planets."]),
    (["What is the closest planet to the Sun?"], ["Mercury."]),
    (["What is the largest planet in our solar system?"], ["Jupiter."]),
    (["What is the smallest planet in our solar system?"], ["Mercury."]),
    (["Which planet is called the Red Planet?"], ["Mars."]),
    (["Which planet is famous for its rings?"], ["Saturn."]),
    (["What is the nearest star to Earth?"], ["The Sun."]),
    (["What is Earth's natural satellite?"], ["The Moon."]),
    (["What keeps planets orbiting the Sun?"], ["Gravity."]),
    (["What does the Sun give us?"], ["Light and heat."]),
    # Earth / geography
    (["How many continents are there on Earth?", "How many continents are there?", "How many continents exist?"],
     ["7.", "There are 7 continents."]),
    (["Name the seven continents.", "List the continents."],
     ["Asia, Africa, North America, South America, Antarctica, Europe, Australia."]),
    (["How many oceans are there on Earth?", "How many oceans are there?"],
     ["5.", "There are 5 oceans."]),
    (["Name the five oceans.", "List the oceans."],
     ["Pacific, Atlantic, Indian, Southern, Arctic."]),
    (["What is the largest ocean on Earth?"], ["The Pacific Ocean."]),
    (["What is the tallest mountain on Earth?"], ["Mount Everest."]),
    # Chemistry / biology / body
    (["What is the chemical formula for water?", "What is water made of?"],
     ["H2O.", "Hydrogen and oxygen."]),
    (["What is the chemical formula for carbon dioxide?"], ["CO2."]),
    (["What is the chemical formula for table salt?"], ["NaCl."]),
    (["What are the three main states of matter?"], ["Solid, liquid, and gas."]),
    (["What gas do humans breathe in to live?", "Which gas do humans need to breathe?"],
     ["Oxygen."]),
    (["What gas do plants take in?", "What gas do plants absorb from the air?"],
     ["Carbon dioxide."]),
    (["What is the main gas in Earth's air?"], ["Nitrogen."]),
    (["What do plants need to grow?"], ["Sunlight, water, and soil."]),
    (["How many bones are in the adult human body?"], ["206."]),
    (["What does the heart do?"], ["It pumps blood around the body."]),
    (["What do the lungs do?"], ["They help us breathe."]),
    (["What does the brain do?"], ["It thinks and controls the body."]),
    # Geometry / basic measurement
    (["How many sides does a triangle have?"], ["3.", "It has 3 sides."]),
    (["How many sides does a square have?"], ["4.", "It has 4 sides."]),
    (["How many sides does a pentagon have?"], ["5.", "It has 5 sides."]),
    (["How many sides does a hexagon have?"], ["6.", "It has 6 sides."]),
    (["How many sides does an octagon have?"], ["8.", "It has 8 sides."]),
    (["How many legs does a spider have?"], ["8."]),
    (["How many legs does an insect have?"], ["6."]),
    (["What does a thermometer measure?"], ["Temperature."]),
    (["What does a clock measure?"], ["Time."]),
    (["What does a ruler measure?"], ["Length."]),
    (["What does a scale measure?"], ["Weight."]),
    # Colours
    (["What are the primary colours?", "What are the primary colors?"],
     ["Red, blue, and yellow."]),
    (["What are the primary colors of light?", "What are the primary colours of light?"],
     ["Red, green, and blue."]),
    (["What color do red and blue make?", "What colour do you get by mixing red and blue?"],
     ["Purple."]),
    (["What color do red and yellow make?", "What colour do you get by mixing red and yellow?"],
     ["Orange."]),
    (["What color do blue and yellow make?", "What colour do you get by mixing blue and yellow?"],
     ["Green."]),
    (["What color do black and white make?"], ["Gray."]),
    (["What color do red and white make?"], ["Pink."]),
    (["What color is grass?", "What colour is grass?"], ["Green."]),
    (["What color is snow?", "What colour is snow?"], ["White."]),
    (["What color is the sky on a clear day?", "What colour is a clear sky?"], ["Blue."]),
    (["What color is a ripe banana?"], ["Yellow."]),
    (["What color is coal?"], ["Black."]),
    (["How many colors are in a rainbow?", "How many colours are in a rainbow?"], ["7."]),
]

OPPOSITES = [
    ("hot", "cold"), ("big", "small"), ("tall", "short"), ("fast", "slow"),
    ("happy", "sad"), ("light", "dark"), ("heavy", "light"), ("hard", "soft"),
    ("wet", "dry"), ("open", "closed"), ("up", "down"), ("left", "right"),
    ("front", "back"), ("near", "far"), ("early", "late"), ("young", "old"),
    ("new", "old"), ("good", "bad"), ("loud", "quiet"), ("full", "empty"),
    ("rich", "poor"), ("strong", "weak"), ("clean", "dirty"), ("high", "low"),
    ("wide", "narrow"), ("thick", "thin"), ("deep", "shallow"), ("sweet", "sour"),
    ("sharp", "dull"), ("start", "stop"), ("win", "lose"), ("push", "pull"),
    ("day", "night"), ("true", "false"), ("easy", "hard"), ("long", "short"),
    ("warm", "cool"), ("bright", "dim"), ("inside", "outside"), ("buy", "sell"),
]

ANIMAL_SOUNDS = [
    ("dog", "bark"), ("cat", "meow"), ("cow", "moo"), ("duck", "quack"),
    ("lion", "roar"), ("sheep", "baa"), ("pig", "oink"), ("horse", "neigh"),
    ("frog", "ribbit"), ("bee", "buzz"), ("owl", "hoot"), ("snake", "hiss"),
    ("bird", "chirp"), ("rooster", "crow"), ("wolf", "howl"), ("mouse", "squeak"),
    ("donkey", "bray"), ("elephant", "trumpet"), ("monkey", "chatter"),
    ("bear", "growl"), ("turkey", "gobble"), ("crow", "caw"),
]

ANIMAL_FACTS = [
    (["What do bees make?", "What do bees produce?"], ["Honey."]),
    (["What do cows give?", "What do cows give us?", "What do cows produce?"], ["Milk."]),
    (["What do chickens lay?", "What do hens lay?"], ["Eggs."]),
    (["What do sheep give?", "What do sheep give us?"], ["Wool."]),
    (["What do birds do?"], ["They fly."]),
    (["What do fish do?"], ["They swim."]),
    (["What do frogs do?"], ["They jump."]),
    (["What do horses do?"], ["They run."]),
    (["What do squirrels eat?"], ["Nuts and seeds."]),
    (["What do rabbits eat?"], ["Carrots and leafy plants."]),
    (["What do pandas eat?"], ["Bamboo."]),
    (["What do caterpillars turn into?"], ["Butterflies."]),
    (["What is a baby dog called?"], ["A puppy."]),
    (["What is a baby cat called?"], ["A kitten."]),
    (["What is a baby cow called?"], ["A calf."]),
    (["What is a baby sheep called?"], ["A lamb."]),
    (["What is a baby horse called?"], ["A foal."]),
    (["What is a baby duck called?"], ["A duckling."]),
    (["What is a baby lion called?"], ["A cub."]),
    (["What is a baby frog called?"], ["A tadpole."]),
]

# ---------------------------------------------------------------------------
# d) Polite chat
# ---------------------------------------------------------------------------
POLITE_QA = [
    (["Thank you", "Thank you.", "Thank you!", "thank you"],
     ["You're welcome.", "You're welcome! Happy to help."]),
    (["Thanks", "Thanks!", "thanks"],
     ["You're welcome.", "Anytime!"]),
    (["Thanks a lot", "Thanks a lot!", "Thank you very much", "Thank you very much.", "Thanks so much!"],
     ["You're welcome.", "My pleasure!"]),
    (["Good morning", "Good morning!", "good morning"],
     ["Good morning! How can I help?", "Good morning!"]),
    (["Good afternoon", "Good afternoon!"],
     ["Good afternoon! How can I help?"]),
    (["Good evening", "Good evening!"],
     ["Good evening! How can I help?"]),
    (["Good night", "Good night!", "good night"],
     ["Good night! Sleep well.", "Good night!"]),
    (["How are you?", "How are you", "how are you?"],
     ["I'm doing well, thank you. How are you?", "I'm fine, thank you!"]),
    (["How are you doing?"],
     ["I'm doing great, thanks for asking."]),
    (["Sorry", "Sorry.", "I'm sorry", "I am sorry."],
     ["No problem.", "That's okay."]),
    (["Excuse me", "Excuse me."],
     ["Yes, how can I help?"]),
    (["Please", "Please help me.", "Could you please help me?"],
     ["Of course, how can I help?"]),
    (["Goodbye", "Goodbye!", "Bye", "Bye!", "See you later"],
     ["Goodbye! Have a great day.", "Bye! Take care."]),
    (["Nice to meet you", "Nice to meet you."],
     ["Nice to meet you too."]),
    (["Have a nice day", "Have a good day!"],
     ["Thank you, you too!"]),
    (["You're welcome", "You are welcome."],
     ["Thank you!"]),
    (["Can you help me?"],
     ["Yes, what do you need?"]),
]

# ---------------------------------------------------------------------------
# e) 30 "Tell me about X" entries (one short factual sentence, <= 18 words)
# ---------------------------------------------------------------------------
ABOUT_SUBJECTS = [
    ("dogs", "Dogs are loyal pets that people love and care for."),
    ("cats", "Cats are furry pets that like to sleep and play."),
    ("cows", "Cows are farm animals that eat grass and give milk."),
    ("horses", "Horses are strong animals used for riding and farm work."),
    ("bees", "Bees are insects that visit flowers and make honey."),
    ("birds", "Birds have feathers, wings, and beaks."),
    ("fish", "Fish live in water and swim using their fins."),
    ("elephants", "Elephants are large land animals with long trunks."),
    ("lions", "Lions are big wild cats that live in groups."),
    ("rain", "Rain is water that falls down from clouds."),
    ("snow", "Snow is frozen rain that falls as white flakes."),
    ("the sun", "The Sun is a star that gives Earth light."),
    ("the moon", "The Moon moves around Earth and shines at night."),
    ("stars", "Stars are huge balls of hot gas in space."),
    ("the Earth", "Earth is our home planet with land and oceans."),
    ("water", "Water is a clear liquid all living things need."),
    ("trees", "Trees are tall plants that give us shade and air."),
    ("flowers", "Flowers are bright parts of plants that make seeds."),
    ("cars", "Cars are vehicles that carry people along roads."),
    ("bicycles", "Bicycles have two wheels and move when you pedal."),
    ("trains", "Trains run on tracks to move people and goods."),
    ("airplanes", "Airplanes have wings and fly people far away."),
    ("books", "Books have pages filled with stories and facts."),
    ("music", "Music is made of sounds arranged into songs."),
    ("fire", "Fire gives off heat and light when things burn."),
    ("clouds", "Clouds are groups of tiny water drops in the sky."),
    ("rivers", "Rivers are streams of fresh water flowing to the sea."),
    ("mountains", "Mountains are very tall landforms high above the ground."),
    ("bread", "Bread is a baked food made from flour and water."),
    ("clocks", "Clocks measure time in hours, minutes, and seconds."),
]

# ---------------------------------------------------------------------------
# f) 12 two-turn mini dialogues (<eos>\n<user> between turns)
# Double-checked against lens/runs/ANSWER-COV2-HELDOUT.json (no withheld pairs!)
# ---------------------------------------------------------------------------
DIALOGUES_2T = [
    ("What is 3 + 4?", "It is 7.", "What is 7 + 7?", "It is 14."),
    ("What is 5 + 6?", "It is 11.", "What is 11 + 2?", "It is 13."),
    ("What is 4 x 5?", "It is 20.", "What is 6 x 3?", "It is 18."),
    ("What is the capital of France?", "It is Paris.", "What is the capital of Japan?", "It is Tokyo."),
    ("What is the capital of Germany?", "It is Berlin.", "What is the capital of Italy?", "It is Rome."),
    ("How many days are in a week?", "There are 7 days in a week.", "How many months are in a year?", "There are 12 months in a year."),
    ("How many hours are in a day?", "There are 24 hours in a day.", "How many minutes are in an hour?", "There are 60 minutes in an hour."),
    ("What do bees make?", "Honey.", "What do cows give?", "Milk."),
    ("What is the opposite of hot?", "Cold.", "What is the opposite of big?", "Small."),
    ("What color is grass?", "Green.", "What color is snow?", "White."),
    ("Good morning!", "Good morning! How can I help?", "Thank you!", "You're welcome."),
    ("Tell me about dogs.", "Dogs are loyal pets that people love.", "Tell me about cats.", "Cats are furry pets that like to sleep."),
]

# Regex checks to ensure NO new row uses a withheld add/mul pair expression.
_ADD_RE = re.compile(r"\b(\d+)\s*\+\s*(\d+)\b")
_MUL_RE = re.compile(r"\b(\d+)\s*(?:x|\*|times)\s*(\d+)\b", re.IGNORECASE)


def load_held_pairs(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    held_add = {(a, b) for a, b, _ in data["add"]}
    held_mul = {(a, b) for a, b, _ in data["mul"]}
    return held_add, held_mul


def check_no_held_pair(text, held_add, held_mul):
    for a_s, b_s in _ADD_RE.findall(text):
        a, b = int(a_s), int(b_s)
        if (a, b) in held_add:
            raise AssertionError(f"Held-out addition pair ({a}, {b}) found in: {text!r}")
    for a_s, b_s in _MUL_RE.findall(text):
        a, b = int(a_s), int(b_s)
        if (a, b) in held_mul:
            raise AssertionError(f"Held-out multiplication pair ({a}, {b}) found in: {text!r}")


def main():
    assert len(CAPITALS) >= 120, f"Expected >=120 capitals, got {len(CAPITALS)}"
    seen_countries = set()
    for country, _ in CAPITALS:
        key = country.lower()
        assert key not in seen_countries, f"Duplicate country: {country}"
        seen_countries.add(key)

    held_add, held_mul = load_held_pairs(HELD_OUT)
    tok = BPETokenizer.load(TOKENIZER_PATH)

    # 1. Read base pool unchanged
    base_lines = []
    existing_texts = set()
    with open(BASE_POOL, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            base_lines.append(line)
            existing_texts.add(json.loads(line)["text"])

    base_rows = len(base_lines)

    # 2. Generate new rows
    new_rows = []
    skipped_dups = 0
    long_answers = []

    def add_single(q, a, kind):
        nonlocal skipped_dups
        text = f"<user> {q}\n<assistant> {a}<eos>"
        if text in existing_texts:
            skipped_dups += 1
            return False
        check_no_held_pair(text, held_add, held_mul)
        ntok = len(tok.encode(text, add_bos=False))
        ans_ntok = len(tok.encode(a, add_bos=False))
        if ans_ntok > 18:
            long_answers.append((kind, a, ans_ntok))
        existing_texts.add(text)
        new_rows.append({
            "src": "short-direct",
            "lic": LIC,
            "text": text,
            "ntok": ntok,
            "kind": kind,
            "ans_ntok": ans_ntok,
        })
        return True

    def add_dialogue_2t(q1, a1, q2, a2, kind="dialogue-2t"):
        nonlocal skipped_dups
        text = f"<user> {q1}\n<assistant> {a1}<eos>\n<user> {q2}\n<assistant> {a2}<eos>"
        if text in existing_texts:
            skipped_dups += 1
            return False
        check_no_held_pair(text, held_add, held_mul)
        assert a1.strip().lower() != a2.strip().lower(), f"Repeated answer in dialogue: {a1!r}"
        ntok = len(tok.encode(text, add_bos=False))
        a1_ntok = len(tok.encode(a1, add_bos=False))
        a2_ntok = len(tok.encode(a2, add_bos=False))
        ans_ntok = a1_ntok + a2_ntok
        if a1_ntok > 18 or a2_ntok > 18:
            long_answers.append((kind, f"{a1} || {a2}", max(a1_ntok, a2_ntok)))
        existing_texts.add(text)
        new_rows.append({
            "src": "short-direct",
            "lic": LIC,
            "text": text,
            "ntok": ntok,
            "kind": kind,
            "ans_ntok": ans_ntok,
        })
        return True

    # a) Capitals: 2 phrasings x 2 answer styles = 4 rows per country
    for country, capital in CAPITALS:
        for q in (
            f"What is the capital of {country}?",
            f"What's the capital city of {country}?",
        ):
            for a in (f"It is {capital}.", f"{capital}."):
                add_single(q, a, "fact-capital")

    # b) Time / days / calendar
    for qs, ans_list in TIME_QA:
        for q in qs:
            for a in ans_list:
                add_single(q, a, "fact-time")

    # c1) Letters
    for qs, ans_list in [
        (["How many letters are in the English alphabet?", "How many letters are in the alphabet?"],
         ["26.", "There are 26 letters."]),
        (["How many vowels are in the English alphabet?", "How many vowels are there in English?"],
         ["5.", "A, E, I, O, and U."]),
        (["How many consonants are in the English alphabet?"],
         ["21."]),
    ]:
        for q in qs:
            for a in ans_list:
                add_single(q, a, "fact-letters")

    for word in LETTER_WORDS:
        n_let = len(word)
        add_single(f"How many letters are in the word {word}?", f"{n_let}.", "fact-letters")
        add_single(f"How many letters are in {word}?", f"It has {n_let} letters.", "fact-letters")

    # c2) Square roots 1..25 (x^2) - strictly inverse sqrt phrasing, never x*x
    for n in range(1, 26):
        sq = n * n
        for q in (
            f"What is the square root of {sq}?",
            f"What is sqrt({sq})?",
        ):
            for a in (f"It is {n}.", f"{n}."):
                add_single(q, a, "fact-sqrt")

    # c3) Cubes 1..10
    for n in range(1, 11):
        cu = n * n * n
        for q in (
            f"What is {n} cubed?",
            f"What is the cube of {n}?",
        ):
            for a in (f"It is {cu}.", f"{cu}."):
                add_single(q, a, "fact-cube")
        add_single(f"What is the cube root of {cu}?", f"{n}.", "fact-cube")

    # c4) Simple science & colours
    for qs, ans_list in SCIENCE_QA:
        for q in qs:
            for a in ans_list:
                add_single(q, a, "fact-science")

    # c5) Opposites
    for w1, w2 in OPPOSITES:
        add_single(f"What is the opposite of {w1}?", f"{w2.capitalize()}.", "fact-opposite")
        add_single(f"What is the opposite of {w2}?", f"{w1.capitalize()}.", "fact-opposite")

    # c6) Animal sounds & facts
    for animal, sound in ANIMAL_SOUNDS:
        add_single(f"What sound does a {animal} make?", f"A {animal} says {sound}.", "fact-animal")
        add_single(f"What sound does a {animal} make?", f"{sound.capitalize()}.", "fact-animal")
    for qs, ans_list in ANIMAL_FACTS:
        for q in qs:
            for a in ans_list:
                add_single(q, a, "fact-animal")

    # d) Polite chat
    for qs, ans_list in POLITE_QA:
        for q in qs:
            for a in ans_list:
                add_single(q, a, "polite")

    # e) "Tell me about X" (30 everyday subjects, max 18 words)
    assert len(ABOUT_SUBJECTS) == 30, f"Expected 30 about subjects, got {len(ABOUT_SUBJECTS)}"
    for subj, sentence in ABOUT_SUBJECTS:
        wcount = len(sentence.split())
        assert wcount <= 18, f"Sentence > 18 words ({wcount}) for {subj}: {sentence!r}"
        add_single(f"Tell me about {subj}.", sentence, "fact-about")
        add_single(f"Tell me about {subj}", sentence, "fact-about")

    # f) 2-turn mini dialogues
    assert 8 <= len(DIALOGUES_2T) <= 12, f"Expected 8..12 dialogues, got {len(DIALOGUES_2T)}"
    for q1, a1, q2, a2 in DIALOGUES_2T:
        add_dialogue_2t(q1, a1, q2, a2)

    if long_answers:
        print(f"WARNING: {len(long_answers)} answer(s) exceeded 18 tokens:")
        for kind, ans, n in long_answers:
            print(f"  [{kind}] ({n} tok): {ans}")

    # 3. Write output deterministically
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_POOL, "w", encoding="utf-8") as w:
        for line in base_lines:
            w.write(line + "\n")
        for r in new_rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_kind = dict(sorted(Counter(r["kind"] for r in new_rows).items()))
    new_ntok = sum(r["ntok"] for r in new_rows)
    meta = {
        "built": BUILT_TAG,
        "base_pool": BASE_POOL,
        "base_rows": base_rows,
        "new_rows": len(new_rows),
        "by_kind": by_kind,
        "total_rows": base_rows + len(new_rows),
        "new_ntok": new_ntok,
        "skipped_duplicates": skipped_dups,
        "held_out_checked": HELD_OUT,
        "capitals_count": len(CAPITALS),
        "about_subjects_count": len(ABOUT_SUBJECTS),
        "dialogues_2t_count": len(DIALOGUES_2T),
    }
    with open(OUT_META, "w", encoding="utf-8") as w:
        json.dump(meta, w, indent=1)
        w.write("\n")

    # 4. Print summary & spot-checks
    print(f"Base rows copied: {base_rows}")
    print(f"New rows added:   {len(new_rows)} (skipped duplicates: {skipped_dups})")
    print(f"Total rows:       {base_rows + len(new_rows)}")
    print(f"New tokens:       {new_ntok}")
    print("Counts by kind:")
    for k, v in by_kind.items():
        print(f"  {k:16s} {v}")

    print("\nCapitals spot-check (10 entries):")
    step = max(1, len(CAPITALS) // 10)
    for i in range(0, len(CAPITALS), step):
        if i // step >= 10:
            break
        c, cap = CAPITALS[i]
        print(f"  {c} -> {cap}")

    print("\nSample new rows (10 entries, across kinds):")
    sample_kinds = [
        "fact-capital",
        "fact-time",
        "fact-letters",
        "fact-sqrt",
        "fact-science",
        "fact-opposite",
        "fact-animal",
        "polite",
        "fact-about",
        "dialogue-2t",
    ]
    first_by_kind = {}
    for r in new_rows:
        if r["kind"] not in first_by_kind:
            first_by_kind[r["kind"]] = r
    for k in sample_kinds:
        if k in first_by_kind:
            print(" ", json.dumps(first_by_kind[k], ensure_ascii=False))


if __name__ == "__main__":
    main()
