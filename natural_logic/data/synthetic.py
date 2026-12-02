"""The synthetic corpus: template sentences whose relations are computed exactly.

    python -m natural_logic.data.synthetic     # -> data/builds/synthetic/{train,dev,test}.jsonl

Every sentence carries a formula over atoms. An atom is a set of worlds inside one
scene, a single uncertain fact (a birthplace, the animals seen on a safari, a count,
an ordering of three people, the result of a match). Scenes are independent, so a
compound sentence can mix facts from two scenes, and the relation of a pair is
computed exactly from the truth vectors of the two formulas over all joint Venn
regions of the atoms involved. Every scene has an explicit "other" world, so no
two values are exhaustive by accident, and pairs where a sentence is a tautology or
a contradiction are discarded.

The families (the source of a row is synth-<family>:<template>):

    unique-lexical        one value out of a finite set (birthplace, rank, time)
    existential-lexical   which items of a set are present (pets adopted, instruments played)
    count                 a number
    quantifier            how many of n individuals have a property
    comparative-order     an ordering of two or three people or objects
    match                 the result of a game between two teams
    compound              conjunctions, disjunctions and negations across two scenes

Train and dev share templates; test has its own templates (the last fifth of every
template list) and its own names. 8,000 train, 1,000 dev and 1,000 test pairs per
relation.
"""
import collections
import itertools
import json
import os
import random
import re

from .. import paths

SEED = 11
PER_TRAIN, PER_EVAL = 8000, 1000
R = random.Random(SEED)

LABELS = ["equivalence", "forward", "reverse", "negation", "alternation", "cover", "independence"]
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()

def num(k):
    return WORDS[k] if k <= 12 and R.random() < 0.65 else str(k)

LOWER_OK = {"The", "All", "Every", "Each", "None", "Not", "At", "Exactly", "More", "Most", "Fewer",
            "Some", "Both", "There", "It", "One", "Either", "Neither", "No", "On", "In", "Among",
            "Before", "What", "A", "An", "Lions", "Zebras", "Oil", "Bronze", "Marble", "Watercolors",
            "Photographs", "Paintings", "Sculptures", "Giraffes", "Elephants", "Flamingos",
            "Crocodiles", "Birds", "Mammals", "Reptiles", "Leopards", "Hippos", "Someone", "From", "Behind", "According", "For", "Wild"}
def lcf(s):
    w = s.split(" ", 1)[0]
    return s[0].lower() + s[1:] if w in LOWER_OK else s
def cap(s): return s[0].upper() + s[1:]
def strip_dot(s): return s[:-1] if s.endswith(".") else s
def bits(it):
    m = 0
    for i in it: m |= 1 << i
    return m

NAMES = {"train": [("Mia", "her"), ("Leo", "his"), ("Nadia", "her"), ("Omar", "his"), ("Sofia", "her"),
                   ("Jonas", "his"), ("Priya", "her"), ("Tomás", "his"), ("Clara", "her"), ("Kenji", "his"),
                   ("Amara", "her"), ("Felix", "his"), ("Lucia", "her"), ("Ravi", "his"), ("Hannah", "her"),
                   ("Mateo", "his"), ("Elif", "her"), ("David", "his"), ("Ingrid", "her"), ("Samuel", "his"),
                   ("Aisha", "her"), ("Bruno", "his"), ("Chloe", "her"), ("Dmitri", "his"), ("Esther", "her"),
                   ("Farid", "his"), ("Grace", "her"), ("Henrik", "his"), ("Iris", "her"), ("Jamal", "his"),
                   ("Keiko", "her"), ("Liam", "his"), ("Marta", "her"), ("Nikhil", "his"), ("Olga", "her"),
                   ("Pedro", "his"), ("Rosa", "her"), ("Stefan", "his"), ("Tara", "her"), ("Victor", "his")],
         "test":  [("Zara", "her"), ("Hugo", "his"), ("Yuki", "her"), ("Idris", "his"), ("Greta", "her"),
                   ("Pablo", "his"), ("Noor", "her"), ("Anton", "his"), ("Selma", "her"), ("Wei", "his"),
                   ("Lena", "her"), ("Kofi", "his")]}

def split_list(lst, split):
    cut = max(1, min(len(lst) - 1, int(round(len(lst) * 0.8))))
    return lst[:cut] if split == "train" else lst[cut:]

# =============================================================================
# Formula engine
# =============================================================================
SID = itertools.count()

class Scene:
    def __init__(self, full, family):
        self.id, self.full, self.family = next(SID), full, family

def atom(scene, mask): return ("a", scene.id, scene.full, mask)
def NOT(f): return ("not", f)
def AND(f, g): return ("and", f, g)

def atoms_of(f, out):
    if f[0] == "a": out.add((f[1], f[2], f[3]))
    else:
        for g in f[1:]: atoms_of(g, out)
    return out

def truth_vector(fs):
    """Truth vectors of formulas fs over all (nonempty) joint Venn regions."""
    ats = set()
    for f in fs: atoms_of(f, ats)
    by = collections.defaultdict(list)
    for sid, full, m in ats: by[(sid, full)].append(m)
    per_scene = []   # list of (sid, masks, list of patterns)
    for (sid, full), ms in by.items():
        ms = sorted(set(ms))
        pats = []
        for p in range(1 << len(ms)):
            reg = full
            for i, m in enumerate(ms):
                reg &= m if (p >> i) & 1 else (full & ~m)
                if not reg: break
            if reg: pats.append(p)
        per_scene.append((sid, ms, pats))
    vecs = [0] * len(fs)
    idx = 0
    for combo in itertools.product(*[s[2] for s in per_scene]):
        env = {}
        for (sid, ms, _), p in zip(per_scene, combo):
            for i, m in enumerate(ms): env[(sid, m)] = (p >> i) & 1
        def ev(f):
            if f[0] == "a": return env[(f[1], f[3])]
            if f[0] == "not": return 1 - ev(f[1])
            return ev(f[1]) & ev(f[2])
        for j, f in enumerate(fs):
            if ev(f): vecs[j] |= 1 << idx
        idx += 1
    return vecs, (1 << idx) - 1

def relation(f, g):
    (A, B), U = truth_vector([f, g])
    if A == B: return "equivalence"
    i, u = A & B, A | B
    if i == A: return "forward"
    if i == B: return "reverse"
    if i == 0: return "negation" if u == U else "alternation"
    if u == U: return "cover"
    return "independence"

def contingent(f):
    (A,), U = truth_vector([f])
    return A != 0 and A != U

class Bank:
    def __init__(self): self.items = {}          # text -> (formula, tag)
    def add(self, text, f, tag):
        text = cap(re.sub(r"\s+", " ", text).strip())
        text = re.sub(r"\s+([,.;])", r"\1", text)
        text = re.sub(r"\.\.$", ".", text)
        if not text.endswith("."): text += "."
        if text in self.items: return
        if f[0] == "a" and (f[3] == 0 or f[3] == f[2]): return
        if f[0] != "a" and not contingent(f): return
        self.items[text] = (f, tag)

# =============================================================================
# A. UNIQUE-VALUE lexical scenes: the slot has exactly one true value
# =============================================================================
def T(key, leaves, form=None): return (key, list(leaves), form or key)

def mk_group(terms, extra=()):
    leaves = []
    for _, ls, _ in terms:
        for l in ls:
            if l not in leaves: leaves.append(l)
    for l in extra:
        if l not in leaves: leaves.append(l)
    return {"leaves": leaves, "terms": terms}

# ---- places (bare forms; template supplies the preposition) ----
_GEO = {"Europe": {"Italy": ["Rome", "Milan", "Naples"], "France": ["Paris", "Lyon"], "Germany": ["Berlin", "Munich"],
                   "Spain": ["Madrid", "Barcelona"]},
        "Asia": {"Japan": ["Tokyo", "Osaka"], "India": ["Mumbai", "Chennai"]},
        "South America": {"Brazil": ["São Paulo", "Rio de Janeiro"], "Argentina": ["Buenos Aires", "Rosario"]},
        "Africa": {"Kenya": ["Nairobi", "Mombasa"], "Nigeria": ["Lagos", "Kano"]},
        "North America": {"Canada": ["Toronto", "Vancouver"], "Mexico": ["Guadalajara", "Monterrey"]}}
_pt = []
for cont, cs in _GEO.items():
    cl = []
    for c, cities in cs.items():
        lv = [f"{c}/{x}" for x in cities] + [f"{c}/other"]
        cl += lv
        _pt.append(T(c, lv)); _pt += [T(x, [f"{c}/{x}"]) for x in cities]
    cl.append(f"{cont}/other"); _pt.append(T(cont, cl))
PLACE = mk_group(_pt, ["elsewhere"])

_AN = dict(mammal=["dog", "cat", "fox", "bat", "whale", "o_mam"], bird=["owl", "crow", "penguin", "o_bird"],
           reptile=["snake", "lizard", "o_rep"], fish=["trout", "o_fish"], amph=["frog", "o_amph"])
ANIMAL = mk_group([T(x, [x], ("an " if x[0] in "aeiou" else "a ") + x) for x in
                   ["dog", "cat", "fox", "bat", "whale", "owl", "crow", "penguin", "snake", "lizard", "trout", "frog"]] +
                  [T("mammal", _AN["mammal"], "a mammal"), T("bird", _AN["bird"], "a bird"),
                   T("reptile", _AN["reptile"], "a reptile"), T("fish", _AN["fish"], "a fish"),
                   T("amph", _AN["amph"], "an amphibian"),
                   T("vert", sum(_AN.values(), []), "a vertebrate"), T("invert", ["invert"], "an invertebrate")])

_LR = ["Spanish", "Italian", "French", "Portuguese", "o_rom"]; _LG = ["German", "Dutch", "Swedish", "o_germ"]
_LS = ["Russian", "Polish", "o_slav"]
LANG = mk_group([T(x, [x]) for x in _LR[:4] + _LG[:3] + _LS[:2] + ["Japanese", "Arabic"]] +
                [T("Romance", _LR, "a Romance language"), T("Germanic", _LG, "a Germanic language"),
                 T("Slavic", _LS, "a Slavic language"),
                 T("IE", _LR + _LG + _LS + ["o_ie"], "an Indo-European language")], ["o_other"])

GRADE = mk_group([T("A", ["A"], "an A"), T("B", ["B"], "a B"), T("C", ["C"], "a C"), T("D", ["D"], "a D"),
                  T("F", ["F"], "an F"), T("pass", ["A", "B", "C", "D"], "a passing grade"),
                  T("fail", ["F"], "a failing grade"), T("below B", ["C", "D", "F"], "a grade below a B"),
                  T("top", ["A", "B"], "a B or better")])

_ord = ["first", "second", "third", "fourth", "fifth", "sixth"]
PLACEMENT = mk_group([T(o, [o], f"{o} place") for o in _ord] +
                     [T("top3", _ord[:3], "one of the top three places"),
                      T("top5", _ord[:5], "one of the top five places")], ["later"])

_hours = [h + m for h in range(6, 21) for m in (0, 0.5)]
def _hname(h):
    return "noon" if h == 12 else (f"{int(h)} a.m." if h < 12 else f"{int(h) - 12} p.m.")
_tt = []
for h in range(7, 20):
    _tt.append(T(f"at{h}", [f"t{h}"], f"at {_hname(h)}"))
    _tt.append(T(f"bef{h}", ["early"] + [f"t{x}" for x in _hours if x < h], f"before {_hname(h)}"))
    _tt.append(T(f"aft{h}", ["late"] + [f"t{x}" for x in _hours if x > h], f"after {_hname(h)}"))
TIME = mk_group(_tt, ["early", "late"] + [f"t{x}" for x in _hours])

_P = ["Mercury", "Venus", "Mars", "o_planet"]; _JM = ["Europa", "o_jmoon"]; _SM = ["Titan", "o_smoon"]
BODY = mk_group([T(x, [x]) for x in ["Mercury", "Venus", "Mars", "Europa", "Titan", "Vesta"]] +
                [T("Moon", ["Moon"], "the Moon"), T("planet", _P, "a planet"),
                 T("moon", ["Moon"] + _JM + _SM + ["o_moon"], "a moon"), T("jmoon", _JM, "a moon of Jupiter"),
                 T("smoon", _SM, "a moon of Saturn"), T("asteroid", ["Vesta", "o_ast"], "an asteroid")], ["comet"])

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY = mk_group([T(d, [d]) for d in DAYS] + [T("wd", DAYS[:5], "a weekday"), T("we", DAYS[5:], "a weekend day")])

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
MONTH = mk_group([T(m, [m]) for m in MONTHS] +
                 [T("h1", MONTHS[:6], "the first half of the year"), T("h2", MONTHS[6:], "the second half of the year"),
                  T("q1", MONTHS[:3], "the first quarter of the year"), T("q4", MONTHS[9:], "the last quarter of the year"),
                  T("31", [MONTHS[i] for i in (0, 2, 4, 6, 7, 9, 11)], "a month with 31 days")])

# Unique templates: pos / neg lists with {X}; optional "out" (complement) list.
# flags: "nb" = no ", but not" compounds (awkward in that slot)
U_TEMPLATES = [
 (PLACE, "born", ["{name} was born in {X}.", "{name}'s place of birth is in {X}."], ["{name} was not born in {X}."], ["{name} was born outside {X}."], ""),
 (PLACE, "hq", ["The headquarters of {company} are located in {X}.", "{company} has its headquarters in {X}."],
  ["The headquarters of {company} are not located in {X}.", "{company} does not have its headquarters in {X}."],
  ["{company} is headquartered outside {X}."], ""),
 (PLACE, "composer", ["The composer of the opera died in {X}.", "It was in {X} that the composer of the opera died."],
  ["The composer of the opera did not die in {X}."], [], ""),
 (PLACE, "postmark", ["The postcard {name} received was mailed from {X}."], ["The postcard {name} received was not mailed from {X}."],
  ["The postcard {name} received was mailed from somewhere outside {X}."], ""),
 (PLACE, "wedding", ["{name}'s wedding took place in {X}.", "{name} got married in {X}."],
  ["{name}'s wedding did not take place in {X}.", "{name} did not get married in {X}."], [], ""),
 (ANIMAL, "bins", ["The animal that knocked over the bins last night was {X}.", "What knocked over the bins last night was {X}."],
  ["The animal that knocked over the bins last night was not {X}."], [], ""),
 (ANIMAL, "bite", ["It was {X} that bit {name} during the hike."], ["It was not {X} that bit {name} during the hike."], [], "nb"),
 (ANIMAL, "pet", ["{name}'s only pet is {X}.", "The only pet {name} has ever owned is {X}."], ["{name}'s only pet is not {X}."], [], ""),
 (ANIMAL, "mascot", ["The {team} mascot is {X}.", "The mascot of the {team} is {X}."], ["The {team} mascot is not {X}."], [], ""),
 (ANIMAL, "fossil", ["The skeleton in the museum's main hall belonged to {X}."], ["The skeleton in the museum's main hall did not belong to {X}."], [], ""),
 (LANG, "letter", ["The letter {name} found in the attic was written in {X}.", "Someone wrote the letter {name} found in the attic in {X}."],
  ["The letter {name} found in the attic was not written in {X}."], [], ""),
 (LANG, "inscription", ["The inscription on the old bridge is in {X}."], ["The inscription on the old bridge is not in {X}."], [], ""),
 (LANG, "onlylang", ["The only foreign language {name} studied at school was {X}."], ["The only foreign language {name} studied at school was not {X}."], [], ""),
 (LANG, "firsted", ["The first edition of the memoir was published in {X}."], ["The first edition of the memoir was not published in {X}."], [], ""),
 (GRADE, "chem", ["{name} got {X} in organic chemistry.", "{name}'s grade in organic chemistry was {X}."],
  ["{name} did not get {X} in organic chemistry.", "{name}'s grade in organic chemistry was not {X}."], [], ""),
 (GRADE, "essay", ["The professor gave {name}'s essay {X}.", "{name}'s essay was awarded {X}."],
  ["The professor did not give {name}'s essay {X}."], [], ""),
 (GRADE, "thesis", ["{name}'s thesis defense ended with {X}."], ["{name}'s thesis defense did not end with {X}."], [], ""),
 (PLACEMENT, "marathon", ["{name} finished the marathon in {X}.", "{name} came in {X} in the marathon."],
  ["{name} did not come in {X} in the marathon."], [], ""),
 (PLACEMENT, "bakeoff", ["The cake {name} entered in the baking contest was awarded {X}."],
  ["The cake {name} entered in the baking contest was not awarded {X}."], [], ""),
 (PLACEMENT, "league", ["The club ended the season in {X} in the league table."], ["The club did not end the season in {X} in the league table."], [], ""),
 (TIME, "quake", ["The earthquake struck {X}.", "It was {X} that the earthquake struck."], ["The earthquake did not strike {X}."], [], ""),
 (TIME, "train", ["{name}'s train left the station {X}.", "The train {name} took left the station {X}."],
  ["{name}'s train did not leave the station {X}."], [], ""),
 (TIME, "outage", ["The only power outage on Tuesday began {X}."], ["The only power outage on Tuesday did not begin {X}."], [], ""),
 (TIME, "birth", ["{name}'s daughter was born {X}."], ["{name}'s daughter was not born {X}."], [], ""),
 (BODY, "probe", ["The probe touched down on {X}.", "The probe's landing site is on {X}."], ["The probe did not touch down on {X}."], [], ""),
 (BODY, "rover", ["The rover {name} helped design is currently operating on {X}."], ["The rover {name} helped design is not operating on {X}."], [], ""),
 (BODY, "sample", ["The rock sample in the lab was collected on {X}."], ["The rock sample in the lab was not collected on {X}."], [], ""),
 (DAY, "package", ["The package arrived on {X}.", "The courier delivered the package on {X}."], ["The package did not arrive on {X}."], [], ""),
 (DAY, "surgery", ["{name}'s surgery is scheduled for {X}."], ["{name}'s surgery is not scheduled for {X}."], [], ""),
 (DAY, "release", ["The album was released on {X}.", "The band released the album on {X}."], ["The album was not released on {X}."], [], ""),
 (MONTH, "bday", ["{name}'s birthday is in {X}.", "{name} was born in {X}."], ["{name}'s birthday is not in {X}."], [], ""),
 (MONTH, "festival", ["The town's harvest festival is held in {X}.", "Every year, the town holds its harvest festival in {X}."],
  ["The town's harvest festival is not held in {X}."], [], ""),
 (MONTH, "contract", ["{name}'s lease expires in {X}."], ["{name}'s lease does not expire in {X}."], [], ""),
]

COMPANIES = ["Norvik Systems", "Alder & Finch", "Halcyon Foods", "Brightwater Energy", "Cobalt Robotics", "Meridian Press",
             "Tessera Labs", "Orchard Logistics"]
TEAMS_MASCOT = ["Riverton Rovers", "Eastbrook Eagles", "Millford Miners", "Stonegate Saints", "Ashby Anchors"]

def fill(t, ctx): return t.format(**ctx)

def ctx_for(split):
    name, pron = R.choice(NAMES[split])
    return {"name": name, "pron": pron, "company": R.choice(COMPANIES), "team": R.choice(TEAMS_MASCOT)}

def unique_scene(split, bank, tpl_list, ctx):
    grp = tpl_list[0][0]
    leaves = grp["leaves"]; li = {l: i for i, l in enumerate(leaves)}
    terms = R.sample(grp["terms"], min(len(grp["terms"]), 9))
    tm = [(form, bits(li[l] for l in ls), set(ls)) for _, ls, form in terms]
    for g, tid, pos, neg, out, flags in tpl_list:
        sc = Scene((1 << len(leaves)) - 1, "unique")
        tag = f"U:{tid}"
        for form, m, _ in tm:
            for p in pos: bank.add(fill(p, dict(ctx, X=form)), atom(sc, m), tag)
            for n in neg: bank.add(fill(n, dict(ctx, X=form)), atom(sc, sc.full & ~m), tag)
            for o in out: bank.add(fill(o, dict(ctx, X=form)), atom(sc, sc.full & ~m), tag)
        simple = [x for x in tm if " or " not in x[0]]
        for _ in range(10):
            if len(simple) < 2: break
            (f1, m1, s1), (f2, m2, s2) = R.sample(simple, 2)
            p, n = R.choice(pos), R.choice(neg)
            if not s1 & s2 and not (s1 <= s2 or s2 <= s1):
                bank.add(fill(p, dict(ctx, X=f"either {f1} or {f2}")), atom(sc, m1 | m2), tag)
                bank.add(fill(n, dict(ctx, X=f"either {f1} or {f2}")), atom(sc, sc.full & ~(m1 | m2)), tag)
            if not (s1 <= s2 or s2 <= s1):
                bank.add(fill(p, dict(ctx, X=f"neither {f1} nor {f2}")), atom(sc, sc.full & ~(m1 | m2)), tag)
            if s2 < s1 and "nb" not in flags and "{X} that" not in p:
                bank.add(fill(p, dict(ctx, X=f"{f1}, but not {f2}")), atom(sc, m1 & ~m2), tag)
    return sc

# =============================================================================
# B. EXISTENTIAL lexical scenes: the slot is a set; sentence true if it meets term
#    forms: (pos, npi, bare-or-None)
# =============================================================================
def E(key, leaves, pos, npi, bare): return (key, list(leaves), (pos, npi, bare))

PRODUCE = mk_group([E("apples", ["apple"], "apples", "any apples", "apples"), E("pears", ["pear"], "pears", "any pears", "pears"),
                    E("fruit", ["apple", "pear", "o_fruit"], "fruit", "any fruit", "fruit"),
                    E("carrots", ["carrot"], "carrots", "any carrots", "carrots"), E("onions", ["onion"], "onions", "any onions", "onions"),
                    E("veg", ["carrot", "onion", "o_veg"], "vegetables", "any vegetables", "vegetables"),
                    E("cheese", ["cheese"], "cheese", "any cheese", "cheese"), E("bread", ["bread"], "bread", "any bread", "bread")], ["o_other"])
SAFARI = mk_group([E(x, [x], x + "s", "any " + x + "s", x + "s") for x in ["lion", "leopard", "zebra", "giraffe", "elephant", "flamingo", "crocodile"]] +
                  [E("mam", ["lion", "leopard", "zebra", "giraffe", "elephant", "o_mam"], "mammals", "any mammals", "mammals"),
                   E("cats", ["lion", "leopard", "o_cat"], "wild cats", "any wild cats", "wild cats"),
                   E("birds", ["flamingo", "o_bird"], "birds", "any birds", "birds"),
                   E("rept", ["crocodile", "o_rep"], "reptiles", "any reptiles", "reptiles")], ["o_other"])
SAFARI["plural_subject"] = True
SPEAK = mk_group([E(x, [x], x, x, None) for x in ["Spanish", "Italian", "French", "German", "Dutch", "Russian", "Japanese"]] +
                 [E("rom", ["Spanish", "Italian", "French", "o_rom"], "a Romance language", "any Romance language", None),
                  E("germ", ["German", "Dutch", "o_germ"], "a Germanic language", "any Germanic language", None),
                  E("slav", ["Russian", "o_slav"], "a Slavic language", "any Slavic language", None)], ["o_other"])
DRINKS = mk_group([E("red", ["red"], "red wine", "any red wine", "red wine"), E("white", ["white"], "white wine", "any white wine", "white wine"),
                   E("wine", ["red", "white", "o_wine"], "wine", "any wine", "wine"), E("beer", ["beer"], "beer", "any beer", "beer"),
                   E("alc", ["red", "white", "o_wine", "beer", "o_alc"], "alcoholic drinks", "any alcoholic drinks", "alcoholic drinks"),
                   E("lemonade", ["lemonade"], "lemonade", "any lemonade", "lemonade"), E("coffee", ["coffee"], "coffee", "any coffee", "coffee"),
                   E("tea", ["tea"], "tea", "any tea", "tea"),
                   E("nonalc", ["lemonade", "coffee", "tea", "o_non"], "non-alcoholic drinks", "any non-alcoholic drinks", "non-alcoholic drinks")])
INGRED = mk_group([E("almonds", ["almond"], "almonds", "any almonds", "almonds"), E("walnuts", ["walnut"], "walnuts", "any walnuts", "walnuts"),
                   E("nuts", ["almond", "walnut", "o_nut"], "nuts", "any nuts", "nuts"), E("butter", ["butter"], "butter", "any butter", "butter"),
                   E("milk", ["milk"], "milk", "any milk", "milk"),
                   E("dairy", ["butter", "milk", "o_dairy"], "dairy products", "any dairy products", "dairy products"),
                   E("eggs", ["egg"], "eggs", "any eggs", "eggs"), E("garlic", ["garlic"], "garlic", "any garlic", "garlic")], ["o_other"])
COUNTRIES = mk_group([E(x, [x], x, x, None) for x in ["Italy", "France", "Japan", "India", "Brazil", "Kenya"]] +
                     [E("eu", ["Italy", "France", "o_eu"], "a country in Europe", "any country in Europe", None),
                      E("as", ["Japan", "India", "o_as"], "a country in Asia", "any country in Asia", None),
                      E("sa", ["Brazil", "o_sa"], "a country in South America", "any country in South America", None),
                      E("af", ["Kenya", "o_af"], "a country in Africa", "any country in Africa", None)], ["o_rest"])
PACKED = mk_group([E("raincoat", ["raincoat"], "a raincoat", "a raincoat", "raincoat"), E("parka", ["parka"], "a parka", "a parka", "parka"),
                   E("coat", ["raincoat", "parka", "o_coat"], "a coat", "a coat", "coat"),
                   E("boots", ["boots"], "boots", "any boots", "boots"), E("sandals", ["sandals"], "sandals", "any sandals", "sandals"),
                   E("foot", ["boots", "sandals", "o_foot"], "footwear", "any footwear", "footwear"),
                   E("scarf", ["scarf"], "a scarf", "a scarf", "scarf")], ["o_other"])
ART = mk_group([E("oil", ["oil"], "oil paintings", "any oil paintings", "oil paintings"),
                E("water", ["water"], "watercolors", "any watercolors", "watercolors"),
                E("paint", ["oil", "water", "o_paint"], "paintings", "any paintings", "paintings"),
                E("bronze", ["bronze"], "bronze sculptures", "any bronze sculptures", "bronze sculptures"),
                E("marble", ["marble"], "marble sculptures", "any marble sculptures", "marble sculptures"),
                E("sculpt", ["bronze", "marble", "o_sculpt"], "sculptures", "any sculptures", "sculptures"),
                E("photo", ["photo"], "photographs", "any photographs", "photographs")], ["o_other"])
ART["plural_subject"] = True
INSTR = mk_group([E(x, [x], "the " + x, "the " + x, None) for x in ["violin", "cello", "flute", "clarinet", "trumpet"]] +
                 [E("str", ["violin", "cello", "o_str"], "a string instrument", "any string instrument", None),
                  E("wood", ["flute", "clarinet", "o_wood"], "a woodwind instrument", "any woodwind instrument", None),
                  E("brass", ["trumpet", "o_brass"], "a brass instrument", "any brass instrument", None),
                  E("wind", ["flute", "clarinet", "o_wood", "trumpet", "o_brass"], "a wind instrument", "any wind instrument", None)], ["o_other"])
VEHICLE = mk_group([E("car", ["car"], "a car", "a car", "car"), E("van", ["van"], "a van", "a van", "van"),
                    E("moto", ["moto"], "a motorcycle", "a motorcycle", "motorcycle"),
                    E("motor", ["car", "van", "moto", "o_motor"], "a motor vehicle", "any motor vehicle", "motor vehicle"),
                    E("bike", ["bike"], "a bicycle", "a bicycle", "bicycle")], ["o_other"])
PETS = mk_group([E("dog", ["dog"], "a dog", "a dog", "dog"), E("cat", ["cat"], "a cat", "a cat", "cat"),
                 E("rabbit", ["rabbit"], "a rabbit", "a rabbit", "rabbit"),
                 E("mam", ["dog", "cat", "rabbit", "o_mam"], "a mammal", "any mammals", "mammals"),
                 E("parrot", ["parrot"], "a parrot", "a parrot", "parrot"), E("bird", ["parrot", "o_bird"], "a bird", "any birds", "birds"),
                 E("turtle", ["turtle"], "a turtle", "a turtle", "turtle"), E("rep", ["turtle", "o_rep"], "a reptile", "any reptiles", "reptiles")])

# (group, id, pos templates {X}, neg templates {N}, flags)  flags: "s" = subject slot (plural agreement ok)
E_TEMPLATES = [
 (PRODUCE, "market", ["{name} bought {X} at the farmers' market."],
  ["{name} did not buy {N} at the farmers' market.", "{name} left the farmers' market without buying {N}."], ""),
 (PRODUCE, "delivery", ["The weekly delivery to the restaurant included {X}."], ["The weekly delivery to the restaurant did not include {N}."], ""),
 (PRODUCE, "bag", ["{name}'s shopping bag contained {X}."],
  ["{name}'s shopping bag did not contain {N}."], "sg"),
 (PRODUCE, "picnic", ["For the picnic, {name} packed {X}."], ["For the picnic, {name} did not pack {N}.", "{name} went to the picnic without packing {N}."], ""),
 (SAFARI, "safari", ["On the safari, {name} saw {X}.", "{name} saw {X} on the safari."],
  ["On the safari, {name} did not see {N}.", "{name} went on the safari but never saw {N}."], ""),
 (SAFARI, "camera", ["The trail camera photographed {X} near the river last week."],
  ["The trail camera did not photograph {N} near the river last week."], ""),
 (SAFARI, "spotted", ["{X} were spotted near the lodge on Friday."], ["No {B} were spotted near the lodge on Friday."], "s"),
 (SAFARI, "reserve", ["The reserve is home to {X}.", "{X} live in the reserve."], ["The reserve is not home to {N}.", "There are no {B} in the reserve."], "s"),
 (SPEAK, "fluent", ["{name} speaks {X} fluently.", "{name} is fluent in {X}."], ["{name} does not speak {N} fluently.", "{name} is not fluent in {N}."], ""),
 (SPEAK, "studied", ["Before moving abroad, {name} studied {X}."], ["Before moving abroad, {name} never studied {N}."], ""),
 (SPEAK, "subtitles", ["The film offers subtitles in {X}."], ["The film does not offer subtitles in {N}."], ""),
 (DRINKS, "caterers", ["The caterers served {X} at the reception.", "At the reception, the caterers served {X}."],
  ["The caterers did not serve {N} at the reception.", "The caterers served no {B} at the reception."], ""),
 (DRINKS, "ordered", ["{name} ordered {X} with dinner."], ["{name} did not order {N} with dinner.", "{name} had dinner without ordering {N}."], ""),
 (DRINKS, "cafe", ["The café on the corner sells {X}."], ["The café on the corner does not sell {N}."], ""),
 (INGRED, "recipe", ["The recipe calls for {X}.", "According to the recipe, you need {X}."], ["The recipe does not call for {N}."], ""),
 (INGRED, "cookies", ["The cookies {name} baked contain {X}.", "{name} baked the cookies with {X}."],
  ["The cookies {name} baked do not contain {N}.", "{name} baked the cookies without {N}."], ""),
 (INGRED, "sauce", ["The restaurant's signature sauce is made with {X}."], ["The restaurant's signature sauce is made without {N}."], ""),
 (COUNTRIES, "lived", ["{name} has lived in {X}.", "At some point, {name} lived in {X}."], ["{name} has never lived in {N}."], ""),
 (COUNTRIES, "tour", ["The orchestra toured {X} last autumn."], ["The orchestra did not tour {N} last autumn."], ""),
 (COUNTRIES, "relatives", ["{name} has relatives in {X}."], ["{name} has no relatives in {N}."], ""),
 (COUNTRIES, "exports", ["The vineyard exports its wine to {X}."], ["The vineyard does not export its wine to {N}."], ""),
 (PACKED, "packed", ["{name} packed {X} for the trip to Norway."], ["{name} did not pack {N} for the trip to Norway."], ""),
 (PACKED, "lost", ["The lost-luggage report lists {X} among the missing items."], ["The lost-luggage report does not list {N} among the missing items."], ""),
 (PACKED, "store", ["The outdoor store on Main Street sells {X}."], ["The outdoor store on Main Street does not sell {N}."], ""),
 (ART, "exhibit", ["The new exhibition includes {X}."], ["The new exhibition does not include {N}."], ""),
 (ART, "donated", ["{name} donated {X} to the city museum."], ["{name} did not donate {N} to the city museum."], ""),
 (ART, "auction", ["{X} were sold at yesterday's auction."], ["No {B} were sold at yesterday's auction."], "s"),
 (INSTR, "play", ["{name} can play {X}.", "{name} knows how to play {X}."], ["{name} cannot play {N}.", "{name} does not know how to play {N}."], ""),
 (INSTR, "recording", ["The quartet's new recording features {X}."], ["The quartet's new recording does not feature {N}."], ""),
 (VEHICLE, "garage", ["The garage behind {name}'s house holds {X}.", "Behind {name}'s house, the garage holds {X}."],
  ["The garage behind {name}'s house does not hold {N}."], ""),
 (VEHICLE, "report", ["The police report mentions {X}."], ["The police report does not mention {N}."], ""),
 (PETS, "adopt", ["{name} adopted {X} from the shelter.", "From the shelter, {name} adopted {X}."],
  ["{name} did not adopt {N} from the shelter."], ""),
 (PETS, "vet", ["The vet treated {X} this morning."], ["The vet did not treat {N} this morning."], ""),
]

def existential_scene(split, bank, tpl_list, ctx):
    grp = tpl_list[0][0]
    leaves = grp["leaves"]; li = {l: i for i, l in enumerate(leaves)}
    NW = 1 << len(leaves)
    def some(ls):
        lm = bits(li[l] for l in ls)
        return bits(w for w in range(NW) if w & lm)
    terms = R.sample(grp["terms"], min(len(grp["terms"]), 8))
    tm = [(forms, some(ls), set(ls)) for _, ls, forms in terms]
    for g, tid, pos, neg, flags in tpl_list:
        sc = Scene((1 << NW) - 1, "exist")
        tag = f"E:{tid}"
        subj = "s" in flags
        if "noart" in flags:          # "lessons in the violin" -> "lessons in violin"
            tm_l = [((f[0].replace("the ", "").replace("a ", ""), f[1].replace("the ", ""), f[2]), m, s) for f, m, s in tm]
        else:
            tm_l = tm
        for (p, n, b), m, _ in tm_l:
            for t in pos: bank.add(fill(t, dict(ctx, X=p)), atom(sc, m), tag)
            for t in neg:
                if "{B}" in t:
                    if b: bank.add(fill(t, dict(ctx, B=b)), atom(sc, sc.full & ~m), tag)
                else: bank.add(fill(t, dict(ctx, N=n)), atom(sc, sc.full & ~m), tag)
        for _ in range(10):
            ((p1, n1, b1), m1, s1), ((p2, n2, b2), m2, s2) = R.sample(tm_l, 2)
            t = R.choice(pos)
            nested = s1 <= s2 or s2 <= s1
            if not nested:
                bank.add(fill(t, dict(ctx, X=f"both {p1} and {p2}")), atom(sc, m1 & m2), tag)
                bank.add(fill(t, dict(ctx, X=f"neither {p1} nor {p2}")), atom(sc, sc.full & ~(m1 | m2)), tag)
            if b2 and not s1 <= s2 and not subj:
                bank.add(fill(t, dict(ctx, X=f"{p1} but no {b2}")), atom(sc, m1 & ~m2), tag)
            nt = R.choice(neg)
            if nested: continue
            if "{N}" in nt:
                bank.add(fill(nt, dict(ctx, N=f"either {p1} or {p2}")), atom(sc, sc.full & ~(m1 | m2)), tag)
            elif b1 and b2:
                bank.add(fill(nt, dict(ctx, B=f"{b1} or {b2}")), atom(sc, sc.full & ~(m1 | m2)), tag)
    return sc

# =============================================================================
# C. COUNTS
# =============================================================================
COUNT_FRAMES = [
 ("There {be} {Q} in the waiting room.", "There {be} not {Q} in the waiting room.", "patient", "patients"),
 ("{name} ate {Q} at breakfast.", "{name} did not eat {Q} at breakfast.", "pancake", "pancakes"),
 ("The committee received {Q} before the deadline.", "The committee did not receive {Q} before the deadline.", "application", "applications"),
 ("{name}'s grandmother has {Q}.", "{name}'s grandmother does not have {Q}.", "grandchild", "grandchildren"),
 ("The bus was carrying {Q} when it broke down.", "The bus was not carrying {Q} when it broke down.", "passenger", "passengers"),
 ("{name} has visited {Q} so far.", "{name} has not visited {Q} so far.", "country", "countries"),
 ("The new policy affects {Q}.", "The new policy does not affect {Q}.", "employee", "employees"),
 ("{name} missed {Q} this semester.", "{name} did not miss {Q} this semester.", "lecture", "lectures"),
 ("The striker scored {Q} this season.", "The striker did not score {Q} this season.", "goal", "goals"),
 ("The bookstore sold {Q} of the new novel on launch day.", "The bookstore did not sell {Q} of the new novel on launch day.", "copy", "copies"),
 ("The storm knocked down {Q} in the park.", "The storm did not knock down {Q} in the park.", "tree", "trees"),
 ("There {be} {Q} on the reading list.", "There {be} not {Q} on the reading list.", "novel", "novels"),
 ("{name}'s thesis cites {Q}.", "{name}'s thesis does not cite {Q}.", "study", "studies"),
 ("The jury heard testimony from {Q}.", "The jury did not hear testimony from {Q}.", "witness", "witnesses"),
 ("{Q} applied for the scholarship.", None, "student", "students"),
 ("{Q} attended the town hall meeting.", None, "resident", "residents"),
 ("{name} wrote {Q} to the city council.", "{name} did not write {Q} to the city council.", "letter", "letters"),
 ("The patient takes {Q} a day.", "The patient does not take {Q} a day.", "pill", "pills"),
 ("The printer jammed {Q} this morning.", "The printer did not jam {Q} this morning.", "time", "times"),
 ("The museum's collection includes {Q} by Monet.", "The museum's collection does not include {Q} by Monet.", "painting", "paintings"),
 ("{name} has {Q}.", "{name} does not have {Q}.", "sibling", "siblings"),
 ("{Q} {was} delayed because of the fog.", None, "flight", "flights"),
 ("The farm's hens laid {Q} yesterday.", "The farm's hens did not lay {Q} yesterday.", "egg", "eggs"),
 ("{name} ran {Q} last week.", "{name} did not run {Q} last week.", "kilometer", "kilometers"),
 ("The hotel has {Q}.", "The hotel does not have {Q}.", "vacant room", "vacant rooms"),
 ("The software update fixed {Q}.", "The software update did not fix {Q}.", "bug", "bugs"),
 ("{Q} {was} found in the manuscript.", None, "typo", "typos"),
 ("The orchestra performed {Q} by Brahms.", "The orchestra did not perform {Q} by Brahms.", "symphony", "symphonies"),
 ("The ferry made {Q} across the lake today.", "The ferry did not make {Q} across the lake today.", "crossing", "crossings"),
 ("{name} has published {Q}.", "{name} has not published {Q}.", "book", "books"),
]
CMAX = 60

def count_scene(split, bank, ctx):
    pos, neg, sg, pl = R.choice(split_list(COUNT_FRAMES, split))
    tid = "C:" + re.sub(r"\W+", "", pos[:22])
    sc = Scene((1 << (CMAX + 1)) - 1, "count")
    M = lambda f: atom(sc, bits(v for v in range(CMAX + 1) if f(v)))
    def render(t, q, singular):
        t = t.replace("{be}", "is" if singular else "are").replace("{was}", "was" if singular else "were")
        return fill(t, dict(ctx, Q=q))
    def add(q, singular, f):
        bank.add(render(pos, q, singular), f, tid)
        if neg: bank.add(render(neg, q, singular), NOT(f), tid)
        else: bank.add("It is not the case that " + lcf(strip_dot(render(pos, q, singular))), NOT(f), tid)
    nn = lambda k: sg if k == 1 else pl
    for k in sorted(R.sample(range(1, 13), 4)):
        K = num(k)
        add(f"exactly {K} {nn(k)}", k == 1, M(lambda v, k=k: v == k))
        add(f"more than {K} {nn(k)}", k == 1, M(lambda v, k=k: v > k))
        add(f"at least {K} {nn(k)}", k == 1, M(lambda v, k=k: v >= k))
        if k > 1: bank.add(render(pos, f"{K} or more {pl}", False), M(lambda v, k=k: v >= k), tid)
        add(f"at most {K} {nn(k)}", k == 1, M(lambda v, k=k: v <= k))
        if k >= 2: add(f"fewer than {K} {pl}", False, M(lambda v, k=k: v < k))
    zero = M(lambda v: v == 0)
    bank.add(render(pos, f"no {pl}", False), zero, tid)
    bank.add(render(pos, f"not a single {sg}", True), zero, tid)
    if neg: bank.add(render(neg, f"any {pl}", False), zero, tid)
    for _ in range(6):
        a, c = sorted(R.sample(range(1, 14), 2))
        if c - a < 2: continue
        bank.add(render(pos, f"at least {num(a)} but at most {num(c)} {pl}", False), M(lambda v: a <= v <= c), tid)
        bank.add(render(pos, f"more than {num(a)} but fewer than {num(c)} {pl}", False), M(lambda v: a < v < c), tid)
    return sc

# =============================================================================
# D. QUANTIFIED GROUPS OF KNOWN SIZE
# =============================================================================
GROUP_FRAMES = [
 ("students who took the exam", "passed", "did not pass", "failed"),
 ("committee members", "attended the meeting", "did not attend the meeting", "missed the meeting"),
 ("contestants who answered the final question", "got it right", "did not get it right", "got it wrong"),
 ("runners who started the race", "finished it", "did not finish it", None),
 ("seedlings in the tray", "sprouted", "did not sprout", None),
 ("employees on the team", "voted for the proposal", "did not vote for the proposal", None),
 ("guests at the party", "brought a gift", "did not bring a gift", None),
 ("players on the roster", "scored in the final", "did not score in the final", None),
 ("volunteers", "signed the petition", "did not sign the petition", None),
 ("candidates who sat the driving test", "passed it", "did not pass it", "failed it"),
 ("patients in the study", "responded to the treatment", "did not respond to the treatment", None),
 ("houses on the street", "lost power during the storm", "did not lose power during the storm", None),
 ("reviewers", "recommended the paper for publication", "did not recommend the paper for publication", None),
 ("eggs in the incubator", "hatched", "did not hatch", None),
 ("bridges inspected last year", "passed the safety check", "did not pass the safety check", "failed the safety check"),
 ("tourists on the bus tour", "bought a souvenir", "did not buy a souvenir", None),
 ("members of the book club", "finished the novel", "did not finish the novel", None),
 ("witnesses", "identified the suspect", "did not identify the suspect", None),
 ("laptops in the shipment", "arrived undamaged", "did not arrive undamaged", "arrived damaged"),
 ("puppies in the litter", "found a home", "did not find a home", None),
 ("candidates on the ballot", "conceded before midnight", "did not concede before midnight", None),
 ("apprentices in the workshop", "completed the training", "did not complete the training", None),
 ("chess players in the final round", "won their game", "did not win their game", None),
 ("hikers in the group", "reached the summit", "did not reach the summit", None),
 ("restaurants on the list", "earned a star", "did not earn a star", None),
]

def group_scene(split, bank, ctx):
    np_, vp, vpn, comp = R.choice(split_list(GROUP_FRAMES, split))
    tid = "G:" + np_.split()[0]
    s = R.randint(3, 8); S = WORDS[s]
    sc = Scene((1 << (s + 1)) - 1, "group")
    M = lambda f: atom(sc, bits(c for c in range(s + 1) if f(c)))
    of = f"of the {S} {np_}"
    def add(texts, f):
        a = M(f)
        for t in texts: bank.add(t, a, tid)
    add([f"All {S} {np_} {vp}", f"Every one {of} {vp}", f"Each {of} {vp}"] + ([f"None {of} {comp}"] if comp else []), lambda c: c == s)
    add([f"None {of} {vp}", f"Not one {of} {vp}", f"No one among the {S} {np_} {vp}"] + ([f"All {S} {np_} {comp}"] if comp else []), lambda c: c == 0)
    add([f"At least one {of} {vp}"] + ([f"Not all {of} {comp}"] if comp else []), lambda c: c >= 1)
    add([f"Not all {of} {vp}", f"Not every one {of} {vp}", f"At least one {of} {vpn}"] + ([f"At least one {of} {comp}"] if comp else []), lambda c: c < s)
    add([f"Some, but not all, {of} {vp}"], lambda c: 0 < c < s)
    add([f"More than half {of} {vp}", f"Most {of} {vp}"], lambda c: 2 * c > s)
    add([f"Fewer than half {of} {vp}"], lambda c: 2 * c < s)
    add([f"At least half {of} {vp}"], lambda c: 2 * c >= s)
    for k in range(1, s):
        K = WORDS[k]
        add([f"Exactly {K} {of} {vp}"] + ([f"Exactly {WORDS[s-k]} {of} {comp}"] if comp else []), lambda c, k=k: c == k)
        if k >= 2:
            add([f"At least {K} {of} {vp}"] + ([f"At most {WORDS[s-k]} {of} {comp}"] if comp else []), lambda c, k=k: c >= k)
            add([f"Fewer than {K} {of} {vp}"], lambda c, k=k: c < k)
        if k <= s - 2: add([f"At most {K} {of} {vp}"], lambda c, k=k: c <= k)
    return sc

# =============================================================================
# E. COMPARATIVES / ORDERINGS of three entities (values 0..3 each)
# =============================================================================
DIMS = [  # (comparative, converse, equative-adj, entity type)
 ("taller", "shorter", "tall", "person"), ("older", "younger", "old", "person"), ("faster", "slower", "fast", "person"),
 ("heavier", "lighter", "heavy", "suitcase"), ("more expensive", "cheaper", "expensive", "gadget"),
 ("longer", "shorter", "long", "trail"), ("richer", "poorer", "rich", "person"), ("warmer", "colder", "warm", "room"),
]
ENT = {"suitcase": ["the red suitcase", "the blue suitcase", "the green suitcase", "the black suitcase"],
       "gadget": ["the laptop", "the camera", "the tablet", "the drone"],
       "trail": ["the ridge trail", "the river trail", "the forest trail", "the lake trail"],
       "room": ["the kitchen", "the attic", "the basement", "the study"]}
TEMPORAL = [("arrived at the party", "arrived at the party"), ("submitted the report", "submitted the report"),
            ("finished the crossword", "finished the crossword"), ("woke up this morning", "woke up this morning"),
            ("reached the summit", "reached the summit"), ("crossed the finish line", "crossed the finish line")]

def order_scene(split, bank, ctx):
    W = [(a, b, c) for a in range(4) for b in range(4) for c in range(4)]
    sc = Scene((1 << 64) - 1, "order")
    M = lambda f: atom(sc, bits(i for i, w in enumerate(W) if f(w)))
    temporal = R.random() < 0.35
    if temporal:
        vp, _ = R.choice(split_list(TEMPORAL, split)); tid = "O:" + vp.split()[0]
    else:
        comp, conv, eq, typ = R.choice(split_list(DIMS, split)); tid = "O:" + comp
    if temporal or typ == "person":
        names = [n for n, _ in R.sample(NAMES[split], 3)]
    else:
        names = R.sample(ENT[typ], 3)
    add = lambda texts, f: [bank.add(t, f, tid) for t in texts]
    for i, j, k in itertools.permutations(range(3)):
        A, B, C = names[i], names[j], names[k]
        gt = M(lambda w: w[i] > w[j]); ge = M(lambda w: w[i] >= w[j]); eqm = M(lambda w: w[i] == w[j])
        top = M(lambda w: w[i] > w[j] and w[i] > w[k]); wtop = M(lambda w: w[i] >= w[j] and w[i] >= w[k])
        chain = M(lambda w: w[i] > w[j] > w[k]); mid = M(lambda w: w[k] > w[i] > w[j])
        if temporal:     # smaller value = earlier
            gt = M(lambda w: w[i] < w[j]); ge = M(lambda w: w[i] <= w[j])
            top = M(lambda w: w[i] < w[j] and w[i] < w[k]); wtop = M(lambda w: w[i] <= w[j] and w[i] <= w[k])
            chain = M(lambda w: w[i] < w[j] < w[k]); mid = M(lambda w: w[k] < w[i] < w[j])
            add([f"{A} {vp} before {B}", f"{B} {vp} after {A}"], gt)
            add([f"{A} did not {base(vp)} after {B}", f"{A} {vp} no later than {B}"], ge)
            add([f"{A} and {B} {vp} at the same time"], eqm)
            add([f"{A} {vp} before both {B} and {C}", f"Neither {B} nor {C} {vp} as early as {A}"], top)
            add([f"Neither {B} nor {C} {vp} before {A}"], wtop)
            add([f"{A} {vp} before {B}, and {B} {vp} before {C}"], chain)
            add([f"{A} {vp} after {C} but before {B}"], mid)
            add([f"{A} did not {base(vp)} before {B}"], NOT(gt))
        else:
            add([f"{A} is {comp} than {B}", f"{B} is {conv} than {A}"], gt)
            add([f"{A} is at least as {eq} as {B}", f"{A} is not {conv} than {B}", f"{B} is not {comp} than {A}"], ge)
            add([f"{A} is exactly as {eq} as {B}", f"{A} and {B} are equally {eq}"], eqm)
            add([f"{A} is {comp} than both {B} and {C}", f"Neither {B} nor {C} is as {eq} as {A}"], top)
            add([f"Neither {B} nor {C} is {comp} than {A}", f"{A} is at least as {eq} as both {B} and {C}"], wtop)
            add([f"{A} is {comp} than {B}, and {B} is {comp} than {C}"], chain)
            add([f"{A} is {comp} than {B} but {conv} than {C}"], mid)
            add([f"{A} is not {comp} than {B}"], NOT(gt))
    return sc

def base(vp):
    irregular = {"woke": "wake", "arrived": "arrive", "submitted": "submit", "finished": "finish",
                 "reached": "reach", "crossed": "cross"}
    w, rest = vp.split(" ", 1)
    return irregular.get(w, w) + " " + rest

# =============================================================================
# F. FOOTBALL MATCH
# =============================================================================
TEAMS = ["Arden", "Bexley", "Carrow", "Dunmore", "Elmbridge", "Fenwick", "Glenrock", "Harwood",
         "Ivybridge", "Kilmore", "Lowfield", "Marston", "Northam", "Oakhurst", "Pendle", "Redcliff"]

def match_scene(split, bank, ctx):
    X, Y = R.sample(split_list(TEAMS, split), 2)
    W = [(h, a) for h in range(7) for a in range(7)]
    sc = Scene((1 << 49) - 1, "match"); tid = "M:match"
    def add(texts, f):
        a = atom(sc, bits(i for i, (h, g) in enumerate(W) if f(h, g)))
        for t in texts: bank.add(t, a, tid)
    mt = f"the match between {X} and {Y}"; Mt = cap(mt)
    add([f"{X} beat {Y}", f"{X} scored more goals than {Y}", f"{Y} lost to {X}"], lambda h, a: h > a)
    add([f"{Y} beat {X}", f"{X} lost to {Y}"], lambda h, a: a > h)
    add([f"{X} and {Y} drew", f"{Mt} ended in a draw"], lambda h, a: h == a)
    add([f"{X} did not lose to {Y}", f"{Y} did not beat {X}"], lambda h, a: h >= a)
    add([f"{Mt} did not end in a draw", f"Either {X} or {Y} won the match"], lambda h, a: h != a)
    add([f"{Y} did not score against {X}", f"{X} kept a clean sheet against {Y}"], lambda h, a: a == 0)
    add([f"{X} scored at least one goal against {Y}"], lambda h, a: h >= 1)
    add([f"Both {X} and {Y} scored"], lambda h, a: h >= 1 and a >= 1)
    add([f"{Mt} ended goalless", f"No goals were scored in {mt}"], lambda h, a: h + a == 0)
    k = R.choice([2, 3, 4])
    add([f"At least {WORDS[k]} goals were scored in {mt}"], lambda h, a: h + a >= k)
    add([f"{X} beat {Y} by at least two goals"], lambda h, a: h - a >= 2)
    add([f"{X} beat {Y} without conceding a goal"], lambda h, a: h > a and a == 0)
    for h0, a0 in R.sample([(1, 0), (2, 1), (2, 0), (3, 1), (1, 1), (0, 2)], 3):
        t = f"{X} beat {Y} {h0}-{a0}" if h0 > a0 else (f"{Y} beat {X} {a0}-{h0}" if a0 > h0 else f"{X} and {Y} drew {h0}-{a0}")
        add([t], lambda h, a, h0=h0, a0=a0: h == h0 and a == a0)
    return sc

# =============================================================================
# Scene dispatcher + cross-scene compounds
# =============================================================================
def build_scene(split, bank, ctx):
    r = R.random()
    if r < 0.30:
        g = R.choice(list({id(t[0]): t[0] for t in U_TEMPLATES}.values()))
        tpls = split_list([t for t in U_TEMPLATES if t[0] is g], split)
        return unique_scene(split, bank, tpls, ctx)
    if r < 0.58:
        g = R.choice(list({id(t[0]): t[0] for t in E_TEMPLATES}.values()))
        tpls = split_list([t for t in E_TEMPLATES if t[0] is g], split)
        return existential_scene(split, bank, tpls, ctx)
    if r < 0.70: return count_scene(split, bank, ctx)
    if r < 0.82: return group_scene(split, bank, ctx)
    if r < 0.95: return order_scene(split, bank, ctx)
    return match_scene(split, bank, ctx)

def story(split, n_pairs):
    ctx1 = ctx_for(split)
    b1 = Bank(); build_scene(split, b1, ctx1)
    items = list(b1.items.items())
    if R.random() < 0.35 and items:
        ctx2 = ctx_for(split)
        while ctx2["name"] == ctx1["name"]: ctx2 = ctx_for(split)
        tags1 = {g for _, (f, g) in items}
        for _try in range(20):
            b2 = Bank(); build_scene(split, b2, ctx2)
            it2 = list(b2.items.items())
            if not ({g for _, (f, g) in it2} & tags1): break
        else:
            it2 = []
        comp = Bank()
        extra = []
        para = collections.defaultdict(list)
        for t, (f, g) in items + it2: para[repr(f)].append(t)
        if it2:
            for _ in range(25):
                (t1, (f1, g1)), (t2, (f2, g2)) = R.choice(items), R.choice(it2)
                if len(t1) + len(t2) > 180: continue
                tag = f"X:{g1}+{g2}"
                p1 = R.choice(para[repr(f1)]); p2 = R.choice(para[repr(f2)])
                A1, B1 = strip_dot(t1), lcf(strip_dot(t2))
                conj = f"{A1}, and {B1}."
                swap = f"{strip_dot(p2)}, and {lcf(strip_dot(p1))}."
                nand = f"It is not true that both {lcf(strip_dot(p1))} and {lcf(strip_dot(p2))}."
                R.choice(para[repr(f2)])   # an unused draw, kept so the corpus stays the same
                F = AND(f1, f2)
                for x, y, fy in [(conj, swap, F), (conj, nand, NOT(F)), (nand, swap, F)]:
                    if x != y and contingent(F):
                        extra.append({"a": cap(x), "b": cap(y), "relation": relation(NOT(F) if x == nand else F, fy),
                                      "tpl": tag, "tkey": tag})
            for _ in range(60):
                (t1, (f1, g1)), (t2, (f2, g2)) = R.choice(items), R.choice(it2)
                if len(t1) + len(t2) > 190: continue
                if R.random() < 0.5: (t1, f1, g1), (t2, f2, g2) = (t2, f2, g2), (t1, f1, g1)
                tag = f"X:{g1}+{g2}"
                a, b = strip_dot(t1), lcf(strip_dot(t2))
                c = R.random()
                if c < 0.45: comp.add(f"{a}, and {b}.", AND(f1, f2), tag)
                elif c < 0.60: comp.add(f"{a}, but {b}.", AND(f1, f2), tag)
                elif c < 0.85: comp.add(f"It is not true that both {lcf(a)} and {b}.", NOT(AND(f1, f2)), tag)
                else: comp.add(f"{a}; however, it is not the case that {b}.", AND(f1, NOT(f2)), tag)
            # pairs mixing compounds with atomic sentences from both scenes
            pool = list(comp.items.items()) + items + it2
            out = sample_pairs(pool, n_pairs, compound=True) + extra
            return out
    return sample_pairs(items, n_pairs, compound=False)

def sample_pairs(items, n, compound):
    out = []
    if len(items) < 2: return out
    same = collections.defaultdict(list)
    for t, (f, g) in items:
        if f[0] == "a": same[(f[1], f[3])].append((t, f, g))
    keys = [k for k in same]
    R.shuffle(keys)
    ne = nn = 0
    for k in keys:
        grp = same[k]
        if len(grp) >= 2 and ne < 10:
            (ta, fa, ga), (tb, fb, gb) = R.sample(grp, 2)
            out.append({"a": ta, "b": tb, "relation": relation(fa, fb), "tpl": ga if ga == gb else f"{ga}|{gb}", "tkey": ga}); ne += 1
        comp = None
        for k2 in keys:
            if k2[0] == k[0] and k2 != k:
                full = grp[0][1][2]
                if k2[1] == full & ~k[1]: comp = same[k2]; break
        if comp and nn < 10:
            (ta, fa, ga), (tb, fb, gb) = R.choice(grp), R.choice(comp)
            if R.random() < 0.5: (ta, fa, ga), (tb, fb, gb) = (tb, fb, gb), (ta, fa, ga)
            out.append({"a": ta, "b": tb, "relation": relation(fa, fb), "tpl": ga if ga == gb else f"{ga}|{gb}", "tkey": ga}); nn += 1
    for _ in range(n):
        (ta, (fa, ga)), (tb, (fb, gb)) = R.sample(items, 2)
        if compound and not (ga.startswith("X:") or gb.startswith("X:")) and R.random() < 0.7: continue
        if not compound and ga != gb and R.random() < 0.8: continue
        lab = relation(fa, fb)
        key_t = ga if ga.startswith("X:") else (gb if gb.startswith("X:") else ga)
        out.append({"a": ta, "b": tb, "relation": lab, "tpl": ga if ga == gb else f"{ga}|{gb}", "tkey": key_t.split("|")[0]})
    return out

def family_of(tkey):
    if tkey.startswith("X:"): return "compound"
    return {"U": "unique-lexical", "E": "existential-lexical", "C": "count", "G": "quantifier",
            "O": "comparative-order", "M": "match"}[tkey[0]]

def build(split, per_label, pairs_per_story=40):
    pool = collections.defaultdict(lambda: collections.defaultdict(list))
    seen = set(); n = 0
    def tot(l): return sum(len(v) for v in pool[l].values())
    def famtot(l, f): return sum(len(v) for k, v in pool[l].items() if family_of(k) == f)
    CORE = ["unique-lexical", "existential-lexical", "count", "quantifier", "comparative-order"]
    while (any(tot(l) < per_label * 2.2 for l in LABELS) or
           any(famtot(l, f) < per_label * 0.25 for l in LABELS for f in CORE)) and n < 30000:
        n += 1
        for r in story(split, pairs_per_story):
            k = (r["a"], r["b"])
            if k in seen or r["a"] == r["b"]: continue
            seen.add(k)
            tk = r["tkey"] if not r["tkey"].startswith("X:") else "X:" + r["tkey"][2:].split("+")[0]
            pool[r["relation"]][tk].append(r)
    out = []
    for lab in LABELS:
        groups = pool[lab]
        for g in groups.values(): R.shuffle(g)
        fams = collections.defaultdict(list)
        for k in groups: fams[family_of(k)].append(k)
        streams = {}
        for fam, keys in fams.items():                      # template round-robin inside each family
            R.shuffle(keys)
            def gen(keys=keys):
                ptr = {k: 0 for k in keys}
                while any(ptr[k] < len(groups[k]) for k in keys):
                    for k in keys:
                        if ptr[k] < len(groups[k]):
                            yield groups[k][ptr[k]]; ptr[k] += 1
            streams[fam] = gen()
        WEIGHT = {"unique-lexical": 1.3, "existential-lexical": 1.3, "count": 1.0, "quantifier": 1.0,
                  "comparative-order": 1.0, "compound": 1.0, "match": 0.25}
        CAP = {"compound": 0.20, "match": 0.05}
        avail = {f: sum(len(groups[k]) for k in fams[f]) for f in fams}
        quota = {f: 0 for f in fams}
        remaining = per_label
        while remaining > 0:
            open_f = [f for f in fams if quota[f] < avail[f] and quota[f] < CAP.get(f, 1.0) * per_label]
            if not open_f: break
            wsum = sum(WEIGHT[f] for f in open_f); given = 0
            for f in open_f:
                add = max(1, int(remaining * WEIGHT[f] / wsum))
                add = min(add, avail[f] - quota[f], int(CAP.get(f, 1.0) * per_label) - quota[f], remaining - given)
                if add > 0: quota[f] += add; given += add
            if given == 0: break
            remaining -= given
        chosen = []
        for f in fams:
            for _ in range(quota[f]): chosen.append(next(streams[f]))
        out += chosen
    R.shuffle(out)
    return [{"a": r["a"], "b": r["b"], "relation": r["relation"],
             "source": f"synth-{family_of(r['tkey'])}:{r['tpl']}", "weight": 1.0} for r in out]


def main():
    rows = build("train", PER_TRAIN + PER_EVAL)
    by = collections.defaultdict(list)
    for r in rows:
        by[r["relation"]].append(r)
    train, dev = [], []
    for lab, group in by.items():
        dev += group[:PER_EVAL]
        train += group[PER_EVAL:]
    test = build("test", PER_EVAL)
    R.shuffle(train)
    R.shuffle(dev)
    order = random.Random(SEED)
    out = paths.BUILDS / "synthetic"
    os.makedirs(out, exist_ok=True)
    for name, split in (("train", train), ("dev", dev), ("test", test)):
        order.shuffle(split)
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in split:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(split), dict(collections.Counter(r["relation"] for r in split)))


if __name__ == "__main__":
    main()
