"""Curated, inspectable lexicons for the Pulse AI local engine.

Every score the engine produces can be traced back to an entry in this
file.  Valences run roughly from -4 (strongly negative) to +4 (strongly
positive).  The lexicon is deliberately transparent rather than large:
a reader can audit exactly why a word moved a score.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Sentiment valence
# ---------------------------------------------------------------------------
VALENCE: dict[str, float] = {
    # --- strong positive -------------------------------------------------
    "excellent": 3.6, "outstanding": 3.6, "superb": 3.5, "exceptional": 3.5,
    "amazing": 3.4, "fantastic": 3.4, "wonderful": 3.4, "brilliant": 3.4,
    "perfect": 3.4, "flawless": 3.4, "phenomenal": 3.5, "incredible": 3.3,
    "awesome": 3.3, "delightful": 3.2, "delighted": 3.2, "thrilled": 3.2,
    "love": 3.2, "loved": 3.2, "loves": 3.2, "adore": 3.3, "best": 3.2,
    "beautiful": 3.1, "gorgeous": 3.1, "impressive": 3.0, "impressed": 3.0,
    "favourite": 3.0, "favorite": 3.0, "recommend": 2.6, "recommended": 2.6,
    "happy": 2.9, "joy": 3.0, "joyful": 3.0, "glad": 2.7, "pleased": 2.8,
    "satisfied": 2.8, "grateful": 2.9, "thankful": 2.8, "proud": 2.8,
    # --- clear positive --------------------------------------------------
    "great": 3.0, "good": 2.4, "nice": 2.3, "pleasant": 2.4, "enjoy": 2.7,
    "enjoyed": 2.7, "enjoyable": 2.7, "like": 1.9, "liked": 1.9,
    "likes": 1.9, "helpful": 2.6, "friendly": 2.6, "kind": 2.5,
    "polite": 2.3, "professional": 2.4, "reliable": 2.6, "dependable": 2.6,
    "trust": 2.5, "trusted": 2.5, "honest": 2.4, "fair": 1.8,
    "fast": 1.9, "quick": 1.8, "quickly": 1.7, "swift": 1.9,
    "smooth": 2.2, "easy": 2.1, "easily": 2.0, "simple": 1.7,
    "intuitive": 2.4, "clean": 2.0, "comfortable": 2.4, "comfy": 2.3,
    "fresh": 2.0, "tasty": 2.7, "delicious": 3.1,
    "sturdy": 2.2, "durable": 2.3, "solid": 2.1, "strong": 1.9,
    "smart": 2.3, "clever": 2.4, "elegant": 2.6, "sleek": 2.4,
    "modern": 1.6, "bright": 1.9, "warm": 1.9, "welcoming": 2.6,
    "attentive": 2.5, "responsive": 2.4, "efficient": 2.5,
    "effective": 2.4, "useful": 2.3, "valuable": 2.4, "worth": 1.8,
    "affordable": 2.1, "reasonable": 1.9, "cheap": 0.9, "bargain": 2.2,
    "improved": 2.2, "improvement": 2.2, "better": 2.0, "upgrade": 1.9,
    "success": 2.7, "successful": 2.7, "win": 2.4, "won": 2.4,
    "thanks": 2.2, "thank": 2.2, "welcome": 1.9, "bravo": 3.0,
    "congratulations": 2.9, "exciting": 2.8, "excited": 2.8, "fun": 2.5,
    "funny": 2.2, "charming": 2.6, "lovely": 2.8, "sweet": 2.3,
    "generous": 2.5, "careful": 1.8, "safe": 2.1, "secure": 2.2,
    "accurate": 2.2, "precise": 2.1, "clear": 1.9, "clearly": 1.6,
    "seamless": 2.8, "effortless": 2.7, "painless": 2.5, "resolved": 2.3,
    "fixed": 1.9, "solved": 2.3, "delivered": 1.5, "arrived": 1.2,
    "early": 1.2, "punctual": 2.3, "organized": 2.2, "organised": 2.2,
    "spacious": 2.1, "quiet": 1.7, "peaceful": 2.4, "calm": 2.0,
    "relaxing": 2.5, "refreshing": 2.5, "inspiring": 2.8, "inspired": 2.7,
    "hope": 2.0, "hopeful": 2.2, "confident": 2.3, "memorable": 2.0,
    "helped": 2.2, "helps": 2.2, "faster": 1.9,
    "premium": 2.0, "luxurious": 2.7, "cozy": 2.4, "cosy": 2.4,
    "vibrant": 2.4, "lively": 2.2, "tender": 2.1, "gentle": 2.1,
    "patient": 2.0, "supportive": 2.6, "knowledgeable": 2.5,
    "skilled": 2.4, "talented": 2.6, "creative": 2.4, "innovative": 2.6,
    "game-changing": 3.2, "game-changer": 3.2, "breakthrough": 2.8,
    "gem": 2.6, "treasure": 2.6, "masterpiece": 3.4, "stunning": 3.2,
    "breathtaking": 3.3, "magical": 3.0, "dream": 2.2, "dreamy": 2.5,
    # --- mild positive ---------------------------------------------------
    "okay": 0.9, "ok": 0.9, "fine": 1.1, "decent": 1.5, "acceptable": 1.2,
    "adequate": 1.0, "alright": 1.0, "satisfactory": 1.6, "passable": 0.8,
    "promising": 2.0, "interesting": 1.7, "curious": 1.2, "neat": 1.9,
    "cool": 1.9, "handy": 1.9, "convenient": 2.1, "flexible": 1.8,
    "free": 1.3, "bonus": 1.9, "extra": 0.7, "new": 0.6, "improving": 2.0,
    # --- mild negative ---------------------------------------------------
    "meh": -1.2, "mediocre": -1.9, "average": -0.6, "ordinary": -0.7,
    "plain": -0.8, "dull": -1.9, "boring": -2.2, "slow": -1.9,
    "slowly": -1.6, "late": -1.8, "delay": -1.9, "delayed": -2.0,
    "wait": -1.0, "waiting": -1.3, "queue": -0.9, "crowded": -1.6,
    "noisy": -2.0, "loud": -1.4, "messy": -2.0, "dirty": -2.3,
    "cramped": -2.0, "uncomfortable": -2.4, "awkward": -1.9,
    "confusing": -2.1, "confused": -1.9, "unclear": -1.9, "vague": -1.7,
    "complicated": -1.8, "difficult": -1.9, "hard": -1.2, "tough": -1.3,
    "expensive": -1.9, "pricey": -1.8, "overpriced": -2.6, "costly": -1.9,
    "limited": -1.2, "missing": -1.7, "lack": -1.7, "lacking": -1.9,
    "weak": -2.0, "fragile": -2.0, "flimsy": -2.2, "worn": -1.5,
    "tired": -1.6, "exhausted": -2.1, "stressed": -2.2, "stressful": -2.3,
    "worried": -2.1, "worry": -2.0, "anxious": -2.2, "nervous": -1.9,
    "sad": -2.4, "unhappy": -2.6, "disappointed": -2.7,
    "disappointing": -2.7, "disappointment": -2.7, "regret": -2.5,
    "sorry": -1.6, "unfortunately": -1.9, "sadly": -2.0, "shame": -2.2,
    "pity": -1.8, "downside": -1.7, "drawback": -1.7, "issue": -1.6,
    "issues": -1.6, "problem": -2.0, "problems": -2.0, "bug": -2.0,
    "bugs": -2.0, "error": -2.0, "errors": -2.0, "glitch": -2.1,
    "crash": -2.6, "crashed": -2.6, "crashes": -2.6, "broken": -2.7,
    "broke": -2.5, "fail": -2.6, "failed": -2.6, "fails": -2.6,
    "failure": -2.7, "wrong": -2.2, "mistake": -2.2, "fault": -2.2,
    "faulty": -2.5, "defect": -2.5, "defective": -2.6, "damage": -2.4,
    "damaged": -2.4, "lost": -2.1, "loss": -2.2, "stuck": -2.2,
    "blocked": -2.1, "refused": -2.3, "denied": -2.3, "rejected": -2.4,
    "cancelled": -2.2, "canceled": -2.2, "ignored": -2.4,
    "unresponsive": -2.6, "rude": -2.8, "unfriendly": -2.6,
    "unhelpful": -2.6, "impolite": -2.6, "dismissive": -2.6,
    "cold": -1.3, "bland": -2.0, "tasteless": -2.4, "stale": -2.2,
    "ugly": -2.6, "dated": -1.7, "outdated": -2.1, "old": -0.8,
    # --- clear / strong negative -----------------------------------------
    "bad": -2.5, "poor": -2.5, "terrible": -3.4, "horrible": -3.4,
    "awful": -3.4, "dreadful": -3.3, "atrocious": -3.5, "appalling": -3.4,
    "disgusting": -3.4, "disgusted": -3.3, "hate": -3.3, "hated": -3.3,
    "hates": -3.3, "worst": -3.4, "useless": -3.1, "worthless": -3.2,
    "pathetic": -3.1, "shocking": -2.8, "outrageous": -3.1,
    "unacceptable": -3.2, "intolerable": -3.3, "unbearable": -3.3,
    "furious": -3.3, "angry": -2.9, "anger": -2.8, "annoyed": -2.5,
    "annoying": -2.6, "frustrated": -2.8, "frustrating": -2.8,
    "frustration": -2.8, "infuriating": -3.3, "irritating": -2.7,
    "ridiculous": -2.8, "absurd": -2.6, "stupid": -2.9, "dumb": -2.8,
    "scam": -3.4, "fraud": -3.4, "cheat": -3.1, "cheated": -3.1,
    "lied": -3.0, "lying": -3.0, "dishonest": -3.0, "misleading": -2.8,
    "deceptive": -3.0, "rip-off": -3.2, "ripoff": -3.2, "waste": -2.8,
    "wasted": -2.8, "nightmare": -3.3, "disaster": -3.3, "catastrophe": -3.4,
    "dangerous": -3.0, "unsafe": -3.0, "harmful": -3.0, "toxic": -3.1,
    "painful": -2.8, "pain": -2.5, "hurt": -2.6, "sick": -2.4,
    "ill": -2.2, "suffer": -2.9, "suffering": -3.0, "miserable": -3.2,
    "depressing": -3.0, "depressed": -3.0, "hopeless": -3.1,
    "helpless": -2.9, "lonely": -2.7, "afraid": -2.7, "scared": -2.7,
    "fear": -2.6, "terrified": -3.2, "panic": -2.9, "dread": -2.8,
    "filthy": -3.2, "gross": -2.9, "nasty": -3.0, "vile": -3.3,
    "corrupt": -3.2, "incompetent": -3.1, "negligent": -3.0,
    "careless": -2.7, "reckless": -2.9, "arrogant": -2.8, "greedy": -2.8,
    "selfish": -2.7, "cruel": -3.2, "brutal": -3.0, "violent": -3.1,
    "never-again": -3.2, "avoid": -2.2, "beware": -2.4, "warning": -1.7,
    "complaint": -2.2, "complain": -2.2, "complained": -2.2,
    "refund": -1.4, "chargeback": -2.4, "overcharged": -2.9,
    "hidden": -1.4, "trapped": -2.7, "forced": -2.3, "mandatory": -1.1,
    "annoyance": -2.4, "headache": -2.4, "hassle": -2.5,
    "inconvenient": -2.3, "inconvenience": -2.3, "trouble": -2.3,
    "chaotic": -2.6, "chaos": -2.6, "disorganized": -2.6,
    "disorganised": -2.6, "unprofessional": -2.9, "unreliable": -2.9,
    "inconsistent": -2.3, "unstable": -2.5, "unpredictable": -2.0,
    "down": -1.2, "outage": -2.6, "offline": -2.0, "unavailable": -2.2,
    "empty": -1.4, "hollow": -1.9, "soulless": -2.7, "lifeless": -2.6,
}

# Multi-word cues checked before single tokens (phrase -> valence).
PHRASES: dict[str, float] = {
    "never again": -3.2,
    "waste of money": -3.3,
    "waste of time": -3.2,
    "highly recommend": 3.3,
    "well done": 2.8,
    "thank you": 2.4,
    "no complaints": 2.6,
    "exceeded expectations": 3.3,
    "exceeds expectations": 3.3,
    "below expectations": -2.8,
    "fell short": -2.6,
    "falls short": -2.6,
    "top notch": 3.2,
    "top-notch": 3.2,
    "five stars": 3.3,
    "one star": -3.2,
    "customer service": 0.0,  # aspect anchor only, no valence
    "yeah right": -2.4,       # sarcasm marker, also flagged
    "just great": -1.6,       # often sarcastic; flagged, damped valence
}

NEGATORS = {
    "not", "no", "never", "n't", "cannot", "can't", "couldn't", "won't",
    "wouldn't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't",
    "weren't", "haven't", "hasn't", "hadn't", "shouldn't", "mustn't",
    "hardly", "barely", "scarcely", "without", "neither", "nor", "none",
    "nothing", "nobody", "nowhere", "ain't",
}

# Modifier -> multiplier applied to the next sentiment word.
INTENSIFIERS: dict[str, float] = {
    "extremely": 1.8, "incredibly": 1.8, "absolutely": 1.7, "utterly": 1.7,
    "completely": 1.6, "totally": 1.6, "truly": 1.45, "really": 1.35,
    "very": 1.4, "so": 1.25, "super": 1.5, "highly": 1.45, "deeply": 1.45,
    "seriously": 1.4, "remarkably": 1.5, "exceptionally": 1.7,
    "painfully": 1.35, "especially": 1.3, "particularly": 1.25, "quite": 1.15, "pretty": 1.15,
    "rather": 1.1, "too": 1.15, "far": 1.3, "much": 1.25, "more": 1.15,
    "most": 1.3, "always": 1.2, "constantly": 1.3, "genuinely": 1.3,
}

DIMINISHERS: dict[str, float] = {
    "slightly": 0.55, "somewhat": 0.7, "fairly": 0.8, "mildly": 0.6,
    "moderately": 0.75, "relatively": 0.8, "bit": 0.65, "little": 0.7,
    "kinda": 0.7, "sorta": 0.7, "almost": 0.75, "nearly": 0.8,
    "occasionally": 0.8, "sometimes": 0.85,
}

# Contrast connectives: what follows them usually carries the verdict.
CONTRAST_STRONG = {"but", "however", "yet", "nevertheless", "nonetheless"}
CONCESSIVE = {"although", "though", "despite", "while", "whereas"}

# ---------------------------------------------------------------------------
# Aspects: what the sentiment is *about*
# ---------------------------------------------------------------------------
ASPECTS: dict[str, tuple[str, ...]] = {
    "service": ("service", "staff", "waiter", "waitress", "reception",
                "hospitality", "team", "agent", "representative", "crew",
                "attendant", "host", "clerk", "employee", "employees"),
    "support": ("support", "helpdesk", "helpline", "ticket", "tickets",
                "response", "reply", "chat", "hotline", "assistance"),
    "price": ("price", "prices", "pricing", "cost", "costs", "fee", "fees",
              "bill", "billing", "charge", "charges", "value", "money",
              "discount", "refund", "subscription", "tariff"),
    "quality": ("quality", "build", "material", "materials", "craftsmanship",
                "durability", "finish", "taste", "flavour", "flavor",
                "food", "meal", "room", "rooms", "product", "item"),
    "speed": ("speed", "delivery", "shipping", "wait", "waiting", "queue",
              "loading", "performance", "latency", "checkout", "arrival",
              "turnaround", "response time"),
    "design": ("design", "interface", "ui", "ux", "layout", "look", "looks",
               "appearance", "style", "aesthetic", "dashboard", "app",
               "website", "screen", "navigation", "usability"),
    "reliability": ("reliability", "uptime", "stability", "bug", "bugs",
                    "crash", "crashes", "error", "errors", "outage",
                    "connection", "battery", "signal", "sync"),
    "cleanliness": ("cleanliness", "hygiene", "clean", "dirty", "filthy",
                    "bathroom", "toilets", "smell", "odour", "odor"),
    "location": ("location", "neighbourhood", "neighborhood", "parking",
                 "distance", "view", "beach", "station", "airport",
                 "centre", "center", "street"),
    "communication": ("communication", "email", "emails", "message",
                      "messages", "update", "updates", "notification",
                      "notifications", "information", "instructions"),
}

# ---------------------------------------------------------------------------
# Emotion cues (heuristic signal only — labelled as such everywhere)
# ---------------------------------------------------------------------------
EMOTIONS: dict[str, tuple[str, ...]] = {
    "joy": ("happy", "joy", "joyful", "delighted", "thrilled", "glad",
            "love", "loved", "wonderful", "fantastic", "excited", "fun",
            "lovely", "pleased", "grateful", "amazing"),
    "anger": ("angry", "anger", "furious", "annoyed", "annoying",
              "frustrated", "frustrating", "outrageous", "ridiculous",
              "infuriating", "irritating", "hate", "hated"),
    "sadness": ("sad", "unhappy", "disappointed", "disappointing", "regret",
                "miserable", "depressing", "lonely", "hopeless", "sorry",
                "unfortunately", "sadly"),
    "fear": ("afraid", "scared", "fear", "terrified", "panic", "worried",
             "worry", "anxious", "nervous", "dangerous", "unsafe", "dread"),
    "trust": ("trust", "trusted", "reliable", "honest", "professional",
              "dependable", "safe", "secure", "recommend", "recommended",
              "confident", "consistent"),
    "surprise": ("surprised", "surprising", "unexpected", "suddenly",
                 "wow", "incredible", "unbelievable", "astonishing",
                 "shocking", "amazed"),
}

SARCASM_MARKERS = ("yeah right", "just great", "oh great", "thanks a lot",
                   "what a surprise", "big surprise", "lovely, just")
