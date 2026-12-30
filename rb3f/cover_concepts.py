"""Cover concepts for `rb3f cover`: one over-the-top, original image idea per song.

Each entry is keyed by song slug:
  concept  one line for humans (what the picture is and why it fits the song)
  prompt   the subject part of the SDXL-Turbo prompt (the style suffix is added in covers.py)
  avoid    extra real names that must never appear in a prompt for this song (performers of
           other recordings, film voice casts, ...); the song's own artist is always checked

Rules (enforced again in covers.check_prompt): no real people, no existing characters,
mascots, logos or album/film imagery, no text in the picture, nothing sexual, violent or
hateful. Keep the subject first and the whole prompt short (CLIP reads ~75 tokens).
"""
from __future__ import annotations

CONCEPTS: dict[str, dict] = {
    "where_you_are": {
        "concept": "A whole island village riding on a colossal sleeping coral turtle: home that stays put while the sea calls.",
        "prompt": "a tiny lush tropical island village balanced on the shell of a colossal sleeping sea turtle "
                  "made of glowing coral, giant chrome coconuts, neon pink sunset over the ocean",
    },
    "we_know_the_way": {
        "concept": "A voyaging canoe with aurora sails crossing an ocean made of galaxies, led by constellation fish.",
        "prompt": "a double-hulled voyaging canoe with sails woven from aurora light sailing across an ocean "
                  "of swirling galaxies and stars, giant glowing constellation fish leading the way",
        "avoid": ["Lin-Manuel Miranda", "Opetaia Foa'i"],
    },
    "great_balls_of_fire_live": {
        "concept": "A grand piano made of lava erupting giant fireballs into the night sky.",
        "prompt": "a grand piano made of molten lava erupting giant blazing fireballs into a night sky, "
                  "piano keys on fire, sparks and embers everywhere, chrome jukebox glow",
        "avoid": ["Jerry Lee Lewis", "Miles Teller"],
    },
    "shout_pts_1_2": {
        "concept": "A choir of sequined-tuxedo flamingos shouting so hard the shockwaves blow the chandeliers away.",
        # "in sequined tuxedos" put a man in a tuxedo in 2 of 3 candidates; bow ties keep it birds only
        "prompt": "a choir of flamingos wearing sequined bow ties shouting with beaks wide open, golden shockwaves "
                  "blasting chandeliers and confetti through a glittering vintage ballroom",
    },
    "you_get_what_you_give": {
        "concept": "A bucket-hat raccoon feeds a sunflower into a cosmic vending machine that pays out rainbows.",
        "prompt": "a raccoon in a bucket hat feeding a sunflower into a giant retro vending machine in a meadow, "
                  "the machine spraying rainbows and glowing hearts into the sky",
    },
    "smells_like_teen_spirit": {
        "concept": "A deeply unimpressed grizzly in a cardigan on the gym bleachers while pom-poms explode like fireworks.",
        "prompt": "a sullen giant grizzly bear in a striped cardigan slumped on gymnasium bleachers while hundreds "
                  "of neon pom-poms explode around it like fireworks, smoky green light",
        "avoid": ["Kurt Cobain", "Dave Grohl", "Krist Novoselic", "Mennen"],
    },
    "uprising": {
        "concept": "Colossal neon sheep snap their marionette strings and stampede across a sci-fi skyline.",
        "prompt": "a stampede of colossal neon sheep snapping their giant marionette strings and charging across "
                  "a futuristic city skyline under an exploding red sky",
        "avoid": ["Matt Bellamy", "Dominic Howard", "Chris Wolstenholme"],
    },
    "evil_woman": {
        "concept": "A black-cat diva in sequins lounging on a mirror-ball crescent moon in a purple nebula.",
        "prompt": "a glamorous black cat diva in a sequined gown and cat-eye sunglasses lounging on a crescent moon "
                  "covered in disco mirror tiles, purple cosmic nebula, beams of light",
        "avoid": ["Jeff Lynne", "ELO"],
    },
    "runaway": {
        "concept": "A grand piano on ostrich legs sprinting away across a salt flat under a red sky.",
        # first try ("with long ostrich legs") drew ordinary pianos; lead with the legs
        "prompt": "a running bird-legged grand piano, two huge feathered ostrich legs mid-stride sprinting away, "
                  "dust trail, cracked white salt flat at dusk under a crimson sky",
        "avoid": ["Ye"],
    },
    "take_me_out": {
        "concept": "A tuxedo penguin in a red biplane lassoes the disco-ball moon and tows it out of the sky.",
        "prompt": "a penguin in a tuxedo flying a vintage red biplane, lassoing a giant glittering disco ball moon "
                  "and towing it across a starry art deco night sky",
        "avoid": ["Alex Kapranos"],
    },
    "time": {
        "concept": "A colossal cracked hourglass towering over a cosmic desert, spilling a river of golden sand past a tiny tortoise.",
        # clocks never appeared (and clock faces would bring numerals); with the tortoise first the hourglass
        # was ignored too, so the hourglass leads
        "prompt": "a colossal ornate brass hourglass towering over a cosmic desert, cracked glass spilling a glowing "
                  "river of golden sand, a tiny tortoise at its base, huge tangerine sun, galaxies in the sky",
        "avoid": ["David Gilmour", "Roger Waters", "Richard Wright", "Nick Mason"],
    },
    "dont_stop_believin": {
        "concept": "A neon midnight train leaping off its rails into the stars above a glittering city.",
        "prompt": "a neon steam locomotive leaping off its rails into a starry midnight sky above a glittering city, "
                  "train cars trailing fireworks and comets",
        "avoid": ["Steve Perry", "Neal Schon", "Jonathan Cain"],
    },
    "baby_its_cold_outside": {
        "concept": "Two sweater-wearing polar bears sharing cocoa by the fire in a glowing ice-cube igloo, blizzard outside.",
        "prompt": "two polar bears in cozy knit sweaters sipping hot cocoa by a roaring fireplace inside an igloo "
                  "made of glowing ice cubes, wild blizzard swirling outside",
    },
    "hakuna_matata": {
        "concept": "A no-worries jungle banquet of gigantic jewelled beetles and candy-coloured grubs (no animal characters).",
        "prompt": "a lavish jungle banquet table piled with gigantic glowing jeweled beetles and candy colored grubs "
                  "like desserts, waterfalls and golden sunbeams, empty hammock",
    },
    "i_just_cant_wait_to_be_king": {
        "concept": "A colossal jewelled crown far too big for a tiny throne on a mountain of tropical flowers.",
        "prompt": "a colossal jeweled golden crown far too big for a tiny wooden throne, perched on a mountain of "
                  "tropical flowers, parrots and toucans swirling, fireworks, technicolor jungle",
    },
    "jersey_giant": {
        "concept": "A kaiju-sized Jersey Giant chicken (the real breed) looming over a tiny farmhouse at golden hour.",
        "prompt": "a colossal black chicken towering like a kaiju over a tiny red farmhouse and pickup truck "
                  "at golden hour, dramatic storm clouds, endless cornfields",
    },
    "little_talks": {
        "concept": "An old lantern-lit house riding on the back of a mossy sea creature through a moonlit fjord.",
        "prompt": "an old wooden house with glowing lantern windows riding on the back of a colossal moss covered "
                  "sea creature swimming through a moonlit fjord, drifting mist",
        "avoid": ["Nanna Bryndis Hilmarsdottir", "Ragnar Thorhallsson"],
    },
    "stolen_dance": {
        "concept": "A masked raccoon burglar sneaking off across a summer field with a giant glowing disco ball.",
        "prompt": "a raccoon burglar in a striped shirt and eye mask sneaking across a moonlit summer field "
                  "carrying a giant glowing disco ball, fireflies everywhere",
    },
    "i_will_survive": {
        "concept": "A phoenix made of shattered disco-mirror tiles rising from a glowing dance floor.",
        "prompt": "a phoenix made of shattered disco mirror tiles rising from a glowing dance floor, "
                  "wings blazing with rainbow light beams, explosion of glitter",
    },
    "dont_stop_me_now": {
        "concept": "A helmeted tiger on a rocket-powered roller skate racing across the rings of Saturn.",
        "prompt": "a tiger wearing a racing helmet riding a rocket powered roller skate across the rings of Saturn, "
                  "shooting stars and flames trailing behind",
        "avoid": ["Freddie Mercury", "Brian May", "Roger Taylor", "John Deacon"],
    },
    "tokyo_drift": {
        "concept": "A giant golden koi drifting like a race car round a glowing wet hairpin, in clouds of tyre smoke.",
        # a "neon street" filled every candidate with shop signs of fake lettering (one read "KOIK") and
        # added a real-looking sports car; no buildings, no cars
        "prompt": "a giant golden koi fish drifting sideways like a race car around a glowing wet hairpin bend "
                  "of a racetrack floating in a dark void, huge clouds of tire smoke, sparks, magenta and cyan light trails",
    },
    "twist_and_shout": {
        "concept": "A tornado of spinning vinyl records twisting over a seaside pier, full of shouting seagulls.",
        # "seagulls in sharp matching suits" drew a man in a suit in all three first candidates: no clothes
        "prompt": "a giant twisting tornado made of spinning vinyl records and confetti over an empty retro seaside "
                  "pier, a flock of loudly squawking seagulls with beaks wide open spiralling inside it",
        "avoid": ["John Lennon", "Paul McCartney", "George Harrison", "Ringo Starr", "Isley Brothers"],
    },
    "escape_the_pina_colada_song": {
        "concept": "A gigantic pina colada in a coconut, sailing like a cruise ship through a tropical rainstorm.",
        "prompt": "a gigantic pina colada in a coconut shell sailing like a cruise ship through a tropical rainstorm, "
                  "paper umbrella sail, pineapple lighthouse, lightning",
    },
}

# Fallback scenery by genre (song.json "genre" uses the Onyx/RB genre keys).
GENRE_MOTIFS: dict[str, str] = {
    "rock": "electric guitars growing like giant trees from a volcano",
    "classicrock": "chrome tailfin rocket cars orbiting a giant vinyl record planet",
    "alternative": "a floating island of tangled speaker cables and glowing jellyfish",
    "indierock": "a cassette tape the size of a lighthouse washed up on a pastel beach",
    "poprock": "a confetti cannon the size of a mountain blasting candy colored clouds",
    "pop": "a bubblegum planet with rings made of glitter",
    "grunge": "a thunderstorm made of flannel over a flooded neon arcade",
    "prog": "an impossible staircase of prisms spiralling into a cosmic eye",
    "metal": "a chrome dragon made of amplifiers breathing lightning",
    "punk": "a skateboarding rhinoceros smashing through a wall of neon paint",
    "rbsoulfunk": "a disco ball sun rising over an ocean of gold velvet",
    "hiphoprap": "a golden boombox skyscraper glowing over a midnight city",
    "country": "a giant cowboy boot farmhouse under a sky full of shooting stars",
    "jazz": "a saxophone shaped nebula over a rainy city",
    "other": "a giant glowing jukebox floating through a sea of stars",
}
